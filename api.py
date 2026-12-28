"""
API FastAPI pour connecter le vrai modèle PyTorch (LosslessINNAutoencoder + .pth)
au site web Brain MRI Compression Studio hébergé sur Vercel.

Détection automatique :
- Cherche automatiquement `architecture_inn.py` à la racine ou dans les sous-dossiers.
- Cherche automatiquement le premier fichier `*.pth` trouvé dans le dépôt
  (ou utilise la variable d'environnement MODEL_PATH si définie).

Lancement local :
    pip install -r requirements-api.txt
    uvicorn api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Brain MRI Compression API")

# Autorise le site Vercel (ou toute origine définie via ALLOWED_ORIGINS)
allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _find_architecture_file() -> Optional[Path]:
    for candidate in REPO_ROOT.rglob("architecture_inn.py"):
        if "node_modules" in candidate.parts or ".git" in candidate.parts:
            continue
        return candidate
    return None


def _find_checkpoint_file() -> Optional[Path]:
    explicit = os.getenv("MODEL_PATH", "").strip()
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.exists():
            return p

    # Recherche automatique de tout fichier *.pth dans le dépôt
    candidates = [
        p for p in REPO_ROOT.rglob("*.pth")
        if "node_modules" not in p.parts and ".git" not in p.parts
    ]
    if not candidates:
        return None
    # Privilégie le checkpoint LosslessINNAutoencoder s'il coexiste avec ZeroMaskCNN
    inn_candidates = [
        p for p in candidates
        if "inn" in p.name.lower() or "lossless" in p.name.lower()
    ]
    pool = inn_candidates if inn_candidates else candidates
    pool.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return pool[0]


def _load_model():
    arch_file = _find_architecture_file()
    if arch_file is None:
        return None, None, "Fichier architecture_inn.py introuvable dans le dépôt."

    ckpt_file = _find_checkpoint_file()
    if ckpt_file is None:
        return None, None, "Aucun fichier .pth trouvé dans le dépôt."

    spec = importlib.util.spec_from_file_location("architecture_inn", arch_file)
    if spec is None or spec.loader is None:
        return None, ckpt_file, "Impossible de charger architecture_inn.py."

    module = importlib.util.module_from_spec(spec)
    sys.modules["architecture_inn"] = module
    spec.loader.exec_module(module)

    model_cls = getattr(module, "LosslessINNAutoencoder", None)
    if model_cls is None:
        return None, ckpt_file, "Classe LosslessINNAutoencoder absente de architecture_inn.py."

    raw = torch.load(ckpt_file, map_location=DEVICE)
    if isinstance(raw, torch.nn.Module):
        model = raw.to(DEVICE)
    else:
        model = model_cls().to(DEVICE)
        if isinstance(raw, dict):
            state_dict = (
                raw.get("model_state_dict")
                or raw.get("state_dict")
                or raw
            )
        else:
            raise RuntimeError(f"Format de checkpoint .pth non reconnu : {type(raw)}")
        model.load_state_dict(state_dict, strict=False)

    model.eval()
    return model, ckpt_file, None


MODEL, CHECKPOINT_PATH, LOAD_ERROR = _load_model()


def _to_uint8_array(tensor: torch.Tensor) -> np.ndarray:
    arr = tensor.detach().cpu().squeeze().numpy()
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return arr


def _ssim_simple(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(a.var()), float(b.var())
    cov = float(((a - ma) * (b - mb)).mean())
    return float(((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2)))


@app.get("/health")
def health():
    return {
        "ok": MODEL is not None,
        "checkpoint": str(CHECKPOINT_PATH.relative_to(REPO_ROOT)) if CHECKPOINT_PATH else None,
        "device": str(DEVICE),
        "error": LOAD_ERROR,
    }


@app.post("/compress")
async def compress(file: UploadFile = File(...)):
    if MODEL is None:
        raise HTTPException(status_code=503, detail=LOAD_ERROR or "Modèle PyTorch non chargé.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Fichier vide.")

    size = 128
    filename = file.filename or "image.png"

    try:
        if filename.lower().endswith(".npy"):
            arr = np.load(io.BytesIO(content)).astype(np.float32)
            if arr.max() > 1.0:
                arr = arr / 255.0
            arr = np.clip(arr, 0.0, 1.0)
            arr_u8 = (arr * 255.0).astype(np.uint8)
            if arr_u8.shape != (size, size):
                orig_u8 = np.array(
                    Image.fromarray(arr_u8).resize((size, size), Image.Resampling.LANCZOS),
                    dtype=np.uint8,
                )
            else:
                orig_u8 = arr_u8
        else:
            img = Image.open(io.BytesIO(content)).convert("L")
            if img.size != (size, size):
                img.thumbnail((size, size), Image.Resampling.LANCZOS)
            canvas = Image.new("L", (size, size), color=0)
            canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
            orig_u8 = np.array(canvas, dtype=np.uint8)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Impossible de lire l'image : {exc}") from exc

    orig_norm = orig_u8.astype(np.float32) / 255.0
    x = torch.from_numpy(orig_norm).unsqueeze(0).unsqueeze(0).to(DEVICE, dtype=torch.float32)
    raw_bytes = int(x.numel() * x.element_size())

    try:
        with torch.no_grad():
            t0 = time.perf_counter()
            A_encoded, residual = MODEL.encode(x)
            # Même réduction sans perte int64 -> int32 que results/compression/inn_compression.py
            residual_to_store = residual.to(torch.int32)
            if not torch.equal(residual, residual_to_store.to(residual.dtype)):
                residual_to_store = residual

            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
                entry = {
                    "batch": 0,
                    "images": 1,
                    "input_shape": list(x.shape),
                    "input_dtype": "float32",
                    "arrays": {},
                }
                for name, tensor in (("A_encoded", A_encoded), ("residual", residual_to_store)):
                    arr = tensor.detach().cpu().contiguous().numpy()
                    bio = io.BytesIO()
                    np.save(bio, arr, allow_pickle=False)
                    member = f"batch_000000/{name}.npy"
                    zf.writestr(member, bio.getvalue())
                    entry["arrays"][name] = {
                        "member": member,
                        "shape": list(arr.shape),
                        "dtype": str(arr.dtype),
                    }
                manifest = {
                    "format": "IRM-INN-ZIP-v1",
                    "batches": [entry],
                    "images": 1,
                    "original_tensor_bytes": raw_bytes,
                }
                zf.writestr("manifest.json", json.dumps(manifest, indent=2))

            compressed_bytes_data = zip_buf.getvalue()
            encode_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            reconstructed = MODEL.decode(A_encoded, residual_to_store.to(torch.int64))
            decode_ms = (time.perf_counter() - t1) * 1000.0
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur du modèle PyTorch : {exc}") from exc

    recon_u8 = _to_uint8_array(reconstructed)
    recon_norm = recon_u8.astype(np.float32) / 255.0

    mask = orig_norm > 0.05
    diff = np.abs(orig_u8.astype(np.int16) - recon_u8.astype(np.int16))
    mse_full = float(np.mean((orig_norm - recon_norm) ** 2))
    mse_brain = float(np.mean((orig_norm[mask] - recon_norm[mask]) ** 2)) if np.any(mask) else 0.0
    psnr_full = None if mse_full == 0 else float(10 * np.log10(1.0 / mse_full))
    psnr_brain = None if mse_brain == 0 else float(10 * np.log10(1.0 / mse_brain))

    return {
        "size": size,
        "checkpoint": CHECKPOINT_PATH.name if CHECKPOINT_PATH else None,
        "originalU8": orig_u8.flatten().tolist(),
        "reconstructedU8": recon_u8.flatten().tolist(),
        "compressedPayloadB64": base64.b64encode(compressed_bytes_data).decode("ascii"),
        "rawBytes": raw_bytes,
        "compressedBytes": len(compressed_bytes_data),
        "maxDiff": int(diff.max()),
        "meanDiff": float(diff.mean()),
        "mseFull": mse_full,
        "mseBrain": mse_brain,
        "psnrFull": psnr_full,
        "psnrBrain": psnr_brain,
        "ssimFull": _ssim_simple(orig_norm, recon_norm),
        "ssimBrain": _ssim_simple(orig_norm[mask], recon_norm[mask]) if np.any(mask) else 1.0,
        "brainPixelRatio": float(mask.mean()),
        "encodeMs": float(encode_ms),
        "decodeMs": float(decode_ms),
    }
