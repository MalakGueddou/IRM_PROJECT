"""
API FastAPI complète pour Brain MRI Compression Studio :
- Modèle unique : LosslessINNAutoencoder (.pth) — format exact IRM-INN-LZMA-v1 (4 plans d'octets + 30 bits + LZMA)
- Historique réel d'entraînement : results/training/training_history.json
- Benchmark réel JPEG2000 sans perte : Pillow / OpenJPEG (si disponible)
"""

from __future__ import annotations

import base64
import csv
import importlib.util
import io
import json
import lzma
import os
import sys
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Brain MRI Compression API")
allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)




def _find_architecture_file() -> Optional[Path]:
    for c in REPO_ROOT.rglob("architecture_inn.py"):
        if "node_modules" not in c.parts and ".git" not in c.parts:
            return c
    return None


def _find_checkpoint_file(keywords: tuple[str, ...], explicit_env: str) -> Optional[Path]:
    explicit = os.getenv(explicit_env, "").strip()
    if explicit:
        p = Path(explicit) if Path(explicit).is_absolute() else REPO_ROOT / explicit
        if p.exists():
            return p
    cands = [
        p for p in REPO_ROOT.rglob("*.pth")
        if "node_modules" not in p.parts and ".git" not in p.parts
    ]
    if not cands:
        return None
    matched = [p for p in cands if any(k in p.name.lower() for k in keywords)]
    if not matched:
        matched = [p for p in cands if "zeromask" not in p.name.lower()]
    if not matched:
        return None
    matched.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matched[0]


def _load_inn_model():
    arch = _find_architecture_file()
    if arch is None:
        return None, None, "Fichier architecture_inn.py introuvable.", {}
    ckpt = _find_checkpoint_file(("inn", "lossless"), "MODEL_PATH")
    if ckpt is None:
        return None, None, "Aucun fichier .pth LosslessINN trouvé.", {}
    spec = importlib.util.spec_from_file_location("architecture_inn", arch)
    if spec is None or spec.loader is None:
        return None, ckpt, "Impossible de charger architecture_inn.py.", {}
    module = importlib.util.module_from_spec(spec)
    sys.modules["architecture_inn"] = module
    spec.loader.exec_module(module)
    model_cls = getattr(module, "LosslessINNAutoencoder", None)
    if model_cls is None:
        return None, ckpt, "Classe LosslessINNAutoencoder absente.", {}
    try:
        raw = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    except TypeError:
        raw = torch.load(ckpt, map_location=DEVICE)
    ckpt_meta: dict[str, Any] = {}
    if isinstance(raw, torch.nn.Module):
        model = raw.to(DEVICE)
    else:
        model = model_cls().to(DEVICE)
        if isinstance(raw, dict):
            ckpt_meta = raw
            sd = raw.get("model_state_dict") or raw.get("state_dict") or raw
        else:
            raise RuntimeError(f"Format de checkpoint INN non reconnu : {type(raw)}")
        model.load_state_dict(sd, strict=False)
    model.eval()
    return model, ckpt, None, ckpt_meta


def _extract_training_history(ckpt_meta: dict[str, Any]) -> list[dict[str, str]]:
    for cand in (
        REPO_ROOT / "results" / "training" / "training_history.json",
        REPO_ROOT / "training_history.json",
    ):
        if cand.exists():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                train_losses = raw.get("train_loss", [])
                val_losses = raw.get("val_loss", [])
                rows = []
                for idx in range(max(len(train_losses), len(val_losses))):
                    rows.append(
                        {
                            "id": f"ep{idx + 1}",
                            "epoch": f"Époque {idx + 1}",
                            "trainLoss": f"{float(train_losses[idx]):.8f}" if idx < len(train_losses) else "",
                            "valLoss": f"{float(val_losses[idx]):.8f}" if idx < len(val_losses) else "",
                        }
                    )
                if rows:
                    return rows
            except Exception:
                pass
    hist = ckpt_meta.get("history") if isinstance(ckpt_meta, dict) else None
    if isinstance(hist, list):
        return hist
    return []


MODEL, CHECKPOINT_PATH, LOAD_ERROR, CKPT_META = _load_inn_model()
TRAINING_HISTORY = _extract_training_history(CKPT_META)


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
        "format": "IRM-INN-LZMA-v1",
        "hasTrainingHistory": len(TRAINING_HISTORY) > 0,
        "error": LOAD_ERROR,
    }


@app.get("/training-history")
def training_history():
    return {"epochs": TRAINING_HISTORY}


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
            if arr.ndim > 2:
                arr = np.squeeze(arr)
            if arr.max() > 1.0:
                arr = arr / 255.0
            arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
            if arr.shape != (size, size):
                orig_norm = np.array(
                    Image.fromarray(arr).resize((size, size), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                orig_norm = np.clip(orig_norm, 0.0, 1.0).astype(np.float32)
            else:
                orig_norm = arr
            orig_u8 = np.clip(np.rint(orig_norm * 255.0), 0, 255).astype(np.uint8)
        else:
            img = Image.open(io.BytesIO(content)).convert("L")
            if img.size != (size, size):
                img.thumbnail((size, size), Image.Resampling.LANCZOS)
            canvas = Image.new("L", (size, size), color=0)
            canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
            orig_u8 = np.array(canvas, dtype=np.uint8)
            orig_norm = orig_u8.astype(np.float32) / 255.0
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Impossible de lire l'image : {exc}") from exc

    x = torch.from_numpy(orig_norm).unsqueeze(0).unsqueeze(0).to(DEVICE, dtype=torch.float32)
    raw_bytes = int(x.numel() * x.element_size())

    try:
        with torch.no_grad():
            t0 = time.perf_counter()
            A_encoded, residual = MODEL.encode(x)

            # Format exact IRM-INN-LZMA-v1 : 4 plans d'octets pour A_encoded + résidu 30 bits + LZMA (.xz)
            A_bytes = (
                A_encoded.detach().cpu().contiguous().numpy().astype(np.float32).reshape(-1).view(np.uint8).reshape(-1, 4)
            )
            res_u32 = residual.detach().cpu().contiguous().numpy().astype(np.uint32).reshape(-1)
            use_30bits = bool(res_u32.size == 0 or res_u32.max() < (1 << 30))
            if use_30bits:
                res_bits = np.unpackbits(res_u32.view(np.uint8).reshape(-1, 4)[:, ::-1], axis=1)[:, 2:].reshape(-1)
                res_raw = np.packbits(res_bits).tobytes()
            else:
                res_raw = res_u32.tobytes()

            container_buf = io.BytesIO()
            with zipfile.ZipFile(container_buf, "w", compression=zipfile.ZIP_STORED) as zf:
                manifest = {
                    "format": "IRM-INN-LZMA-v1",
                    "images": 1,
                    "input_shape": list(x.shape),
                    "input_dtype": "float32",
                    "original_tensor_bytes": raw_bytes,
                    "residual_bits": 30 if use_30bits else 32,
                    "streams": [],
                }
                for plane_idx in range(4):
                    xz_data = lzma.compress(A_bytes[:, plane_idx].tobytes(), preset=6)
                    member = f"A_byte_{plane_idx + 1}.dat.xz"
                    zf.writestr(member, xz_data)
                    manifest["streams"].append({"member": member, "compressed_bytes": len(xz_data)})

                res_name = "residual_30bits.dat.xz" if use_30bits else "residual_32bits.dat.xz"
                res_xz = lzma.compress(res_raw, preset=6)
                zf.writestr(res_name, res_xz)
                manifest["streams"].append({"member": res_name, "compressed_bytes": len(res_xz)})
                zf.writestr("manifest.json", json.dumps(manifest, indent=2))

            compressed_bytes_data = container_buf.getvalue()
            encode_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            residual_for_decode = residual.to(torch.int64)
            reconstructed = MODEL.decode(A_encoded, residual_for_decode)
            decode_ms = (time.perf_counter() - t1) * 1000.0
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur du modèle PyTorch : {exc}") from exc

    recon_f32 = reconstructed.detach().cpu().squeeze().numpy().astype(np.float32)
    diff_bits = int(np.count_nonzero(orig_norm.view(np.uint32) != recon_f32.view(np.uint32)))
    recon_u8 = _to_uint8_array(reconstructed)
    mask = orig_norm > 0.05
    diff_f32 = np.abs(orig_norm - recon_f32)
    max_diff_val = 0 if diff_bits == 0 else float(diff_f32.max())
    mse_full = 0.0 if diff_bits == 0 else float(np.mean((orig_norm - recon_f32) ** 2))
    mse_brain = 0.0 if diff_bits == 0 else (float(np.mean((orig_norm[mask] - recon_f32[mask]) ** 2)) if np.any(mask) else 0.0)
    psnr_full = None if mse_full == 0 else float(10 * np.log10(1.0 / mse_full))
    psnr_brain = None if mse_brain == 0 else float(10 * np.log10(1.0 / mse_brain))
    ssim_full_val = 1.0 if diff_bits == 0 else _ssim_simple(orig_norm, recon_f32)
    ssim_brain_val = 1.0 if diff_bits == 0 else (_ssim_simple(orig_norm[mask], recon_f32[mask]) if np.any(mask) else 1.0)
    mean_diff_val = 0.0 if diff_bits == 0 else float(diff_f32.mean())

    # Benchmark JPEG2000 réel SANS PERTE bit-à-bit sur float32 (méthode exacte Untitled1.ipynb, cellule 38)
    jp2_info = None
    try:
        orig_c = np.ascontiguousarray(orig_norm, dtype=np.float32)
        jp2_src = orig_c.view(np.uint8).reshape(size, size * 4)
        jp2_buf = io.BytesIO()
        Image.fromarray(jp2_src, mode="L").save(jp2_buf, format="JPEG2000", irreversible=False)
        jp2_bytes = jp2_buf.getvalue()
        jp2_buf.seek(0)
        jp2_rec_bytes = np.array(Image.open(jp2_buf), dtype=np.uint8)
        jp2_rec_f32 = jp2_rec_bytes.reshape(size, size, 4).copy().view(np.float32).reshape(size, size)
        jp2_diff_bits = int(np.count_nonzero(orig_norm.view(np.uint32) != jp2_rec_f32.view(np.uint32)))
        jp2_diff = np.abs(orig_norm - jp2_rec_f32)
        jp2_mse_f = 0.0 if jp2_diff_bits == 0 else float(np.mean((orig_norm - jp2_rec_f32) ** 2))
        jp2_mse_b = 0.0 if jp2_diff_bits == 0 else (float(np.mean((orig_norm[mask] - jp2_rec_f32[mask]) ** 2)) if np.any(mask) else 0.0)
        jp2_info = {
            "compressedBytes": len(jp2_bytes),
            "maxDiff": 0 if jp2_diff_bits == 0 else round(float(jp2_diff.max()), 5),
            "psnrFull": None if jp2_mse_f == 0 else float(10 * np.log10(1.0 / jp2_mse_f)),
            "psnrBrain": None if jp2_mse_b == 0 else float(10 * np.log10(1.0 / jp2_mse_b)),
            "ssimFull": 1.0 if jp2_diff_bits == 0 else _ssim_simple(orig_norm, jp2_rec_f32),
            "ssimBrain": 1.0 if jp2_diff_bits == 0 else (_ssim_simple(orig_norm[mask], jp2_rec_f32[mask]) if np.any(mask) else 1.0),
        }
    except Exception:
        jp2_info = None

    # Benchmark ZIP / DEFLATE niveau 9 sur les octets float32 exacts
    zip_deflate_bytes = zlib.compress(orig_norm.astype(np.float32, copy=False).tobytes(), level=9)
    zip_fair_info = {"compressedBytes": len(zip_deflate_bytes), "rawBytes": raw_bytes}

    return {
        "size": size,
        "checkpoint": CHECKPOINT_PATH.name if CHECKPOINT_PATH else None,
        "originalU8": orig_u8.flatten().tolist(),
        "reconstructedU8": recon_u8.flatten().tolist(),
        "compressedPayloadB64": base64.b64encode(compressed_bytes_data).decode("ascii"),
        "rawBytes": raw_bytes,
        "compressedBytes": len(compressed_bytes_data),
        "maxDiff": max_diff_val,
        "meanDiff": mean_diff_val,
        "diffBits": diff_bits,
        "exactBitwise": diff_bits == 0,
        "mseFull": mse_full,
        "mseBrain": mse_brain,
        "psnrFull": psnr_full,
        "psnrBrain": psnr_brain,
        "ssimFull": ssim_full_val,
        "ssimBrain": ssim_brain_val,
        "brainPixelRatio": float(mask.mean()),
        "encodeMs": float(encode_ms),
        "decodeMs": float(decode_ms),
        "jp2": jp2_info,
        "zipFair": zip_fair_info,
    }
