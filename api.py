"""
API FastAPI complète pour Brain MRI Compression Studio :
- Modèle 1 : LosslessINNAutoencoder (.pth) — format exact IRM-INN-ZIP-v1
- Modèle 2 : ZeroMaskCNN (.pth) — format exact IRM-ZEROMASK-ZLIB-v1
- Historique réel d'entraînement : results/training/training_history.json
- Benchmark réel JPEG2000 sans perte : Pillow / OpenJPEG (si disponible)
"""

from __future__ import annotations

import base64
import csv
import importlib.util
import io
import json
import os
import sys
import time
import lzma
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


class ZeroMaskCNN(nn.Module):
    """Architecture exacte issue de results/training/training_zeromask.py."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(8, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 8, kernel_size=1),
        )

    def forward(self, A):
        return self.network(A)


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


def _load_zeromask_model():
    ckpt = _find_checkpoint_file(("zero_mask", "zeromask"), "ZEROMASK_MODEL_PATH")
    if ckpt is None:
        return None, None, "Aucun fichier .pth ZeroMaskCNN trouvé."
    try:
        raw = torch.load(ckpt, map_location=DEVICE)
        if isinstance(raw, torch.nn.Module):
            model = raw.to(DEVICE)
        else:
            model = ZeroMaskCNN().to(DEVICE)
            if isinstance(raw, dict):
                sd = raw.get("model_state_dict") or raw.get("state_dict") or raw
            else:
                return None, ckpt, f"Format de checkpoint ZeroMask non reconnu : {type(raw)}"
            model.load_state_dict(sd, strict=True)
        model.eval()
        return model, ckpt, None
    except Exception as exc:
        return None, ckpt, f"Erreur chargement ZeroMaskCNN : {exc}"


def _extract_training_history(ckpt_meta: dict[str, Any]) -> list[dict[str, str]]:
    """Lit results/training/training_history.json (format réel du projet), puis fallback checkpoint/CSV."""
    # 1. Fichier JSON réel du projet : results/training/training_history.json
    results_dir = REPO_ROOT / "results"
    if results_dir.exists():
        for json_path in sorted(results_dir.rglob("training_history*.json")):
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    t_list = data.get("train_loss") or data.get("train_losses") or []
                    v_list = data.get("val_loss") or data.get("val_losses") or []
                    if isinstance(t_list, list) and len(t_list) > 0:
                        rows: list[dict[str, str]] = []
                        for idx, t_val in enumerate(t_list):
                            v_val = v_list[idx] if isinstance(v_list, list) and idx < len(v_list) else ""
                            rows.append({
                                "id": f"ep-{idx + 1}",
                                "epoch": f"Époque {idx + 1}",
                                "trainLoss": f"{float(t_val):.6f}" if isinstance(t_val, (int, float)) else str(t_val),
                                "valLoss": f"{float(v_val):.6f}" if isinstance(v_val, (int, float)) else str(v_val),
                            })
                        return rows
            except Exception:
                continue

    # 2. Métadonnées éventuelles dans le checkpoint .pth
    train_hist = ckpt_meta.get("train_losses") or ckpt_meta.get("train_loss")
    val_hist = ckpt_meta.get("val_losses") or ckpt_meta.get("val_loss")
    if isinstance(train_hist, (list, tuple)) and len(train_hist) > 0:
        return [
            {
                "id": f"ep-{idx + 1}",
                "epoch": f"Époque {idx + 1}",
                "trainLoss": f"{float(t_val):.6f}" if isinstance(t_val, (int, float)) else str(t_val),
                "valLoss": (
                    f"{float(val_hist[idx]):.6f}"
                    if isinstance(val_hist, (list, tuple)) and idx < len(val_hist) and isinstance(val_hist[idx], (int, float))
                    else ""
                ),
            }
            for idx, t_val in enumerate(train_hist)
        ]

    # 3. Fallback CSV
    if results_dir.exists():
        for csv_path in sorted(results_dir.rglob("*.csv")):
            name_low = csv_path.name.lower()
            if not any(k in name_low for k in ("loss", "history", "train", "epoch")):
                continue
            try:
                rows = []
                with csv_path.open("r", encoding="utf-8") as fh:
                    for idx, r in enumerate(csv.DictReader(fh), start=1):
                        keys = {k.lower(): v for k, v in r.items() if k}
                        t_v = keys.get("train_loss") or keys.get("train") or ""
                        v_v = keys.get("val_loss") or keys.get("val") or ""
                        ep = keys.get("epoch") or f"Époque {idx}"
                        if t_v or v_v:
                            rows.append({
                                "id": f"ep-{idx}",
                                "epoch": ep if str(ep).startswith("Époque") else f"Époque {ep}",
                                "trainLoss": str(t_v),
                                "valLoss": str(v_v),
                            })
                if rows:
                    return rows
            except Exception:
                continue
    return []


MODEL, CHECKPOINT_PATH, LOAD_ERROR, CKPT_META = _load_inn_model()
ZERO_MODEL, ZEROMASK_PATH, ZEROMASK_ERROR = _load_zeromask_model()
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


def _byte_shuffle_f32(arr: np.ndarray) -> bytes:
    """Regroupe les 4 plans d'octets IEEE-754 float32 (strictement réversible, 0 perte)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if a.size == 0:
        return b""
    return np.ascontiguousarray(a.view(np.uint8).reshape(-1, 4).T).tobytes()


def _byte_unshuffle_f32(data: bytes, n_floats: int) -> np.ndarray:
    """Inverse exacte de _byte_shuffle_f32."""
    if n_floats == 0:
        return np.empty(0, dtype=np.float32)
    return np.ascontiguousarray(np.frombuffer(data, dtype=np.uint8).reshape(4, n_floats).T).view(np.float32).copy()


def _run_zeromask_exact(x: torch.Tensor, orig_norm: np.ndarray, mask: np.ndarray):
    """Reproduit ZeroMaskCNN + option byte-shuffle IEEE-754 (0 réentraînement, exact bit-à-bit)."""
    if ZERO_MODEL is None:
        return None
    raw_bytes = int(x.numel() * x.element_size())
    with torch.no_grad():
        t0 = time.perf_counter()
        transformed = F.pixel_unshuffle(F.pixel_unshuffle(x, 2), 2)
        A, B = torch.chunk(transformed, 2, dim=1)
        predicted_mask = ZERO_MODEL(A) >= 0
        true_mask = B.contiguous().view(torch.int32) == 0
        A_np = A.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
        B_np = B.detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
        pred_np = predicted_mask.detach().cpu().numpy().astype(bool, copy=False)
        true_np = true_mask.detach().cpu().numpy().astype(bool, copy=False)
        correction = true_np ^ pred_np
        nonzero_values = B_np[~true_np]
        packed_correction = np.packbits(correction.reshape(-1))

        # Flux standard IRM-ZEROMASK-ZLIB-v1
        raw_payload = A_np.tobytes() + packed_correction.tobytes() + nonzero_values.tobytes()
        raw_compressed = zlib.compress(raw_payload, level=9)

        # Flux optimisé IRM-ZEROMASK-SHUF-ZLIB-v1 (byte-shuffle IEEE-754 + zlib)
        shuf_a = _byte_shuffle_f32(A_np)
        shuf_nz = _byte_shuffle_f32(nonzero_values)
        shuf_payload = shuf_a + packed_correction.tobytes() + shuf_nz
        shuf_zlib_compressed = zlib.compress(shuf_payload, level=9)

        # Flux optimisé IRM-ZEROMASK-SHUF-LZMA-v1 (byte-shuffle IEEE-754 + LZMA, natif Python)
        shuf_lzma_compressed = lzma.compress(shuf_payload, preset=6)

        candidates = [
            ("IRM-ZEROMASK-ZLIB-v1", raw_compressed, False, "zlib"),
            ("IRM-ZEROMASK-SHUF-ZLIB-v1", shuf_zlib_compressed, True, "zlib"),
            ("IRM-ZEROMASK-SHUF-LZMA-v1", shuf_lzma_compressed, True, "lzma"),
        ]
        codec_name, compressed, use_shuffle, entropy_coder = min(candidates, key=lambda c: len(c[1]))
        encode_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        dec_payload = lzma.decompress(compressed) if entropy_coder == "lzma" else zlib.decompress(compressed)
        a_bytes = int(A_np.nbytes)
        c_bytes = int(packed_correction.nbytes)
        if use_shuffle:
            A_dec = _byte_unshuffle_f32(dec_payload[:a_bytes], A_np.size).reshape(A_np.shape)
        else:
            A_dec = np.frombuffer(dec_payload[:a_bytes], dtype=np.float32).reshape(A_np.shape).copy()
        corr_dec = np.unpackbits(np.frombuffer(dec_payload[a_bytes:a_bytes + c_bytes], dtype=np.uint8))
        corr_dec = corr_dec[: true_np.size].reshape(true_np.shape).astype(bool)
        pred_dec = (ZERO_MODEL(torch.from_numpy(A_dec).to(DEVICE)) >= 0).detach().cpu().numpy().astype(bool)
        recovered_mask = pred_dec ^ corr_dec
        if use_shuffle:
            values_dec = _byte_unshuffle_f32(dec_payload[a_bytes + c_bytes:], nonzero_values.size)
        else:
            values_dec = np.frombuffer(dec_payload[a_bytes + c_bytes:], dtype=np.float32)
        B_dec = np.zeros(B_np.shape, dtype=np.float32)
        B_dec[~recovered_mask] = values_dec
        combined = torch.from_numpy(np.concatenate([A_dec, B_dec], axis=1)).to(DEVICE)
        restored = F.pixel_shuffle(F.pixel_shuffle(combined, 2), 2)
        decode_ms = (time.perf_counter() - t1) * 1000.0

    orig_np = x.detach().cpu().contiguous().numpy()
    rest_np = restored.detach().cpu().contiguous().numpy()
    diff_bits = int(np.count_nonzero(orig_np.view(np.uint32) != rest_np.view(np.uint32)))
    orig_2d = orig_np.squeeze().astype(np.float32)
    rest_2d = rest_np.squeeze().astype(np.float32)
    diff_f32 = np.abs(orig_2d - rest_2d)
    mse_f = 0.0 if diff_bits == 0 else float(np.mean((orig_2d - rest_2d) ** 2))
    mse_b = 0.0 if diff_bits == 0 else (float(np.mean((orig_2d[mask] - rest_2d[mask]) ** 2)) if np.any(mask) else 0.0)
    return {
        "codec": codec_name,
        "checkpoint": ZEROMASK_PATH.name if ZEROMASK_PATH else None,
        "rawBytes": raw_bytes,
        "compressedBytes": len(compressed),
        "rawZlibBytes": len(raw_compressed),
        "maxDiff": 0 if diff_bits == 0 else round(float(diff_f32.max()), 5),
        "diffBits": diff_bits,
        "exactBitwise": diff_bits == 0,
        "psnrFull": None if mse_f == 0 else float(10 * np.log10(1.0 / mse_f)),
        "psnrBrain": None if mse_b == 0 else float(10 * np.log10(1.0 / mse_b)),
        "ssimFull": 1.0 if diff_bits == 0 else _ssim_simple(orig_2d, rest_2d),
        "ssimBrain": 1.0 if diff_bits == 0 else (_ssim_simple(orig_2d[mask], rest_2d[mask]) if np.any(mask) else 1.0),
        "encodeMs": float(encode_ms),
        "decodeMs": float(decode_ms),
    }


@app.get("/health")
def health():
    return {
        "ok": MODEL is not None,
        "checkpoint": str(CHECKPOINT_PATH.relative_to(REPO_ROOT)) if CHECKPOINT_PATH else None,
        "zeroMaskOk": ZERO_MODEL is not None,
        "zeroMaskCheckpoint": str(ZEROMASK_PATH.relative_to(REPO_ROOT)) if ZEROMASK_PATH else None,
        "zeroMaskError": ZEROMASK_ERROR,
        "device": str(DEVICE),
        "format": "IRM-INN-ZIP-v1",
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
            # Format exact IRM-INN-ZIP-v1 (results/compression/inn_compression.py)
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

    # Vrai modèle ZeroMaskCNN (.pth) au format IRM-ZEROMASK-ZLIB-v1
    zero_mask_info = None
    try:
        zero_mask_info = _run_zeromask_exact(x, orig_norm, mask)
    except Exception:
        zero_mask_info = None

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

    # Benchmark ZIP / DEFLATE niveau 6 sur les octets float32 exacts (méthode exacte Untitled1.ipynb, cellule 127)
    zip_deflate_bytes = zlib.compress(orig_norm.astype(np.float32, copy=False).tobytes(), level=6)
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
        "zeroMask": zero_mask_info,
        "jp2": jp2_info,
        "zipFair": zip_fair_info,
    }
