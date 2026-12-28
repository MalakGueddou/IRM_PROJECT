from __future__ import annotations
import base64, importlib.util, io, os, sys, time, zlib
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
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

def _find_architecture_file() -> Optional[Path]:
    for c in REPO_ROOT.rglob("architecture_inn.py"):
        if "node_modules" not in c.parts and ".git" not in c.parts:
            return c
    return None

def _find_checkpoint_file() -> Optional[Path]:
    explicit = os.getenv("MODEL_PATH", "").strip()
    if explicit:
        p = Path(explicit) if Path(explicit).is_absolute() else REPO_ROOT / explicit
        if p.exists():
            return p
    cands = [p for p in REPO_ROOT.rglob("*.pth") if "node_modules" not in p.parts and ".git" not in p.parts]
    if not cands:
        return None
    inn = [p for p in cands if "inn" in p.name.lower() or "lossless" in p.name.lower()]
    pool = inn if inn else cands
    pool.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return pool[0]

def _load_model():
    arch_file = _find_architecture_file()
    if arch_file is None:
        return None, None, "Fichier architecture_inn.py introuvable."
    ckpt_file = _find_checkpoint_file()
    if ckpt_file is None:
        return None, None, "Aucun fichier .pth trouvé."
    spec = importlib.util.spec_from_file_location("architecture_inn", arch_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules["architecture_inn"] = module
    spec.loader.exec_module(module)
    model_cls = getattr(module, "LosslessINNAutoencoder", None)
    if model_cls is None:
        return None, ckpt_file, "LosslessINNAutoencoder introuvable."
    raw = torch.load(ckpt_file, map_location=DEVICE)
    if isinstance(raw, torch.nn.Module):
        model = raw.to(DEVICE)
    else:
        model = model_cls().to(DEVICE)
        sd = raw.get("model_state_dict") or raw.get("state_dict") or raw if isinstance(raw, dict) else raw
        model.load_state_dict(sd, strict=False)
    model.eval()
    return model, ckpt_file, None

MODEL, CHECKPOINT_PATH, LOAD_ERROR = _load_model()

def _to_u8(t: torch.Tensor) -> np.ndarray:
    a = t.detach().cpu().squeeze().numpy()
    if a.dtype != np.uint8:
        a = a.astype(np.float32)
        if a.max() <= 1.0:
            a *= 255.0
        a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    return a

def _to_bytes(obj) -> bytes:
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous().numpy().tobytes()
    if isinstance(obj, np.ndarray):
        return np.ascontiguousarray(obj).tobytes()
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()

def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = 0.01**2, 0.03**2
    ma, mb = float(a.mean()), float(b.mean())
    va, vb = float(a.var()), float(b.var())
    cov = float(((a - ma) * (b - mb)).mean())
    return float(((2*ma*mb + c1)*(2*cov + c2)) / ((ma**2 + mb**2 + c1)*(va + vb + c2)))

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
        raise HTTPException(status_code=503, detail=LOAD_ERROR or "Modèle non chargé.")
    content = await file.read()
    size, fn = 128, (file.filename or "image.png")
    if fn.lower().endswith(".npy"):
        arr = np.load(io.BytesIO(content)).astype(np.float32)
        if arr.max() > 1.0:
            arr /= 255.0
        orig_u8 = np.array(Image.fromarray((np.clip(arr, 0, 1)*255).astype(np.uint8)).resize((size, size)), dtype=np.uint8)
    else:
        img = Image.open(io.BytesIO(content)).convert("L")
        img.thumbnail((size, size))
        canvas = Image.new("L", (size, size), 0)
        canvas.paste(img, ((size - img.width)//2, (size - img.height)//2))
        orig_u8 = np.array(canvas, dtype=np.uint8)
    orig_n = orig_u8.astype(np.float32) / 255.0
    x = torch.from_numpy(orig_n).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        t0 = time.perf_counter()
        A_enc, res = MODEL.encode(x)
        comp = zlib.compress(_to_bytes(A_enc) + _to_bytes(res), level=6)
        enc_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        rec = MODEL.decode(A_enc, res)
        dec_ms = (time.perf_counter() - t1) * 1000.0
    rec_u8 = _to_u8(rec)
    rec_n = rec_u8.astype(np.float32) / 255.0
    mask = orig_n > 0.05
    diff = np.abs(orig_u8.astype(np.int16) - rec_u8.astype(np.int16))
    mse_f = float(np.mean((orig_n - rec_n)**2))
    mse_b = float(np.mean((orig_n[mask] - rec_n[mask])**2)) if np.any(mask) else 0.0
    return {
        "size": size,
        "checkpoint": CHECKPOINT_PATH.name if CHECKPOINT_PATH else None,
        "originalU8": orig_u8.flatten().tolist(),
        "reconstructedU8": rec_u8.flatten().tolist(),
        "compressedPayloadB64": base64.b64encode(comp).decode("ascii"),
        "rawBytes": int(orig_u8.nbytes),
        "compressedBytes": len(comp),
        "maxDiff": int(diff.max()),
        "meanDiff": float(diff.mean()),
        "mseFull": mse_f,
        "mseBrain": mse_b,
        "psnrFull": None if mse_f == 0 else float(10*np.log10(1.0/mse_f)),
        "psnrBrain": None if mse_b == 0 else float(10*np.log10(1.0/mse_b)),
        "ssimFull": _ssim(orig_n, rec_n),
        "ssimBrain": _ssim(orig_n[mask], rec_n[mask]) if np.any(mask) else 1.0,
        "brainPixelRatio": float(mask.mean()),
        "encodeMs": float(enc_ms),
        "decodeMs": float(dec_ms),
    }
