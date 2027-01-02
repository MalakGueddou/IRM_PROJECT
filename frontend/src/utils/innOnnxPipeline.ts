import * as ort from 'onnxruntime-web/wasm';
import lzmaWorkerUrl from 'lzma/src/lzma_worker-min.js?url';
import {
  buildHistogram,
  bytesToHexPreview,
  CompressionRunResult,
  computePsnr,
  computeSsim,
  loadImage,
} from './mriProcessing';

const ONNX_MODEL_URL = '/models/inn_predictor.onnx';
const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

let sessionPromise: Promise<ort.InferenceSession> | null = null;
let lzmaWorker: Worker | null = null;
let lzmaJobSeq = 1;
const lzmaCallbacks = new Map<
  number,
  { resolve: (bytes: Uint8Array) => void; reject: (err: Error) => void }
>();

function getLzmaWorker(): Worker {
  if (typeof Worker === 'undefined') {
    throw new Error('Web Workers indisponibles dans ce navigateur pour la compression LZMA.');
  }
  if (!lzmaWorker) {
    lzmaWorker = new Worker(lzmaWorkerUrl);
    lzmaWorker.onmessage = (e: MessageEvent<{ action: number; cbn: number; result?: number[]; error?: unknown }>) => {
      const { action, cbn, result, error } = e.data || {};
      if (action === 3) return; // progress
      const cb = lzmaCallbacks.get(cbn);
      if (!cb) return;
      lzmaCallbacks.delete(cbn);
      if (error || !result) {
        cb.reject(error instanceof Error ? error : new Error(String(error || 'Erreur LZMA')));
      } else {
        cb.resolve(new Uint8Array(result));
      }
    };
    lzmaWorker.onerror = (ev) => {
      const err = new Error(ev.message || 'Erreur dans le worker LZMA');
      for (const [, cb] of lzmaCallbacks) {
        cb.reject(err);
      }
      lzmaCallbacks.clear();
      lzmaWorker = null;
    };
  }
  return lzmaWorker;
}

function compressLzma(bytes: Uint8Array, mode = 6): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    const worker = getLzmaWorker();
    const cbn = lzmaJobSeq++;
    lzmaCallbacks.set(cbn, { resolve, reject });
    worker.postMessage({
      action: 1,
      cbn,
      data: Array.from(bytes),
      mode,
    });
  });
}

function decompressLzma(bytes: Uint8Array): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    const worker = getLzmaWorker();
    const cbn = lzmaJobSeq++;
    lzmaCallbacks.set(cbn, { resolve, reject });
    worker.postMessage({
      action: 2,
      cbn,
      data: Array.from(bytes),
    });
  });
}

export async function getInnOnnxSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      ort.env.wasm.wasmPaths = ORT_WASM_CDN;

      const res = await fetch(ONNX_MODEL_URL, { cache: 'no-cache' });
      const contentType = res.headers.get('content-type') || '';
      if (!res.ok || contentType.includes('text/html')) {
        throw new Error(
          'Modèle ONNX introuvable (/models/inn_predictor.onnx). Exécutez « python export_inn_onnx.py » sur votre PC puis poussez frontend/public/models/inn_predictor.onnx sur GitHub.'
        );
      }
      const modelBuffer = await res.arrayBuffer();
      if (modelBuffer.byteLength < 1000) {
        throw new Error('Le fichier inn_predictor.onnx est invalide ou vide.');
      }
      return ort.InferenceSession.create(new Uint8Array(modelBuffer), {
        executionProviders: ['wasm'],
      });
    })().catch((err) => {
      sessionPromise = null;
      throw err;
    });
  }
  return sessionPromise;
}

function pixelUnshuffle2xF32(src: Float32Array, h: number, w: number, c: number): Float32Array {
  const nh = h >> 1;
  const nw = w >> 1;
  const nc = c * 4;
  const out = new Float32Array(nc * nh * nw);
  for (let ch = 0; ch < c; ch++) {
    for (let y = 0; y < nh; y++) {
      for (let x = 0; x < nw; x++) {
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const outCh = ch * 4 + dy * 2 + dx;
            out[outCh * nh * nw + y * nw + x] =
              src[ch * h * w + (y * 2 + dy) * w + (x * 2 + dx)];
          }
        }
      }
    }
  }
  return out;
}

function pixelShuffle2xF32(src: Float32Array, h: number, w: number, c: number): Float32Array {
  const nh = h * 2;
  const nw = w * 2;
  const nc = c >> 2;
  const out = new Float32Array(nc * nh * nw);
  for (let ch = 0; ch < nc; ch++) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        for (let dy = 0; dy < 2; dy++) {
          for (let dx = 0; dx < 2; dx++) {
            const inCh = ch * 4 + dy * 2 + dx;
            out[ch * nh * nw + (y * 2 + dy) * nw + (x * 2 + dx)] =
              src[inCh * h * w + y * w + x];
          }
        }
      }
    }
  }
  return out;
}

function pack30Bits(values: Uint32Array): Uint8Array {
  const totalBits = values.length * 30;
  const out = new Uint8Array(Math.ceil(totalBits / 8));
  let bitBuf = 0;
  let bitCount = 0;
  let outIdx = 0;

  for (let i = 0; i < values.length; i++) {
    const v = values[i] & 0x3fffffff;
    for (let b = 29; b >= 0; b--) {
      bitBuf = (bitBuf << 1) | ((v >>> b) & 1);
      bitCount++;
      if (bitCount === 8) {
        out[outIdx++] = bitBuf;
        bitBuf = 0;
        bitCount = 0;
      }
    }
  }
  if (bitCount > 0) {
    out[outIdx++] = bitBuf << (8 - bitCount);
  }
  return out;
}

function unpack30Bits(packed: Uint8Array, count: number): Uint32Array {
  const out = new Uint32Array(count);
  let byteIdx = 0;
  let bitIdx = 0;
  let curByte = packed[0] ?? 0;

  for (let i = 0; i < count; i++) {
    let val = 0;
    for (let b = 0; b < 30; b++) {
      const bit = (curByte >>> (7 - bitIdx)) & 1;
      val = ((val << 1) | bit) >>> 0;
      bitIdx++;
      if (bitIdx === 8) {
        bitIdx = 0;
        byteIdx++;
        curByte = packed[byteIdx] ?? 0;
      }
    }
    out[i] = val >>> 0;
  }
  return out;
}

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function buildStoredZip(entries: { name: string; data: Uint8Array }[]): Uint8Array {
  const encoder = new TextEncoder();
  const localParts: Uint8Array[] = [];
  const centralParts: Uint8Array[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = encoder.encode(entry.name);
    const crc = crc32(entry.data);
    const size = entry.data.byteLength;

    const localHeader = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(localHeader.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0, true);
    lv.setUint16(8, 0, true); // STORE
    lv.setUint16(10, 0, true);
    lv.setUint16(12, 0, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, size, true);
    lv.setUint32(22, size, true);
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true);
    localHeader.set(nameBytes, 30);

    const centralHeader = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(centralHeader.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, size, true);
    cv.setUint32(24, size, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    centralHeader.set(nameBytes, 46);

    localParts.push(localHeader, entry.data);
    centralParts.push(centralHeader);
    offset += localHeader.byteLength + size;
  }

  const centralSize = centralParts.reduce((s, p) => s + p.byteLength, 0);
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  const totalLen = offset + centralSize + eocd.byteLength;
  const out = new Uint8Array(totalLen);
  let pos = 0;
  for (const part of localParts) {
    out.set(part, pos);
    pos += part.byteLength;
  }
  for (const part of centralParts) {
    out.set(part, pos);
    pos += part.byteLength;
  }
  out.set(eocd, pos);
  return out;
}

function bilinearResizeFloat32(
  src: Float32Array,
  srcH: number,
  srcW: number,
  dstH: number,
  dstW: number
): Float32Array {
  const out = new Float32Array(dstH * dstW);
  for (let y = 0; y < dstH; y++) {
    const sy = ((y + 0.5) * srcH) / dstH - 0.5;
    const y0 = Math.max(0, Math.min(srcH - 1, Math.floor(sy)));
    const y1 = Math.min(srcH - 1, y0 + 1);
    const wy = Math.max(0, sy - y0);
    for (let x = 0; x < dstW; x++) {
      const sx = ((x + 0.5) * srcW) / dstW - 0.5;
      const x0 = Math.max(0, Math.min(srcW - 1, Math.floor(sx)));
      const x1 = Math.min(srcW - 1, x0 + 1);
      const wx = Math.max(0, sx - x0);
      const v00 = src[y0 * srcW + x0];
      const v01 = src[y0 * srcW + x1];
      const v10 = src[y1 * srcW + x0];
      const v11 = src[y1 * srcW + x1];
      const v =
        v00 * (1 - wx) * (1 - wy) +
        v01 * wx * (1 - wy) +
        v10 * (1 - wx) * wy +
        v11 * wx * wy;
      out[y * dstW + x] = v;
    }
  }
  return out;
}

async function parseNpySlice(
  file: File,
  targetSize = 128
): Promise<{ origNorm: Float32Array; origU8: Uint8Array }> {
  const buf = await file.arrayBuffer();
  const u8 = new Uint8Array(buf);
  if (
    u8.length < 10 ||
    u8[0] !== 0x93 ||
    u8[1] !== 0x4e ||
    u8[2] !== 0x55 ||
    u8[3] !== 0x4d ||
    u8[4] !== 0x50 ||
    u8[5] !== 0x59
  ) {
    throw new Error('Fichier .npy invalide (en-tête NUMPY absent).');
  }

  const major = u8[6];
  const view = new DataView(buf);
  let headerLen: number;
  let dataOffset: number;
  if (major === 1) {
    headerLen = view.getUint16(8, true);
    dataOffset = 10 + headerLen;
  } else {
    headerLen = view.getUint32(8, true);
    dataOffset = 12 + headerLen;
  }

  const headerText = new TextDecoder('latin1').decode(u8.subarray(dataOffset - headerLen, dataOffset));
  const descrMatch = headerText.match(/'descr'\s*:\s*'([^']+)'/);
  const fortranMatch = headerText.match(/'fortran_order'\s*:\s*(True|False)/);
  const shapeMatch = headerText.match(/'shape'\s*:\s*\(([^)]*)\)/);
  if (!descrMatch || !shapeMatch) {
    throw new Error('Impossible de lire les métadonnées shape/descr du fichier .npy.');
  }

  const descr = descrMatch[1];
  const fortranOrder = fortranMatch?.[1] === 'True';
  const rawDims = shapeMatch[1]
    .split(',')
    .map((s) => parseInt(s.trim(), 10))
    .filter((n) => Number.isFinite(n) && n > 0);
  const dims = rawDims.filter((d) => d > 1);
  if (dims.length !== 2) {
    throw new Error(`Le fichier .npy doit contenir une coupe 2D (shape trouvé : ${rawDims.join('×')}).`);
  }
  const [h, w] = dims;
  const total = h * w;
  const rawF32 = new Float32Array(total);
  const littleEndian = descr[0] !== '>';

  for (let i = 0; i < total; i++) {
    let val: number;
    if (descr.endsWith('f4')) {
      val = view.getFloat32(dataOffset + i * 4, littleEndian);
    } else if (descr.endsWith('f8')) {
      val = view.getFloat64(dataOffset + i * 8, littleEndian);
    } else if (descr.endsWith('u1')) {
      val = u8[dataOffset + i];
    } else if (descr.endsWith('u2')) {
      val = view.getUint16(dataOffset + i * 2, littleEndian);
    } else if (descr.endsWith('i2')) {
      val = view.getInt16(dataOffset + i * 2, littleEndian);
    } else if (descr.endsWith('i4')) {
      val = view.getInt32(dataOffset + i * 4, littleEndian);
    } else {
      throw new Error(`Type NumPy non pris en charge : ${descr}`);
    }
    rawF32[i] = Number.isFinite(val) ? val : 0;
  }

  let ordered = rawF32;
  if (fortranOrder) {
    ordered = new Float32Array(total);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        ordered[y * w + x] = rawF32[x * h + y];
      }
    }
  }

  let maxVal = 0;
  for (let i = 0; i < ordered.length; i++) {
    if (ordered[i] > maxVal) maxVal = ordered[i];
  }
  if (maxVal > 1.0) {
    const scale = maxVal > 255.0 ? maxVal : 255.0;
    for (let i = 0; i < ordered.length; i++) ordered[i] /= scale;
  }
  for (let i = 0; i < ordered.length; i++) {
    if (ordered[i] < 0) ordered[i] = 0;
    else if (ordered[i] > 1) ordered[i] = 1;
  }

  const origNorm =
    h === targetSize && w === targetSize
      ? ordered
      : bilinearResizeFloat32(ordered, h, w, targetSize, targetSize);
  for (let i = 0; i < origNorm.length; i++) {
    if (origNorm[i] < 0) origNorm[i] = 0;
    else if (origNorm[i] > 1) origNorm[i] = 1;
  }

  const origU8 = new Uint8Array(targetSize * targetSize);
  for (let i = 0; i < origU8.length; i++) {
    origU8[i] = Math.min(255, Math.max(0, Math.round(origNorm[i] * 255)));
  }
  return { origNorm, origU8 };
}

async function loadImageSlice(
  src: string,
  size = 128
): Promise<{ origNorm: Float32Array; origU8: Uint8Array }> {
  const img = await loadImage(src);
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Contexte Canvas 2D indisponible.');

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, size, size);
  const scale = Math.min(size / img.width, size / img.height);
  const dw = Math.round(img.width * scale);
  const dh = Math.round(img.height * scale);
  ctx.drawImage(img, Math.round((size - dw) / 2), Math.round((size - dh) / 2), dw, dh);

  const rgba = ctx.getImageData(0, 0, size, size).data;
  const origU8 = new Uint8Array(size * size);
  const origNorm = new Float32Array(size * size);
  for (let i = 0; i < size * size; i++) {
    const g = Math.round(0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]);
    origU8[i] = g;
    origNorm[i] = g / 255.0;
  }
  return { origNorm, origU8 };
}

async function runOnnxPredictor(
  session: ort.InferenceSession,
  aData: Float32Array
): Promise<Float32Array> {
  const inputName = session.inputNames[0] || 'A';
  const outputName = session.outputNames[0] || 'prediction';
  const tensor = new ort.Tensor('float32', new Float32Array(aData), [1, 8, 32, 32]);
  const outputs = await session.run({ [inputName]: tensor });
  const outTensor = outputs[outputName];
  if (!outTensor) {
    throw new Error('Sortie « prediction » absente du modèle ONNX.');
  }
  return new Float32Array(outTensor.data as Float32Array);
}

export async function runRealInnOnnxCompression(
  file: File,
  previewUrl: string | null,
  brainThreshold = 0.05
): Promise<CompressionRunResult> {
  const size = 128;
  const isNpy = file.name.toLowerCase().endsWith('.npy');
  const { origNorm, origU8 } = isNpy
    ? await parseNpySlice(file, size)
    : await loadImageSlice(previewUrl || URL.createObjectURL(file), size);

  const session = await getInnOnnxSession();

  const brainMask = new Uint8Array(size * size);
  let brainCount = 0;
  for (let i = 0; i < origNorm.length; i++) {
    if (origNorm[i] > brainThreshold) {
      brainMask[i] = 1;
      brainCount++;
    }
  }

  // =========================================================
  // 1. Encodage réel LosslessINNAutoencoder + IRM-INN-LZMA-v1
  // =========================================================
  const t0 = performance.now();

  const u1 = pixelUnshuffle2xF32(origNorm, size, size, 1);
  const u2 = pixelUnshuffle2xF32(u1, 64, 64, 4);
  const groupSize = 8 * 32 * 32; // 8 192
  const A = new Float32Array(u2.subarray(0, groupSize));
  const B = new Float32Array(u2.subarray(groupSize, groupSize * 2));

  const prediction = await runOnnxPredictor(session, A);
  const predBits = new Uint32Array(prediction.buffer, prediction.byteOffset, prediction.length);
  const bBits = new Uint32Array(B.buffer, B.byteOffset, B.length);
  const residual = new Uint32Array(groupSize);
  let maxRes = 0;
  let zerosB = 0;

  for (let i = 0; i < groupSize; i++) {
    const r = (bBits[i] ^ predBits[i]) >>> 0;
    residual[i] = r;
    if (r > maxRes) maxRes = r;
    if (B[i] === 0) zerosB++;
  }

  const use30Bits = maxRes < 0x40000000;
  const residualRaw = use30Bits
    ? pack30Bits(residual)
    : new Uint8Array(residual.buffer, residual.byteOffset, residual.byteLength);

  // 4 plans d'octets de A_encoded (float32 little-endian)
  const aRawBytes = new Uint8Array(A.buffer, A.byteOffset, A.byteLength);
  const planes: Uint8Array[] = [
    new Uint8Array(groupSize),
    new Uint8Array(groupSize),
    new Uint8Array(groupSize),
    new Uint8Array(groupSize),
  ];
  for (let i = 0; i < groupSize; i++) {
    planes[0][i] = aRawBytes[i * 4];
    planes[1][i] = aRawBytes[i * 4 + 1];
    planes[2][i] = aRawBytes[i * 4 + 2];
    planes[3][i] = aRawBytes[i * 4 + 3];
  }

  const [lzmaA1, lzmaA2, lzmaA3, lzmaA4, lzmaRes] = await Promise.all([
    compressLzma(planes[0], 6),
    compressLzma(planes[1], 6),
    compressLzma(planes[2], 6),
    compressLzma(planes[3], 6),
    compressLzma(residualRaw, 6),
  ]);

  const rawBytes = origNorm.byteLength; // 65 536 o (float32)
  const manifest = {
    format: 'IRM-INN-LZMA-v1',
    engine: 'onnxruntime-web',
    images: 1,
    input_shape: [1, 1, size, size],
    input_dtype: 'float32',
    original_tensor_bytes: rawBytes,
    residual_bits: use30Bits ? 30 : 32,
    streams: [
      { member: 'A_byte_1.dat.lzma', compressed_bytes: lzmaA1.byteLength },
      { member: 'A_byte_2.dat.lzma', compressed_bytes: lzmaA2.byteLength },
      { member: 'A_byte_3.dat.lzma', compressed_bytes: lzmaA3.byteLength },
      { member: 'A_byte_4.dat.lzma', compressed_bytes: lzmaA4.byteLength },
      {
        member: use30Bits ? 'residual_30bits.dat.lzma' : 'residual_32bits.dat.lzma',
        compressed_bytes: lzmaRes.byteLength,
      },
    ],
  };

  const compressedPayload = buildStoredZip([
    { name: 'A_byte_1.dat.lzma', data: lzmaA1 },
    { name: 'A_byte_2.dat.lzma', data: lzmaA2 },
    { name: 'A_byte_3.dat.lzma', data: lzmaA3 },
    { name: 'A_byte_4.dat.lzma', data: lzmaA4 },
    {
      name: use30Bits ? 'residual_30bits.dat.lzma' : 'residual_32bits.dat.lzma',
      data: lzmaRes,
    },
    { name: 'manifest.json', data: new TextEncoder().encode(JSON.stringify(manifest, null, 2)) },
  ]);

  const encodeMs = performance.now() - t0;

  // =========================================================
  // 2. Décodage réel LZMA + prédicteur ONNX + XOR inverse
  // =========================================================
  const t1 = performance.now();

  const [decA1, decA2, decA3, decA4, decResRaw] = await Promise.all([
    decompressLzma(lzmaA1),
    decompressLzma(lzmaA2),
    decompressLzma(lzmaA3),
    decompressLzma(lzmaA4),
    decompressLzma(lzmaRes),
  ]);

  const recABytes = new Uint8Array(groupSize * 4);
  for (let i = 0; i < groupSize; i++) {
    recABytes[i * 4] = decA1[i];
    recABytes[i * 4 + 1] = decA2[i];
    recABytes[i * 4 + 2] = decA3[i];
    recABytes[i * 4 + 3] = decA4[i];
  }
  const aDecoded = new Float32Array(recABytes.buffer);

  const resDecoded = use30Bits
    ? unpack30Bits(decResRaw, groupSize)
    : new Uint32Array(decResRaw.buffer, decResRaw.byteOffset, groupSize);

  const predDecode = await runOnnxPredictor(session, aDecoded);
  const predDecodeBits = new Uint32Array(
    predDecode.buffer,
    predDecode.byteOffset,
    predDecode.length
  );
  const recBBits = new Uint32Array(groupSize);
  for (let i = 0; i < groupSize; i++) {
    recBBits[i] = (resDecoded[i] ^ predDecodeBits[i]) >>> 0;
  }
  const bDecoded = new Float32Array(recBBits.buffer);

  const merged = new Float32Array(groupSize * 2);
  merged.set(aDecoded, 0);
  merged.set(bDecoded, groupSize);
  const s1 = pixelShuffle2xF32(merged, 32, 32, 16);
  const reconstructedNorm = pixelShuffle2xF32(s1, 64, 64, 4);

  const decodeMs = performance.now() - t1;

  // =========================================================
  // 3. Vérification bit-à-bit exacte & métriques
  // =========================================================
  const origBits = new Uint32Array(origNorm.buffer, origNorm.byteOffset, origNorm.length);
  const reconBits = new Uint32Array(
    reconstructedNorm.buffer,
    reconstructedNorm.byteOffset,
    reconstructedNorm.length
  );

  let diffBits = 0;
  let maxDiff = 0;
  let sumDiff = 0;
  let mseFullSum = 0;
  let mseBrainSum = 0;
  const reconstructedU8 = new Uint8Array(size * size);

  for (let i = 0; i < origNorm.length; i++) {
    if (origBits[i] !== reconBits[i]) diffBits++;
    const d = Math.abs(origNorm[i] - reconstructedNorm[i]);
    if (d > maxDiff) maxDiff = d;
    sumDiff += d;
    mseFullSum += d * d;
    if (brainMask[i]) mseBrainSum += d * d;
    reconstructedU8[i] = Math.min(255, Math.max(0, Math.round(reconstructedNorm[i] * 255)));
  }

  const mseFull = diffBits === 0 ? 0 : mseFullSum / origNorm.length;
  const mseBrain = diffBits === 0 ? 0 : brainCount > 0 ? mseBrainSum / brainCount : 0;
  const exactBitwise = diffBits === 0;
  const compressedBytes = compressedPayload.byteLength;
  const reductionPct = rawBytes > 0 ? ((rawBytes - compressedBytes) / rawBytes) * 100 : 0;
  const ratio = compressedBytes > 0 ? rawBytes / compressedBytes : 1;

  return {
    codec: 'inn-xor',
    size,
    originalU8: origU8,
    originalNorm: origNorm,
    reconstructedU8,
    reconstructedNorm,
    brainMask,
    brainThreshold,
    rawBytes,
    compressedBytes,
    compressedPayload,
    reductionPct,
    ratio,
    maxDiff: exactBitwise ? 0 : maxDiff,
    meanDiff: exactBitwise ? 0 : sumDiff / origNorm.length,
    diffBits,
    exactBitwise,
    isLossless: exactBitwise,
    psnrFull: exactBitwise ? Infinity : computePsnr(origNorm, reconstructedNorm),
    psnrBrain: exactBitwise ? Infinity : computePsnr(origNorm, reconstructedNorm, brainMask),
    ssimFull: exactBitwise ? 1 : computeSsim(origNorm, reconstructedNorm, size),
    ssimBrain: exactBitwise ? 1 : computeSsim(origNorm, reconstructedNorm, size, brainMask),
    brainPixelRatio: brainCount / (size * size),
    zeroRatioB: zerosB / groupSize,
    encodeMs,
    decodeMs,
    encodedPreviewHex: bytesToHexPreview(compressedPayload, 14),
    histogram: buildHistogram(origU8, 32),
    mseFull,
    mseBrain,
    engineLabel: 'INN ONNX + 30 bits + LZMA (réel)',
  };
}
