export type CodecMode = 'inn-xor' | 'zeromask' | 'jpeg';

export interface HistogramBin {
  bin: number;
  rangeStart: number;
  count: number;
}

export interface CompressionRunResult {
  codec: CodecMode;
  size: number;
  originalU8: Uint8Array;
  originalNorm: Float32Array;
  reconstructedU8: Uint8Array;
  reconstructedNorm: Float32Array;
  brainMask: Uint8Array;
  brainThreshold: number;
  rawBytes: number;
  compressedBytes: number;
  compressedPayload: Uint8Array;
  reductionPct: number;
  ratio: number;
  maxDiff: number;
  meanDiff: number;
  diffBits?: number;
  exactBitwise?: boolean;
  isLossless: boolean;
  psnrFull: number;
  psnrBrain: number;
  ssimFull: number;
  ssimBrain: number;
  brainPixelRatio: number;
  zeroRatioB: number;
  encodeMs: number;
  decodeMs: number;
  encodedPreviewHex: string;
  histogram: HistogramBin[];
  jp2Benchmark?: {
    compressedBytes: number;
    maxDiff: number;
    psnrFull: number;
    psnrBrain: number;
    ssimFull: number;
    ssimBrain: number;
  } | null;
  zeroMaskBenchmark?: {
    checkpoint: string | null;
    rawBytes: number;
    compressedBytes: number;
    maxDiff: number;
    exactBitwise: boolean;
    psnrFull: number;
    psnrBrain: number;
    ssimFull: number;
    ssimBrain: number;
  } | null;
  zipFairBenchmark?: {
    compressedBytes: number;
    rawBytes: number;
  } | null;
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    if (!src.startsWith('data:') && !src.startsWith('blob:')) {
      img.crossOrigin = 'anonymous';
    }
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Impossible de charger cette image.'));
    img.src = src;
  });
}

function pixelUnshuffle2x(src: Uint8Array, h: number, w: number, c: number): Uint8Array {
  const nh = h >> 1;
  const nw = w >> 1;
  const nc = c * 4;
  const out = new Uint8Array(nc * nh * nw);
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

function pixelShuffle2x(src: Uint8Array, h: number, w: number, c: number): Uint8Array {
  const nh = h * 2;
  const nw = w * 2;
  const nc = c >> 2;
  const out = new Uint8Array(nc * nh * nw);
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

async function deflateBytes(input: Uint8Array): Promise<Uint8Array> {
  if (typeof CompressionStream !== 'undefined') {
    const stream = new CompressionStream('deflate');
    const bufferPromise = new Response(stream.readable).arrayBuffer();
    const writer = stream.writable.getWriter();
    const copy = new Uint8Array(input.byteLength);
    copy.set(input);
    const writePromise = writer.write(copy).then(() => writer.close());
    const [buffer] = await Promise.all([bufferPromise, writePromise]);
    return new Uint8Array(buffer);
  }
  const out: number[] = [];
  let i = 0;
  while (i < input.length) {
    let run = 1;
    while (i + run < input.length && input[i + run] === input[i] && run < 255) run++;
    out.push(run, input[i]);
    i += run;
  }
  return new Uint8Array(out);
}

async function inflateBytes(compressed: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream !== 'undefined') {
    const stream = new DecompressionStream('deflate');
    const bufferPromise = new Response(stream.readable).arrayBuffer();
    const writer = stream.writable.getWriter();
    const copy = new Uint8Array(compressed.byteLength);
    copy.set(compressed);
    const writePromise = writer.write(copy).then(() => writer.close());
    const [buffer] = await Promise.all([bufferPromise, writePromise]);
    return new Uint8Array(buffer);
  }
  const out: number[] = [];
  for (let i = 0; i < compressed.length; i += 2) {
    const run = compressed[i];
    const val = compressed[i + 1];
    for (let k = 0; k < run; k++) out.push(val);
  }
  return new Uint8Array(out);
}

function bytesToHexPreview(bytes: Uint8Array, limit = 14): string {
  return Array.from(bytes.slice(0, limit))
    .map((b) => b.toString(16).padStart(2, '0').toUpperCase())
    .join(' ');
}

function base64ToUint8(base64: string): Uint8Array {
  const binary = atob(base64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

function computePsnr(a: Float32Array, b: Float32Array, mask?: Uint8Array): number {
  let sum = 0;
  let count = 0;
  for (let i = 0; i < a.length; i++) {
    if (mask && !mask[i]) continue;
    const d = a[i] - b[i];
    sum += d * d;
    count++;
  }
  if (count === 0) return 0;
  const mse = sum / count;
  if (mse === 0) return Infinity;
  return 10 * Math.log10(1.0 / mse);
}

function computeSsim(
  a: Float32Array,
  b: Float32Array,
  size: number,
  mask?: Uint8Array
): number {
  const c1 = 0.01 * 0.01;
  const c2 = 0.03 * 0.03;
  const win = 8;
  let total = 0;
  let windows = 0;

  for (let by = 0; by < size; by += win) {
    for (let bx = 0; bx < size; bx += win) {
      let sA = 0;
      let sB = 0;
      let n = 0;
      for (let dy = 0; dy < win; dy++) {
        for (let dx = 0; dx < win; dx++) {
          const idx = (by + dy) * size + (bx + dx);
          if (mask && !mask[idx]) continue;
          sA += a[idx];
          sB += b[idx];
          n++;
        }
      }
      if (n < 4) continue;
      const mA = sA / n;
      const mB = sB / n;
      let vA = 0;
      let vB = 0;
      let cov = 0;
      for (let dy = 0; dy < win; dy++) {
        for (let dx = 0; dx < win; dx++) {
          const idx = (by + dy) * size + (bx + dx);
          if (mask && !mask[idx]) continue;
          const da = a[idx] - mA;
          const db = b[idx] - mB;
          vA += da * da;
          vB += db * db;
          cov += da * db;
        }
      }
      vA /= n;
      vB /= n;
      cov /= n;
      total += ((2 * mA * mB + c1) * (2 * cov + c2)) / ((mA * mA + mB * mB + c1) * (vA + vB + c2));
      windows++;
    }
  }
  return windows > 0 ? total / windows : 1;
}

function buildHistogram(u8: Uint8Array, numBins = 32): HistogramBin[] {
  const counts = new Array<number>(numBins).fill(0);
  const binSize = 256 / numBins;
  for (let i = 0; i < u8.length; i++) {
    const idx = Math.min(numBins - 1, Math.floor(u8[i] / binSize));
    counts[idx]++;
  }
  return counts.map((count, bin) => ({
    bin,
    rangeStart: Math.round(bin * binSize),
    count,
  }));
}

export async function runMriCompressionPipeline(
  src: string,
  codec: CodecMode,
  jpegQuality = 60,
  brainThreshold = 0.05
): Promise<CompressionRunResult> {
  const size = 128;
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

  const imgData = ctx.getImageData(0, 0, size, size);
  const rgba = imgData.data;

  const originalU8 = new Uint8Array(size * size);
  const originalNorm = new Float32Array(size * size);
  const brainMask = new Uint8Array(size * size);
  let brainCount = 0;

  for (let i = 0; i < size * size; i++) {
    const g = Math.round(0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]);
    originalU8[i] = g;
    const norm = g / 255;
    originalNorm[i] = norm;
    if (norm > brainThreshold) {
      brainMask[i] = 1;
      brainCount++;
    }
    rgba[i * 4] = g;
    rgba[i * 4 + 1] = g;
    rgba[i * 4 + 2] = g;
    rgba[i * 4 + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);

  const u1 = pixelUnshuffle2x(originalU8, 128, 128, 1);
  const u2 = pixelUnshuffle2x(u1, 64, 64, 4);
  const halfLen = 8 * 32 * 32;
  const groupA = u2.slice(0, halfLen);
  const groupB = u2.slice(halfLen);

  let zerosB = 0;
  for (let i = 0; i < halfLen; i++) {
    if (groupB[i] === 0) zerosB++;
  }

  let reconstructedU8: Uint8Array;
  let compressedPayload: Uint8Array;
  let encodeMs = 0;
  let decodeMs = 0;

  if (codec === 'inn-xor') {
    const t0 = performance.now();
    const residual = new Uint8Array(halfLen);
    for (let i = 0; i < halfLen; i++) {
      residual[i] = groupB[i] ^ groupA[i];
    }
    const payload = new Uint8Array(u2.length);
    payload.set(groupA, 0);
    payload.set(residual, halfLen);
    compressedPayload = await deflateBytes(payload);
    encodeMs = performance.now() - t0;

    const t1 = performance.now();
    const inflated = await inflateBytes(compressedPayload);
    const recA = inflated.slice(0, halfLen);
    const recRes = inflated.slice(halfLen);
    const recB = new Uint8Array(halfLen);
    for (let i = 0; i < halfLen; i++) {
      recB[i] = recRes[i] ^ recA[i];
    }
    const merged = new Uint8Array(u2.length);
    merged.set(recA, 0);
    merged.set(recB, halfLen);
    const s1 = pixelShuffle2x(merged, 32, 32, 16);
    reconstructedU8 = pixelShuffle2x(s1, 64, 64, 4);
    decodeMs = performance.now() - t1;
  } else if (codec === 'zeromask') {
    const t0 = performance.now();
    const maskByteLen = halfLen >> 3;
    const maskBits = new Uint8Array(maskByteLen);
    const nonZeros: number[] = [];
    for (let i = 0; i < halfLen; i++) {
      if (groupB[i] !== 0) {
        maskBits[i >> 3] |= 1 << (i & 7);
        nonZeros.push(groupB[i]);
      }
    }
    const payload = new Uint8Array(halfLen + maskByteLen + nonZeros.length);
    payload.set(groupA, 0);
    payload.set(maskBits, halfLen);
    payload.set(nonZeros, halfLen + maskByteLen);
    compressedPayload = await deflateBytes(payload);
    encodeMs = performance.now() - t0;

    const t1 = performance.now();
    const inflated = await inflateBytes(compressedPayload);
    const recA = inflated.slice(0, halfLen);
    const recMask = inflated.slice(halfLen, halfLen + maskByteLen);
    const recVals = inflated.slice(halfLen + maskByteLen);
    const recB = new Uint8Array(halfLen);
    let cursor = 0;
    for (let i = 0; i < halfLen; i++) {
      if ((recMask[i >> 3] & (1 << (i & 7))) !== 0) {
        recB[i] = recVals[cursor++];
      }
    }
    const merged = new Uint8Array(u2.length);
    merged.set(recA, 0);
    merged.set(recB, halfLen);
    const s1 = pixelShuffle2x(merged, 32, 32, 16);
    reconstructedU8 = pixelShuffle2x(s1, 64, 64, 4);
    decodeMs = performance.now() - t1;
  } else {
    const t0 = performance.now();
    const qNorm = Math.max(0.1, Math.min(0.95, jpegQuality / 100));
    const dataUrl = canvas.toDataURL('image/jpeg', qNorm);
    const b64 = dataUrl.split(',')[1] ?? '';
    compressedPayload = base64ToUint8(b64);
    encodeMs = performance.now() - t0;

    const t1 = performance.now();
    const jImg = await loadImage(dataUrl);
    const jCanvas = document.createElement('canvas');
    jCanvas.width = size;
    jCanvas.height = size;
    const jCtx = jCanvas.getContext('2d', { willReadFrequently: true });
    if (!jCtx) throw new Error('Contexte JPEG indisponible.');
    jCtx.drawImage(jImg, 0, 0, size, size);
    const jRgba = jCtx.getImageData(0, 0, size, size).data;
    reconstructedU8 = new Uint8Array(size * size);
    for (let i = 0; i < size * size; i++) {
      reconstructedU8[i] = Math.round(
        0.299 * jRgba[i * 4] + 0.587 * jRgba[i * 4 + 1] + 0.114 * jRgba[i * 4 + 2]
      );
    }
    decodeMs = performance.now() - t1;
  }

  const reconstructedNorm = new Float32Array(size * size);
  let maxDiff = 0;
  let sumDiff = 0;
  for (let i = 0; i < originalU8.length; i++) {
    reconstructedNorm[i] = reconstructedU8[i] / 255;
    const d = Math.abs(originalU8[i] - reconstructedU8[i]);
    if (d > maxDiff) maxDiff = d;
    sumDiff += d;
  }

  const rawBytes = originalU8.length;
  const compressedBytes = compressedPayload.byteLength;
  const reductionPct = ((rawBytes - compressedBytes) / rawBytes) * 100;
  const ratio = compressedBytes > 0 ? rawBytes / compressedBytes : 1;

  return {
    codec,
    size,
    originalU8,
    originalNorm,
    reconstructedU8,
    reconstructedNorm,
    brainMask,
    brainThreshold,
    rawBytes,
    compressedBytes,
    compressedPayload,
    reductionPct,
    ratio,
    maxDiff,
    meanDiff: sumDiff / originalU8.length,
    isLossless: maxDiff === 0,
    psnrFull: computePsnr(originalNorm, reconstructedNorm),
    psnrBrain: computePsnr(originalNorm, reconstructedNorm, brainMask),
    ssimFull: computeSsim(originalNorm, reconstructedNorm, size),
    ssimBrain: computeSsim(originalNorm, reconstructedNorm, size, brainMask),
    brainPixelRatio: brainCount / (size * size),
    zeroRatioB: zerosB / halfLen,
    encodeMs,
    decodeMs,
    encodedPreviewHex: bytesToHexPreview(compressedPayload, 14),
    histogram: buildHistogram(originalU8, 32),
  };
}

interface RemoteCompressResponse {
  size: number;
  originalU8: number[];
  reconstructedU8: number[];
  compressedPayloadB64: string;
  rawBytes: number;
  compressedBytes: number;
  maxDiff: number;
  meanDiff: number;
  diffBits?: number;
  exactBitwise?: boolean;
  psnrFull: number | null;
  psnrBrain: number | null;
  ssimFull: number;
  ssimBrain: number;
  brainPixelRatio: number;
  encodeMs: number;
  decodeMs: number;
  jp2?: {
    compressedBytes: number;
    maxDiff: number;
    psnrFull: number | null;
    psnrBrain: number | null;
    ssimFull: number;
    ssimBrain: number;
  } | null;
  zipFair?: { compressedBytes: number; rawBytes: number } | null;
  zeroMask?: {
    checkpoint: string | null;
    rawBytes: number;
    compressedBytes: number;
    maxDiff: number;
    exactBitwise: boolean;
    psnrFull: number | null;
    psnrBrain: number | null;
    ssimFull: number;
    ssimBrain: number;
  } | null;
}

export async function runRemoteApiCompression(
  file: File,
  apiUrl: string,
  brainThreshold = 0.05
): Promise<CompressionRunResult> {
  const endpoint = `${apiUrl.replace(/\/+$/, '')}/compress`;
  const form = new FormData();
  form.append('file', file);

  const response = await fetch(endpoint, { method: 'POST', body: form });
  if (!response.ok) {
    let detail = `Erreur API (${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // ignore parse errors
    }
    throw new Error(detail);
  }

  if (!(response.headers.get('content-type') || '').includes('application/json')) { throw new Error('JSON invalide'); }
  const data = (await response.json()) as RemoteCompressResponse;
  const originalU8 = new Uint8Array(data.originalU8);
  const reconstructedU8 = new Uint8Array(data.reconstructedU8);
  const originalNorm = new Float32Array(originalU8.length);
  const reconstructedNorm = new Float32Array(reconstructedU8.length);
  const brainMask = new Uint8Array(originalU8.length);

  for (let i = 0; i < originalU8.length; i++) {
    originalNorm[i] = originalU8[i] / 255;
    reconstructedNorm[i] = reconstructedU8[i] / 255;
    if (originalNorm[i] > brainThreshold) brainMask[i] = 1;
  }

  const compressedPayload = base64ToUint8(data.compressedPayloadB64);
  const rawBytes = data.rawBytes || originalU8.length;
  const compressedBytes = data.compressedBytes || compressedPayload.byteLength;
  const reductionPct = rawBytes > 0 ? ((rawBytes - compressedBytes) / rawBytes) * 100 : 0;
  const ratio = compressedBytes > 0 ? rawBytes / compressedBytes : 1;

  return {
    codec: 'inn-xor',
    size: data.size,
    originalU8,
    originalNorm,
    reconstructedU8,
    reconstructedNorm,
    brainMask,
    brainThreshold,
    rawBytes,
    compressedBytes,
    compressedPayload,
    reductionPct,
    ratio,
    maxDiff: data.maxDiff,
    meanDiff: data.meanDiff,
    diffBits: data.diffBits,
    exactBitwise: data.exactBitwise,
    isLossless: data.exactBitwise ?? data.maxDiff === 0,
    psnrFull: data.psnrFull === null ? Infinity : data.psnrFull,
    psnrBrain: data.psnrBrain === null ? Infinity : data.psnrBrain,
    ssimFull: data.ssimFull,
    ssimBrain: data.ssimBrain,
    brainPixelRatio: data.brainPixelRatio,
    zeroRatioB: 0,
    encodeMs: data.encodeMs,
    decodeMs: data.decodeMs,
    encodedPreviewHex: bytesToHexPreview(compressedPayload, 14),
    histogram: buildHistogram(originalU8, 32),
    jp2Benchmark: data.jp2
      ? {
          compressedBytes: data.jp2.compressedBytes,
          maxDiff: data.jp2.maxDiff,
          psnrFull: data.jp2.psnrFull === null ? Infinity : data.jp2.psnrFull,
          psnrBrain: data.jp2.psnrBrain === null ? Infinity : data.jp2.psnrBrain,
          ssimFull: data.jp2.ssimFull,
          ssimBrain: data.jp2.ssimBrain,
        }
      : null,
    zeroMaskBenchmark: data.zeroMask
      ? {
          checkpoint: data.zeroMask.checkpoint,
          rawBytes: data.zeroMask.rawBytes,
          compressedBytes: data.zeroMask.compressedBytes,
          maxDiff: data.zeroMask.maxDiff,
          exactBitwise: data.zeroMask.exactBitwise,
          psnrFull: data.zeroMask.psnrFull === null ? Infinity : data.zeroMask.psnrFull,
          psnrBrain: data.zeroMask.psnrBrain === null ? Infinity : data.zeroMask.psnrBrain,
          ssimFull: data.zeroMask.ssimFull,
          ssimBrain: data.zeroMask.ssimBrain,
        }
      : null,
    zipFairBenchmark: data.zipFair ?? null,
  };
}

export function renderArrayToCanvas(
  canvas: HTMLCanvasElement,
  data: Float32Array | Uint8Array,
  size: number,
  options: {
    transpose?: boolean;
    originLower?: boolean;
    brainMask?: Uint8Array;
    showMaskOutline?: boolean;
  } = {}
) {
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const imgData = ctx.createImageData(size, size);
  const { transpose = false, originLower = false, brainMask, showMaskOutline = false } = options;

  const getIndex = (x: number, y: number): number => {
    const sy = originLower ? size - 1 - y : y;
    return transpose ? x * size + sy : sy * size + x;
  };

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const srcIdx = getIndex(x, y);
      const rawVal = data instanceof Uint8Array ? data[srcIdx] : Math.round(data[srcIdx] * 255);
      const v = Math.max(0, Math.min(255, rawVal));
      const dst = (y * size + x) * 4;

      let r = v;
      let g = v;
      let b = v;

      if (showMaskOutline && brainMask && brainMask[srcIdx]) {
        const isEdge =
          (x > 0 && !brainMask[getIndex(x - 1, y)]) ||
          (x < size - 1 && !brainMask[getIndex(x + 1, y)]) ||
          (y > 0 && !brainMask[getIndex(x, y - 1)]) ||
          (y < size - 1 && !brainMask[getIndex(x, y + 1)]);
        if (isEdge) {
          r = 56;
          g = 189;
          b = 248;
        }
      }

      imgData.data[dst] = r;
      imgData.data[dst + 1] = g;
      imgData.data[dst + 2] = b;
      imgData.data[dst + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

export function renderDiffHeatmapToCanvas(
  canvas: HTMLCanvasElement,
  a: Float32Array,
  b: Float32Array | Uint8Array,
  size: number,
  options: {
    gain?: number;
    transpose?: boolean;
    originLower?: boolean;
    brainMask?: Uint8Array;
    maskOnly?: boolean;
  } = {}
) {
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const { gain = 12, transpose = false, originLower = false, brainMask, maskOnly = false } = options;
  const imgData = ctx.createImageData(size, size);

  const getIndex = (x: number, y: number): number => {
    const sy = originLower ? size - 1 - y : y;
    return transpose ? x * size + sy : sy * size + x;
  };

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const srcIdx = getIndex(x, y);
      const bNorm = b instanceof Uint8Array ? b[srcIdx] / 255 : b[srcIdx];
      const diff = maskOnly && brainMask && !brainMask[srcIdx] ? 0 : Math.abs(a[srcIdx] - bNorm);
      const t = Math.max(0, Math.min(1, diff * gain));

      let r = 0;
      let g = 0;
      let bl = 0;
      if (t < 0.35) {
        const k = t / 0.35;
        r = Math.round(7 + k * 25);
        g = Math.round(12 + k * 145);
        bl = Math.round(24 + k * 195);
      } else if (t < 0.72) {
        const k = (t - 0.35) / 0.37;
        r = Math.round(32 + k * 212);
        g = Math.round(157 + k * 18);
        bl = Math.round(219 - k * 190);
      } else {
        const k = (t - 0.72) / 0.28;
        r = Math.round(244 + k * 11);
        g = Math.round(175 + k * 75);
        bl = Math.round(29 + k * 215);
      }

      const dst = (y * size + x) * 4;
      imgData.data[dst] = r;
      imgData.data[dst + 1] = g;
      imgData.data[dst + 2] = bl;
      imgData.data[dst + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

export function downloadReconstructedPng(
  data: Uint8Array,
  size: number,
  filename: string
) {
  const canvas = document.createElement('canvas');
  renderArrayToCanvas(canvas, data, size);
  const url = canvas.toDataURL('image/png');
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

export function downloadBinaryPayload(bytes: Uint8Array, filename: string) {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const blob = new Blob([copy], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

export interface SessionHistoryItem {
  id: string;
  fileName: string;
  rawBytes: number;
  compressedBytes: number;
  savedBytes: number;
  reductionPct: number;
  ratio: number;
  bpp: number;
  mse: number;
  maxDiff: number;
  psnrBrain: number;
  ssimBrain: number;
  totalMs: number;
  timestamp: string;
}

export function computeMse(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return a.length > 0 ? sum / a.length : 0;
}

export interface LiveBenchmarkRow {
  id: 'inn-eval' | 'zeromask-eval' | 'uint32-eval' | 'zip-eval' | 'jpeg-eval' | 'jp2-eval';
  compressedBytes: number;
  rawBytes: number;
  reductionPct: number;
  ratio: number;
  psnrFull: number;
  psnrBrain: number;
  ssimFull: number;
  ssimBrain: number;
  maxDiff: number;
  diffBits?: number;
  exactBitwise?: boolean;
  sourceLabel?: string;
}

function byteShuffle32(bytes: Uint8Array): Uint8Array {
  const n = bytes.length >> 2;
  const out = new Uint8Array(bytes.length);
  for (let i = 0; i < n; i++) {
    out[i] = bytes[i * 4];
    out[n + i] = bytes[i * 4 + 1];
    out[2 * n + i] = bytes[i * 4 + 2];
    out[3 * n + i] = bytes[i * 4 + 3];
  }
  return out;
}

function haarIntLift2D(u8: Uint8Array, size: number): Int16Array {
  const tmp = new Int16Array(size * size);
  const half = size >> 1;
  // Horizontal integer lifting (reversible)
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < half; x++) {
      const a = u8[y * size + 2 * x];
      const b = u8[y * size + 2 * x + 1];
      const d = b - a;
      const s = a + (d >> 1);
      tmp[y * size + x] = s;
      tmp[y * size + half + x] = d;
    }
  }
  // Vertical integer lifting (reversible)
  const out = new Int16Array(size * size);
  for (let x = 0; x < size; x++) {
    for (let y = 0; y < half; y++) {
      const a = tmp[2 * y * size + x];
      const b = tmp[(2 * y + 1) * size + x];
      const d = b - a;
      const s = a + (d >> 1);
      out[y * size + x] = s;
      out[(half + y) * size + x] = d;
    }
  }
  return out;
}

export async function runFairImageBenchmarks(
  innResult: CompressionRunResult
): Promise<Record<LiveBenchmarkRow['id'], LiveBenchmarkRow>> {
  const { size, originalU8, originalNorm, brainMask } = innResult;
  const rawFloatBytes = size * size * 4;
  const rawFloatView = new Uint8Array(
    originalNorm.buffer,
    originalNorm.byteOffset,
    originalNorm.byteLength
  );

  const zipBytes = innResult.zipFairBenchmark
    ? innResult.zipFairBenchmark.compressedBytes
    : (await deflateBytes(rawFloatView)).byteLength;

  // 2. Real lossless ZeroMask (1-bit mask + non-zero float32 values) + deflate
  const maskByteLen = Math.ceil(originalNorm.length / 8);
  const zeroMaskBits = new Uint8Array(maskByteLen);
  const nonZeroIndices: number[] = [];
  for (let i = 0; i < originalNorm.length; i++) {
    if (originalNorm[i] !== 0) {
      zeroMaskBits[i >> 3] |= 1 << (i & 7);
      nonZeroIndices.push(i);
    }
  }
  const sparseFloat = new Float32Array(nonZeroIndices.length);
  for (let k = 0; k < nonZeroIndices.length; k++) {
    sparseFloat[k] = originalNorm[nonZeroIndices[k]];
  }
  const sparseBytes = new Uint8Array(
    sparseFloat.buffer,
    sparseFloat.byteOffset,
    sparseFloat.byteLength
  );
  const zmPayload = new Uint8Array(maskByteLen + sparseBytes.byteLength);
  zmPayload.set(zeroMaskBits, 0);
  zmPayload.set(sparseBytes, maskByteLen);
  const zmCompressed = await deflateBytes(zmPayload);
  const zmBytes = zmCompressed.byteLength;

  // 3. Real lossless UINT32 global (IEEE-754 32-bit byte-plane shuffled + deflate)
  const shuffled32 = byteShuffle32(rawFloatView);
  const uint32Compressed = await deflateBytes(shuffled32);
  const uint32Bytes = uint32Compressed.byteLength;

  // 4. Real JPEG (quality 85) via browser canvas
  const canvas = document.createElement('canvas');
  renderArrayToCanvas(canvas, originalU8, size);
  const jpegUrl = canvas.toDataURL('image/jpeg', 0.85);
  const jpegB64 = jpegUrl.split(',')[1] ?? '';
  const jpegPayload = base64ToUint8(jpegB64);
  const jpegBytes = jpegPayload.byteLength;

  const jImg = await loadImage(jpegUrl);
  const jCanvas = document.createElement('canvas');
  jCanvas.width = size;
  jCanvas.height = size;
  const jCtx = jCanvas.getContext('2d', { willReadFrequently: true });
  const jpegNorm = new Float32Array(originalNorm.length);
  let jpegMaxDiff = 0;
  if (jCtx) {
    jCtx.drawImage(jImg, 0, 0, size, size);
    const jRgba = jCtx.getImageData(0, 0, size, size).data;
    for (let i = 0; i < originalU8.length; i++) {
      const g = Math.round(
        0.299 * jRgba[i * 4] + 0.587 * jRgba[i * 4 + 1] + 0.114 * jRgba[i * 4 + 2]
      );
      jpegNorm[i] = g / 255;
      const d = Math.abs(originalU8[i] - g);
      if (d > jpegMaxDiff) jpegMaxDiff = d;
    }
  }

  // 5. Real JPEG2000 (Pillow OpenJPEG lossless from API when available, else lossless 2D Haar wavelet + deflate)
  let jp2Row: LiveBenchmarkRow;
  const makeRow = (
    id: LiveBenchmarkRow['id'],
    compressedBytes: number,
    rawBytes: number,
    psnrFull: number,
    psnrBrain: number,
    ssimFull: number,
    ssimBrain: number,
    maxDiff: number,
    sourceLabel?: string
  ): LiveBenchmarkRow => ({
    id,
    compressedBytes,
    rawBytes,
    reductionPct: rawBytes > 0 ? ((rawBytes - compressedBytes) / rawBytes) * 100 : 0,
    ratio: compressedBytes > 0 ? rawBytes / compressedBytes : 1,
    psnrFull,
    psnrBrain,
    ssimFull,
    ssimBrain,
    maxDiff,
    sourceLabel,
  });

  if (innResult.jp2Benchmark) {
    const j2 = innResult.jp2Benchmark;
    jp2Row = makeRow(
      'jp2-eval',
      j2.compressedBytes,
      rawFloatBytes,
      j2.psnrFull,
      j2.psnrBrain,
      j2.ssimFull,
      j2.ssimBrain,
      j2.maxDiff,
      'OpenJPEG'
    );
  } else {
    const haar = haarIntLift2D(originalU8, size);
    const haarBytes = new Uint8Array(haar.buffer, haar.byteOffset, haar.byteLength);
    const haarComp = await deflateBytes(haarBytes);
    jp2Row = makeRow(
      'jp2-eval',
      haarComp.byteLength,
      rawFloatBytes,
      Infinity,
      Infinity,
      1,
      1,
      0,
      'Wavelet'
    );
  }

  const zmRow: LiveBenchmarkRow = innResult.zeroMaskBenchmark
    ? {
        ...makeRow(
          'zeromask-eval',
          innResult.zeroMaskBenchmark.compressedBytes,
          innResult.zeroMaskBenchmark.rawBytes,
          innResult.zeroMaskBenchmark.psnrFull,
          innResult.zeroMaskBenchmark.psnrBrain,
          innResult.zeroMaskBenchmark.ssimFull,
          innResult.zeroMaskBenchmark.ssimBrain,
          innResult.zeroMaskBenchmark.maxDiff,
          innResult.zeroMaskBenchmark.checkpoint || 'ZeroMaskCNN'
        ),
        exactBitwise: innResult.zeroMaskBenchmark.exactBitwise,
      }
    : { ...makeRow('zeromask-eval', zmBytes, rawFloatBytes, Infinity, Infinity, 1, 1, 0, 'Mask'), exactBitwise: true };

  return {
    'inn-eval': {
      ...makeRow(
        'inn-eval',
        innResult.compressedBytes,
        innResult.rawBytes,
        innResult.psnrFull,
        innResult.psnrBrain,
        innResult.ssimFull,
        innResult.ssimBrain,
        innResult.maxDiff
      ),
      diffBits: innResult.diffBits,
      exactBitwise: innResult.exactBitwise ?? innResult.maxDiff === 0,
    },
    'zeromask-eval': zmRow,
    'uint32-eval': makeRow(
      'uint32-eval',
      uint32Bytes,
      rawFloatBytes,
      Infinity,
      Infinity,
      1,
      1,
      0
    ),
    'zip-eval': makeRow('zip-eval', zipBytes, rawFloatBytes, Infinity, Infinity, 1, 1, 0),
    'jpeg-eval': makeRow(
      'jpeg-eval',
      jpegBytes,
      rawFloatBytes,
      computePsnr(originalNorm, jpegNorm),
      computePsnr(originalNorm, jpegNorm, brainMask),
      computeSsim(originalNorm, jpegNorm, size),
      computeSsim(originalNorm, jpegNorm, size, brainMask),
      jpegMaxDiff
    ),
    'jp2-eval': jp2Row,
  };
}

