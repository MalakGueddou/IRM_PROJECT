import { ChangeEvent, DragEvent, useEffect, useRef, useState } from 'react';
import {
  Check,
  Clock,
  CloudUpload,
  Copy,
  Database,
  Download,
  Gauge,
  HardDrive,
  Minimize2,
  RotateCcw,
  ShieldCheck,
  Trash2,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BRAIN_ASSETS, INN_TEST_LOSS, INN_TEST_SUMMARY } from '../data/projectData';
import { ChartTooltip } from './ChartTooltip';
import { runRealInnOnnxCompression } from '../utils/innOnnxPipeline';
import {
  CompressionRunResult,
  computeMse,
  downloadBinaryPayload,
  downloadReconstructedPng,
  renderArrayToCanvas,
  renderDiffHeatmapToCanvas,
  runRemoteApiCompression,
  SessionHistoryItem,
} from '../utils/mriProcessing';

interface StudioSectionProps {
  isDark: boolean;
  history: SessionHistoryItem[];
  onHistoryChange: (items: SessionHistoryItem[]) => void;
  onResultComputed: (result: CompressionRunResult, fileName: string) => void;
  externalFile?: { id: number; file: File } | null;
  onOpenDrive?: () => void;
}

const CONFIGURED_API_URL = (import.meta.env.VITE_API_URL as string | undefined)?.trim() || '';

export function StudioSection({
  isDark,
  history,
  onHistoryChange,
  onResultComputed,
  externalFile,
  onOpenDrive,
}: StudioSectionProps) {
  const [uploadedUrl, setUploadedUrl] = useState<string | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [uploadedName, setUploadedName] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [result, setResult] = useState<CompressionRunResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [noticeMsg, setNoticeMsg] = useState<string | null>(null);
  const [showBrainContour, setShowBrainContour] = useState<boolean>(false);
  const [showModelInput128, setShowModelInput128] = useState<boolean>(false);
  const [copiedHex, setCopiedHex] = useState<boolean>(false);

  const origCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const reconCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const diffCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const historyRef = useRef<SessionHistoryItem[]>(history);
  historyRef.current = history;
  const onHistoryChangeRef = useRef(onHistoryChange);
  onHistoryChangeRef.current = onHistoryChange;
  const onResultComputedRef = useRef(onResultComputed);
  onResultComputedRef.current = onResultComputed;

  useEffect(() => {
    if (!uploadedUrl || !uploadedFile) {
      setResult(null);
      return;
    }
    let active = true;
    setIsRunning(true);
    setErrorMsg(null);
    setNoticeMsg(null);

    const runRealModel = async (): Promise<CompressionRunResult> => {
      const previewSrc = uploadedUrl === 'npy-remote' ? null : uploadedUrl;

      let targetApiUrl = CONFIGURED_API_URL;
      if (
        !targetApiUrl &&
        typeof window !== 'undefined' &&
        (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')
      ) {
        try {
          const ctrl = new AbortController();
          const tid = setTimeout(() => ctrl.abort(), 500);
          const healthRes = await fetch('http://127.0.0.1:8000/health', { signal: ctrl.signal });
          clearTimeout(tid);
          if (healthRes.ok) {
            const hJson = (await healthRes.json()) as { ok?: boolean };
            if (hJson.ok) targetApiUrl = 'http://127.0.0.1:8000';
          }
        } catch {
          // Pas de serveur FastAPI local démarré sur :8000 -> exécution ONNX navigateur
        }
      }

      if (!targetApiUrl) {
        return runRealInnOnnxCompression(uploadedFile, previewSrc, 0.05);
      }

      try {
        return await runRemoteApiCompression(uploadedFile, targetApiUrl, 0.05);
      } catch (err) {
        const msg = err instanceof Error ? err.message : '';
        const isNetworkErr =
          err instanceof TypeError || /failed to fetch|networkerror|load failed|abort/i.test(msg);
        if (isNetworkErr) {
          if (active && CONFIGURED_API_URL) {
            setNoticeMsg(
              'Le backend PyTorch distant ne répond pas — exécution locale via votre modèle exporté ONNX (poids exacts .pth) + LZMA.'
            );
          }
          return runRealInnOnnxCompression(uploadedFile, previewSrc, 0.05);
        }
        throw err;
      }
    };

    runRealModel()
      .then((res) => {
        if (!active) return;
        const resolvedName = uploadedName || 'image_irm.png';
        setResult(res);
        setShowBrainContour(false);
        onResultComputedRef.current(res, resolvedName);
        const mse = res.mseFull ?? computeMse(res.originalNorm, res.reconstructedNorm);
        const now = new Date();
        const timeStr = now.toLocaleTimeString('fr-FR', {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        });
        const nextItem: SessionHistoryItem = {
          id: `${now.getTime()}-${Math.random().toString(36).slice(2, 6)}`,
          fileName: resolvedName,
          rawBytes: res.rawBytes,
          compressedBytes: res.compressedBytes,
          savedBytes: res.rawBytes - res.compressedBytes,
          reductionPct: res.reductionPct,
          ratio: res.ratio,
          bpp: (res.compressedBytes * 8) / (res.size * res.size),
          mse,
          maxDiff: res.maxDiff,
          psnrBrain: res.psnrBrain,
          ssimBrain: res.ssimBrain,
          totalMs: res.encodeMs + res.decodeMs,
          timestamp: timeStr,
        };
        onHistoryChangeRef.current([nextItem, ...historyRef.current.slice(0, 7)]);
      })
      .catch((err) => {
        if (active) {
          setErrorMsg(err instanceof Error ? err.message : 'Erreur lors du traitement.');
        }
      })
      .finally(() => {
        if (active) setIsRunning(false);
      });

    return () => {
      active = false;
    };
  }, [uploadedUrl, uploadedFile, uploadedName]);

  useEffect(() => {
    if (!result || !uploadedUrl) return;
    const timer = setTimeout(() => {
      if (origCanvasRef.current) {
        renderArrayToCanvas(origCanvasRef.current, result.originalNorm, result.size);
      }
      if (reconCanvasRef.current) {
        renderArrayToCanvas(reconCanvasRef.current, result.reconstructedU8, result.size, {
          brainMask: result.brainMask,
          showMaskOutline: showBrainContour,
        });
      }
      if (diffCanvasRef.current) {
        renderDiffHeatmapToCanvas(
          diffCanvasRef.current,
          result.originalNorm,
          result.reconstructedU8,
          result.size,
          { gain: 16 }
        );
      }
    }, 16);
    return () => clearTimeout(timer);
  }, [result, uploadedUrl, showBrainContour, showModelInput128]);

  const acceptFile = (file: File) => {
    const isNpy = file.name.toLowerCase().endsWith('.npy');
    const isImage = file.type.startsWith('image/') || /\.(png|jpe?g|webp|bmp|tif?f)$/i.test(file.name);
    if (!isNpy && !isImage) {
      setErrorMsg('Veuillez importer une image PNG, JPG, WebP ou une matrice NumPy (.npy).');
      return;
    }
    const url = isNpy ? 'npy-remote' : URL.createObjectURL(file);
    setUploadedUrl((prev) => {
      if (prev && prev !== 'npy-remote') URL.revokeObjectURL(prev);
      return url;
    });
    setUploadedFile(file);
    setUploadedName(file.name);
  };

  useEffect(() => {
    if (!externalFile) return;
    acceptFile(externalFile.file);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [externalFile?.id]);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) acceptFile(file);
    e.target.value = '';
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) acceptFile(file);
  };

  const clearImage = () => {
    setUploadedUrl((prev) => {
      if (prev && prev !== 'npy-remote') URL.revokeObjectURL(prev);
      return null;
    });
    setUploadedFile(null);
    setUploadedName(null);
    setResult(null);
    setErrorMsg(null);
    setNoticeMsg(null);
    setShowBrainContour(false);
    setShowModelInput128(true);
  };

  const copyHexPreview = async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.encodedPreviewHex);
      setCopiedHex(true);
      setTimeout(() => setCopiedHex(false), 1800);
    } catch {
      // ignore
    }
  };

  const formatPsnr = (val: number) =>
    !Number.isFinite(val) ? '∞ (Exact)' : `${val.toFixed(2).replace('.', ',')} dB`;

  const gridColor = isDark ? 'rgba(196,181,253,0.12)' : '#E2E8F0';
  const axisColor = isDark ? '#A5B4FC' : '#475569';

  const sizeChartData = result
    ? [
        {
          name: 'Originale',
          octets: result.rawBytes,
          barColor: isDark ? '#64748B' : '#94A3B8',
          textColor: isDark ? '#CBD5E1' : '#475569',
        },
        {
          name: 'Compressée',
          octets: result.compressedBytes,
          barColor: isDark ? '#8B5CF6' : '#6D28D9',
          textColor: isDark ? '#C4B5FD' : '#6D28D9',
        },
        {
          name: 'Économisés',
          octets: Math.max(0, result.rawBytes - result.compressedBytes),
          barColor: isDark ? '#2DD4BF' : '#0D9488',
          textColor: isDark ? '#2DD4BF' : '#0D9488',
        },
      ]
    : [];

  const histogramChartData = result
    ? result.histogram.map((entry) => ({
        ...entry,
        barColor:
          entry.rangeStart >= 16
            ? isDark
              ? '#2DD4BF'
              : '#0D9488'
            : isDark
              ? '#334155'
              : '#94A3B8',
        textColor:
          entry.rangeStart >= 16
            ? isDark
              ? '#2DD4BF'
              : '#0D9488'
            : isDark
              ? '#CBD5E1'
              : '#475569',
      }))
    : [];

  const mse = result ? (result.mseFull ?? computeMse(result.originalNorm, result.reconstructedNorm)) : null;
  const bpp = result ? (result.compressedBytes * 8) / (result.size * result.size) : null;
  const savedBytes = result ? result.rawBytes - result.compressedBytes : null;

  return (
    <div className="space-y-7 animate-stage-settle">
      {/* Open Hero Section directly on the atmospheric 3D background (no boxed header!) */}
      <section className="grid grid-cols-1 md:grid-cols-12 items-center gap-6 py-2">
        <div className="md:col-span-7 space-y-3.5">
          <div className="text-[11px] font-mono tracking-wider uppercase text-teal-600 dark:text-teal-300/90">
            Auto-encodeur INN sans perte · Plans d’octets + 30 bits + LZMA · 128 × 128
          </div>
          <h1 className="font-display text-3xl sm:text-[42px] font-medium tracking-tight text-slate-900 dark:text-white leading-[1.1] [text-wrap:balance]">
            Studio de compression IRM
          </h1>
          <p className="text-sm sm:text-[15px] text-slate-600 dark:text-slate-300 max-w-xl leading-relaxed">
            Importez une coupe IRM pour mesurer immédiatement le taux de compression, la
            reconstruction bit-à-bit, la perte MSE et la différence exacte avec l’image originale.
          </p>
          <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
            Référence test ({INN_TEST_SUMMARY.imagesTested} coupes) :{' '}
            <span className="text-teal-600 dark:text-teal-300 font-semibold">
              {INN_TEST_SUMMARY.lzmaReduction} (LZMA)
            </span>{' '}
            · Test Loss MSE :{' '}
            <span className="text-violet-600 dark:text-violet-300 font-semibold">
              {INN_TEST_LOSS}
            </span>{' '}
            · 0 bit perdu
          </div>
        </div>

        <div className="md:col-span-5 relative flex items-center justify-center">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-8 rounded-full bg-gradient-to-tr from-teal-400/20 via-violet-500/15 to-transparent blur-3xl opacity-0 dark:opacity-100"
          />
          <img
            src={BRAIN_ASSETS.banner3d}
            alt="Cerveau 3D en verre translucide turquoise et violet"
            referrerPolicy="no-referrer"
            className="relative w-full max-w-[330px] h-auto object-contain select-none drop-shadow-[0_18px_36px_rgba(45,212,191,0.18)]"
          />
        </div>
      </section>

      {/* Dark Glass KPI Row */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glass-panel rounded-xl p-5 space-y-2">
          <div className="flex items-center justify-between gap-2 text-slate-500 dark:text-slate-400">
            <span className="text-xs font-medium">Taille originale</span>
            <Database className="w-4 h-4 stroke-[1.5] text-slate-400 dark:text-slate-500 shrink-0" />
          </div>
          <div className="text-xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white truncate">
            {result ? `${result.rawBytes.toLocaleString('fr-FR')} o` : '—'}
          </div>
        </div>

        <div className="glass-panel rounded-xl p-5 space-y-2">
          <div className="flex items-center justify-between gap-2 text-slate-500 dark:text-slate-400">
            <span className="text-xs font-medium">Taille compressée</span>
            <Minimize2 className="w-4 h-4 stroke-[1.5] text-violet-600 dark:text-violet-300 shrink-0" />
          </div>
          <div className="text-xl font-mono font-semibold tabular-nums text-violet-700 dark:text-violet-300 truncate">
            {result ? `${result.compressedBytes.toLocaleString('fr-FR')} o` : '—'}
          </div>
        </div>

        <div className="glass-panel rounded-xl p-5 space-y-2">
          <div className="flex items-center justify-between gap-2 text-slate-500 dark:text-slate-400">
            <span className="text-xs font-medium">Taux de compression</span>
            <Gauge className="w-4 h-4 stroke-[1.5] text-slate-400 dark:text-slate-500 shrink-0" />
          </div>
          <div className="text-xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white truncate">
            {result ? `${result.reductionPct.toFixed(1).replace('.', ',')} %` : '—'}
          </div>
        </div>

        <div className="glass-panel rounded-xl p-5 space-y-2">
          <div className="flex items-center justify-between gap-2 text-slate-500 dark:text-slate-400">
            <span className="text-xs font-medium">Perte de reconstruction</span>
            <ShieldCheck className="w-4 h-4 stroke-[1.5] text-teal-600 dark:text-teal-300 shrink-0" />
          </div>
          <div className="text-xl font-mono font-semibold tabular-nums text-teal-700 dark:text-teal-300 truncate">
            {mse !== null ? (mse === 0 ? '0,0000' : mse.toFixed(5)) : '—'}
          </div>
        </div>
      </section>

      {errorMsg && (
        <div className="p-4 rounded-xl border border-rose-400/50 bg-rose-50 dark:bg-rose-950/40 text-sm text-rose-800 dark:text-rose-200">
          {errorMsg}
        </div>
      )}

      {noticeMsg && !errorMsg && (
        <div className="p-3.5 rounded-xl border border-amber-400/45 bg-amber-50/90 dark:bg-amber-950/35 text-xs text-amber-900 dark:text-amber-200">
          {noticeMsg}
        </div>
      )}

      {/* Visual Comparison: 2 cards before upload, 3 cards (Original / Reconstruite / Différence) after upload */}
      <section
        className={`grid grid-cols-1 gap-6 ${
          result ? 'md:grid-cols-3' : 'md:grid-cols-2'
        }`}
      >
        {/* Image originale card */}
        <div className="glass-panel rounded-2xl p-6 space-y-5 flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                  Image originale
                </h2>
                {uploadedName && (
                  <p className="text-[11px] font-mono text-slate-500 dark:text-slate-400 truncate max-w-[180px]">
                    {uploadedName}
                  </p>
                )}
              </div>
              {uploadedUrl ? (
                <div className="flex items-center gap-2 shrink-0">
                  {result && uploadedUrl !== 'npy-remote' && (
                    <button
                      type="button"
                      onClick={() => setShowModelInput128((v) => !v)}
                      className={`text-[11px] font-medium px-2 py-1 rounded-md border transition-colors cursor-pointer whitespace-nowrap ${
                        showModelInput128
                          ? 'border-violet-500/60 bg-violet-500/15 text-violet-700 dark:text-violet-300'
                          : 'border-slate-300 dark:border-white/15 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                      }`}
                    >
                      {showModelInput128 ? '128×128' : 'HD'}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={clearImage}
                    aria-label="Retirer la photo"
                    className="inline-flex items-center gap-1.5 text-xs text-slate-500 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white cursor-pointer shrink-0"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Effacer
                  </button>
                </div>
              ) : (
                <span className="text-xs font-mono text-slate-500 dark:text-slate-400">128×128</span>
              )}
            </div>

            {!uploadedUrl ? (
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                className={`group aspect-square max-w-[290px] mx-auto rounded-xl border border-dashed flex flex-col items-center justify-center gap-4 p-6 text-center cursor-pointer transition-colors ${
                  isDragging
                    ? 'border-violet-400 bg-violet-500/15'
                    : 'border-slate-300 dark:border-white/20 bg-slate-50/70 dark:bg-[#060712]/55 hover:border-violet-500 dark:hover:border-violet-400/60'
                }`}
              >
                <CloudUpload className="w-11 h-11 stroke-[1.35] text-slate-400 dark:text-slate-400 transition-colors group-hover:text-violet-600 dark:group-hover:text-violet-300" />
                <div className="space-y-1.5">
                  <div className="text-sm font-semibold text-slate-900 dark:text-white">
                    Importer une photo
                  </div>
                  <div className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
                    Glissez-déposez une coupe ici<br />
                    ou cliquez pour parcourir
                  </div>
                  <div className="text-[11px] font-mono text-slate-400 dark:text-slate-500 pt-1">
                    PNG · JPG · WebP · NPY
                  </div>
                </div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp,.npy"
                  onChange={handleFileChange}
                  className="sr-only"
                />
              </div>
            ) : (
              <div className="aspect-square max-w-[256px] mx-auto rounded-xl bg-black overflow-hidden border border-slate-200 dark:border-white/15 flex items-center justify-center relative">
                {uploadedUrl && uploadedUrl !== 'npy-remote' && !showModelInput128 ? (
                  <img
                    src={uploadedUrl}
                    alt={uploadedName || 'Aperçu image IRM'}
                    className="w-full h-full object-contain"
                  />
                ) : result ? (
                  <canvas
                    ref={origCanvasRef}
                    className="w-full h-full object-contain [image-rendering:pixelated]"
                  />
                ) : (
                  <span className="text-xs font-mono text-slate-400 px-4 text-center">
                    {uploadedUrl === 'npy-remote'
                      ? (isRunning ? 'Chargement matrice .npy…' : 'Matrice .npy prête')
                      : (isRunning ? 'Traitement de l’image…' : 'Aperçu indisponible')}
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="flex justify-center min-h-[34px] items-center">
            {result ? (
              <button
                type="button"
                onClick={() => downloadBinaryPayload(result.compressedPayload, 'irm_compressee.bin')}
                className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-white/20 text-slate-800 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.08] transition-colors cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                Flux compressé (.bin)
              </button>
            ) : !uploadedUrl && onOpenDrive ? (
              <button
                type="button"
                onClick={onOpenDrive}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-300 dark:border-white/15 bg-white/70 dark:bg-white/[0.04] text-slate-700 dark:text-slate-200 hover:border-violet-400/60 hover:bg-violet-500/10 transition-colors cursor-pointer whitespace-nowrap"
              >
                <HardDrive className="w-3.5 h-3.5 text-violet-600 dark:text-violet-300" />
                Importer depuis Google Drive
              </button>
            ) : (
              <span className="text-xs text-slate-400 dark:text-slate-500">
                {uploadedUrl ? (isRunning ? 'Traitement…' : 'Aperçu chargé') : 'Aucune image chargée'}
              </span>
            )}
          </div>
        </div>

        {/* Image reconstruite card */}
        <div className="glass-panel rounded-2xl p-6 space-y-5 flex flex-col justify-between">
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                Image reconstruite
              </h2>
              {result ? (
                <button
                  type="button"
                  onClick={() => setShowBrainContour((v) => !v)}
                  className={`text-[11px] font-medium px-2 py-1 rounded-md border transition-colors cursor-pointer whitespace-nowrap ${
                    showBrainContour
                      ? 'border-teal-500/60 bg-teal-500/15 text-teal-700 dark:text-teal-300'
                      : 'border-slate-300 dark:border-white/15 text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                  }`}
                >
                  Contour cerveau
                </button>
              ) : (
                <span className="text-xs font-mono text-slate-400 dark:text-slate-500">
                  {isRunning ? 'Traitement…' : '—'}
                </span>
              )}
            </div>

            {uploadedUrl ? (
              <div className="aspect-square max-w-[256px] mx-auto rounded-xl bg-black overflow-hidden border border-slate-200 dark:border-white/15 flex items-center justify-center">
                {result ? (
                  <canvas
                    ref={reconCanvasRef}
                    className="w-full h-full object-contain [image-rendering:pixelated]"
                  />
                ) : (
                  <span className="text-xs text-slate-400 px-4 text-center">
                    {isRunning ? 'Compression en cours…' : 'Réponse API indisponible'}
                  </span>
                )}
              </div>
            ) : (
              <div className="aspect-square max-w-[290px] mx-auto rounded-xl border border-slate-200 dark:border-white/10 bg-slate-50/70 dark:bg-[#060712]/45 flex items-center justify-center p-6 text-center">
                <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
                  L’image reconstruite et sa carte de différence s’afficheront ici automatiquement.
                </p>
              </div>
            )}
          </div>

          <div className="flex justify-center min-h-[34px] items-center">
            {result ? (
              <button
                type="button"
                onClick={() =>
                  downloadReconstructedPng(
                    result.reconstructedU8,
                    result.size,
                    uploadedName
                      ? `reconstruite_${uploadedName.replace(/\.[^.]+$/, '')}.png`
                      : 'irm_reconstruite.png'
                  )
                }
                className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold rounded-lg bg-violet-600 text-white hover:bg-violet-500 transition-colors cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                Télécharger (PNG)
              </button>
            ) : (
              <span className="text-xs text-slate-400 dark:text-slate-500">En attente</span>
            )}
          </div>
        </div>

        {/* Différence card (Originale vs Reconstruite) — shown after import */}
        {result && (
          <div className="glass-panel rounded-2xl p-6 space-y-5 flex flex-col justify-between animate-stage-settle">
            <div className="space-y-4">
              <div className="flex items-center justify-between gap-2">
                <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                  Différence |Orig − Rec|
                </h2>
                <span className="text-[11px] font-mono text-teal-700 dark:text-teal-300 tabular-nums">
                  max {result.maxDiff}
                </span>
              </div>

              <div className="aspect-square max-w-[256px] mx-auto rounded-xl bg-[#070c18] overflow-hidden border border-slate-200 dark:border-white/15">
                <canvas
                  ref={diffCanvasRef}
                  className="w-full h-full object-contain [image-rendering:pixelated]"
                />
              </div>
            </div>

            <div className="text-center min-h-[34px] flex items-center justify-center">
              <span className="text-xs text-teal-700 dark:text-teal-300 font-medium">
                {result.isLossless
                  ? 'Uniforme = 0 perte entre originale et reconstruite'
                  : `Écart moyen : ${result.meanDiff.toFixed(4)}`}
              </span>
            </div>
          </div>
        )}
      </section>

      {/* Detailed Compression, Reconstruction Loss & Comparison Table (after import) */}
      {result && (
        <>
          <section className="glass-panel rounded-2xl p-6 space-y-5 animate-stage-settle">
            <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b border-slate-200 dark:border-white/10">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                Comparaison détaillée : compression &amp; qualité de reconstruction
              </h2>
              <span className="text-xs font-mono text-teal-700 dark:text-teal-300">
                {result.engineLabel ? `${result.engineLabel} · ` : ''}
                {result.isLossless ? 'Reconstruction exacte (0 bit perdu)' : `Perte max : ${result.maxDiff}`}
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left border-collapse min-w-[600px]">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-white/10 text-xs text-slate-500 dark:text-slate-400">
                    <th className="py-2.5 pr-4 font-medium">Indicateur</th>
                    <th className="py-2.5 px-3 font-medium">Image entière</th>
                    <th className="py-2.5 px-3 font-medium">Zone cerveau (&gt; 0,05)</th>
                    <th className="py-2.5 pl-3 font-medium">Interprétation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-white/5 text-xs">
                  <tr>
                    <td className="py-3 pr-4 font-medium text-slate-900 dark:text-white">
                      Perte de reconstruction (MSE)
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-teal-700 dark:text-teal-300">
                      {mse !== null ? mse.toFixed(6) : '—'}
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-teal-700 dark:text-teal-300">
                      {result.isLossless ? '0.000000' : (result.mseBrain ?? mse)?.toFixed(6)}
                    </td>
                    <td className="py-3 pl-3 text-slate-600 dark:text-slate-400">
                      0 indique aucune perte quadratique entre l’original et la reconstruction.
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3 pr-4 font-medium text-slate-900 dark:text-white">
                      Différence moyenne (MAE) / max
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-slate-800 dark:text-slate-200">
                      {result.meanDiff.toFixed(4)} / {result.maxDiff}
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-slate-800 dark:text-slate-200">
                      {result.isLossless ? '0.0000 / 0' : `${result.meanDiff.toFixed(4)} / ${result.maxDiff}`}
                    </td>
                    <td className="py-3 pl-3 text-slate-600 dark:text-slate-400">
                      Écart absolu pixel à pixel (sur une échelle 0 à 255).
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3 pr-4 font-medium text-slate-900 dark:text-white">PSNR</td>
                    <td className="py-3 px-3 font-mono tabular-nums text-slate-800 dark:text-slate-200">
                      {formatPsnr(result.psnrFull)}
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-teal-700 dark:text-teal-300">
                      {formatPsnr(result.psnrBrain)}
                    </td>
                    <td className="py-3 pl-3 text-slate-600 dark:text-slate-400">
                      Rapport signal sur bruit ; ∞ signifie une copie bit à bit identique.
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3 pr-4 font-medium text-slate-900 dark:text-white">SSIM</td>
                    <td className="py-3 px-3 font-mono tabular-nums text-slate-800 dark:text-slate-200">
                      {result.ssimFull.toFixed(4)}
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-teal-700 dark:text-teal-300">
                      {result.ssimBrain.toFixed(4)}
                    </td>
                    <td className="py-3 pl-3 text-slate-600 dark:text-slate-400">
                      Similarité structurelle (1,0000 = fidélité anatomique parfaite).
                    </td>
                  </tr>
                  <tr>
                    <td className="py-3 pr-4 font-medium text-slate-900 dark:text-white">
                      Octets économisés / Ratio
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-violet-700 dark:text-violet-300">
                      {savedBytes !== null ? `${savedBytes.toLocaleString('fr-FR')} o` : '—'}
                    </td>
                    <td className="py-3 px-3 font-mono tabular-nums text-slate-800 dark:text-slate-200">
                      {result.ratio.toFixed(2).replace('.', ',')}:1 ({bpp?.toFixed(2).replace('.', ',')} bit/px)
                    </td>
                    <td className="py-3 pl-3 text-slate-600 dark:text-slate-400">
                      Volume libéré pour {(result.brainPixelRatio * 100).toFixed(1)} % de pixels cerveau actifs.
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="pt-3 border-t border-slate-200 dark:border-white/10 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="font-mono text-slate-600 dark:text-slate-400 tabular-nums">
                Encodage : <span className="text-slate-900 dark:text-white">{result.encodeMs.toFixed(2)} ms</span>
                {' · '}
                Décodage : <span className="text-slate-900 dark:text-white">{result.decodeMs.toFixed(2)} ms</span>
              </div>
              <div className="flex items-center gap-2 font-mono text-[11px] text-slate-600 dark:text-slate-400">
                <span className="truncate max-w-[200px]">{result.encodedPreviewHex}</span>
                <button
                  type="button"
                  onClick={copyHexPreview}
                  className="inline-flex items-center gap-1 text-violet-600 dark:text-violet-300 hover:underline cursor-pointer"
                >
                  {copiedHex ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                  {copiedHex ? 'Copié' : 'Hex'}
                </button>
              </div>
            </div>
          </section>

          {/* Live Charts Card Row */}
          <section className="grid grid-cols-1 lg:grid-cols-2 gap-6 animate-stage-settle">
            <div className="glass-panel rounded-2xl p-6 space-y-4">
              <div className="flex items-baseline justify-between">
                <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                  Volume avant / après / économisé
                </h2>
                <span className="text-xs font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                  {result.reductionPct.toFixed(1).replace('.', ',')} % réduit
                </span>
              </div>
              <div className="h-52 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={sizeChartData} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridColor} vertical={false} />
                    <XAxis
                      dataKey="name"
                      tick={{ fill: axisColor, fontSize: 12 }}
                      axisLine={{ stroke: gridColor }}
                      tickLine={false}
                    />
                    <YAxis
                      tick={{ fill: axisColor, fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                      width={52}
                      tickFormatter={(v: number) => `${Math.round(v / 1000)}k`}
                    />
                    <Tooltip
                      cursor={{ fill: isDark ? 'rgba(167,139,250,0.08)' : 'rgba(15,23,42,0.04)' }}
                      content={
                        <ChartTooltip
                          isDark={isDark}
                          valueFormatter={(v) => [
                            `${Number(v).toLocaleString('fr-FR')} octets`,
                            'Volume',
                          ]}
                        />
                      }
                    />
                    <Bar dataKey="octets" radius={[8, 8, 0, 0]} maxBarSize={68}>
                      {sizeChartData.map((entry) => (
                        <Cell key={entry.name} fill={entry.barColor} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="glass-panel rounded-2xl p-6 space-y-4">
              <div className="flex items-baseline justify-between">
                <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                  Distribution des intensités
                </h2>
                <span className="text-xs font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                  Cerveau : {(result.brainPixelRatio * 100).toFixed(1)} %
                </span>
              </div>
              <div className="h-52 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={histogramChartData} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridColor} vertical={false} />
                    <XAxis
                      dataKey="rangeStart"
                      tick={{ fill: axisColor, fontSize: 11 }}
                      axisLine={{ stroke: gridColor }}
                      tickLine={false}
                    />
                    <YAxis
                      tick={{ fill: axisColor, fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                      width={44}
                    />
                    <Tooltip
                      cursor={{ fill: isDark ? 'rgba(45,212,191,0.08)' : 'rgba(15,23,42,0.04)' }}
                      content={
                        <ChartTooltip
                          isDark={isDark}
                          labelFormatter={(l) => `Intensité ${l}–${Math.min(255, Number(l) + 7)}`}
                          valueFormatter={(v) => [`${Number(v).toLocaleString('fr-FR')} px`, 'Pixels']}
                        />
                      }
                    />
                    <Bar dataKey="count" radius={[3, 3, 0, 0]}>
                      {histogramChartData.map((entry) => (
                        <Cell key={entry.bin} fill={entry.barColor} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>
        </>
      )}

      {/* Session History Table */}
      {history.length > 0 && (
        <section className="glass-panel rounded-2xl p-6 space-y-4 animate-stage-settle">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Clock className="w-4 h-4 text-slate-400 stroke-[1.6]" />
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                Historique des images testées
              </h2>
              <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
                ({history.length})
              </span>
            </div>
            <button
              type="button"
              onClick={() => onHistoryChange([])}
              className="inline-flex items-center gap-1 text-xs text-slate-500 dark:text-slate-400 hover:text-rose-500 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Vider
            </button>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse min-w-[700px]">
              <thead>
                <tr className="border-b border-slate-200 dark:border-white/10 text-slate-500 dark:text-slate-400">
                  <th className="py-2.5 pr-3 font-medium">Heure</th>
                  <th className="py-2.5 px-2 font-medium">Fichier</th>
                  <th className="py-2.5 px-2 font-medium text-right">Originale</th>
                  <th className="py-2.5 px-2 font-medium text-right">Compressée</th>
                  <th className="py-2.5 px-2 font-medium text-right">Réduction</th>
                  <th className="py-2.5 px-2 font-medium text-right">Perte MSE</th>
                  <th className="py-2.5 px-2 font-medium text-right">SSIM cerveau</th>
                  <th className="py-2.5 pl-2 font-medium text-right">Diff max</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-white/5 font-mono tabular-nums">
                {history.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-50 dark:hover:bg-white/[0.02]">
                    <td className="py-2.5 pr-3 text-slate-500 dark:text-slate-400">
                      {item.timestamp}
                    </td>
                    <td className="py-2.5 px-2 font-sans text-slate-900 dark:text-white max-w-[180px] truncate">
                      {item.fileName}
                    </td>
                    <td className="py-2.5 px-2 text-right text-slate-700 dark:text-slate-300">
                      {item.rawBytes.toLocaleString('fr-FR')} o
                    </td>
                    <td className="py-2.5 px-2 text-right text-violet-700 dark:text-violet-300">
                      {item.compressedBytes.toLocaleString('fr-FR')} o
                    </td>
                    <td className="py-2.5 px-2 text-right font-semibold text-slate-900 dark:text-white">
                      {item.reductionPct.toFixed(1).replace('.', ',')} %
                    </td>
                    <td className="py-2.5 px-2 text-right text-teal-700 dark:text-teal-300">
                      {item.mse === 0 ? '0,0000' : item.mse.toFixed(5)}
                    </td>
                    <td className="py-2.5 px-2 text-right text-slate-700 dark:text-slate-300">
                      {item.ssimBrain.toFixed(4)}
                    </td>
                    <td className="py-2.5 pl-2 text-right text-teal-700 dark:text-teal-300">
                      {item.maxDiff}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
