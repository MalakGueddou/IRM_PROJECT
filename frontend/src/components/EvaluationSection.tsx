import { useEffect, useMemo, useState } from 'react';
import {
  Award,
  CheckCircle2,
  Download,
  HardDrive,
  RotateCcw,
  ShieldCheck,
  TrendingUp,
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
import { DEFAULT_EVAL_ROWS, EvalRow, INN_TEST_SUMMARY, ParsedEvalPatch } from '../data/projectData';
import { LiveBenchmarkRow } from '../utils/mriProcessing';
import { ChartTooltip } from './ChartTooltip';

const EVAL_KEY = 'bmcs_eval_rows_v7';

type ChartMetric = 'reductionPct' | 'psnrBrain' | 'psnrFull' | 'ssimBrain' | 'bpp';

interface EvaluationSectionProps {
  isDark: boolean;
  latestFileName: string | null;
  liveBenchmarks: Record<LiveBenchmarkRow['id'], LiveBenchmarkRow> | null;
  onOpenDrive?: () => void;
  importedEvalBatch?: { id: number; sourceName: string; patches: ParsedEvalPatch[] } | null;
}

export function EvaluationSection({
  isDark,
  latestFileName,
  liveBenchmarks,
  onOpenDrive,
  importedEvalBatch,
}: EvaluationSectionProps) {
  const [rows, setRows] = useState<EvalRow[]>(() => {
    try {
      const saved = localStorage.getItem(EVAL_KEY);
      if (saved) return JSON.parse(saved) as EvalRow[];
    } catch {
      // ignore
    }
    return DEFAULT_EVAL_ROWS;
  });

  const [activeMetric, setActiveMetric] = useState<ChartMetric>('reductionPct');
  const [driveImportSource, setDriveImportSource] = useState<string | null>(null);

  useEffect(() => {
    if (!importedEvalBatch || importedEvalBatch.patches.length === 0) return;
    setRows((prev) =>
      prev.map((row) => {
        const patch = importedEvalBatch.patches.find((p) => p.id === row.id);
        if (!patch) return row;
        return {
          ...row,
          ...(patch.reductionPct !== undefined ? { reductionPct: patch.reductionPct } : {}),
          ...(patch.ratio !== undefined ? { ratio: patch.ratio } : {}),
          ...(patch.psnrFull !== undefined ? { psnrFull: patch.psnrFull } : {}),
          ...(patch.psnrBrain !== undefined ? { psnrBrain: patch.psnrBrain } : {}),
          ...(patch.ssimFull !== undefined ? { ssimFull: patch.ssimFull } : {}),
          ...(patch.ssimBrain !== undefined ? { ssimBrain: patch.ssimBrain } : {}),
          ...(patch.maxDiff !== undefined ? { maxDiff: patch.maxDiff } : {}),
        };
      })
    );
    setDriveImportSource(importedEvalBatch.sourceName);
  }, [importedEvalBatch]);

  useEffect(() => {
    try {
      localStorage.setItem(EVAL_KEY, JSON.stringify(rows));
    } catch {
      // ignore
    }
  }, [rows]);

  // Meilleur résultat réel du modèle proposé sur cette coupe (100 % aligné avec le Studio)
  const proposedEntry = useMemo(() => {
    if (!liveBenchmarks) return null;
    const inn = liveBenchmarks['inn-eval'];
    return { ...inn, label: 'INN (Lossless)', innBytes: inn.compressedBytes };
  }, [liveBenchmarks]);

  const isRealApiRun = Boolean(proposedEntry && proposedEntry.rawBytes >= 65536);

  // Synchronise les 3 lignes du tableau uniquement si l'API Python réelle (.pth + LZMA, base float32) a répondu
  useEffect(() => {
    if (!liveBenchmarks || !proposedEntry || !isRealApiRun) return;
    const fmtPsnr = (v: number) => (!Number.isFinite(v) ? '∞' : v.toFixed(2));
    const fmtDiff = (v: number) => (v === 0 ? '0' : Number.isInteger(v) ? String(v) : v.toFixed(5));
    setRows((prev) =>
      prev.map((row) => {
        const entry =
          row.id === 'inn-eval'
            ? proposedEntry
            : row.id === 'zip-eval'
              ? liveBenchmarks['zip-eval']
              : row.id === 'jp2-eval'
                ? liveBenchmarks['jp2-eval']
                : null;
        if (!entry) return row;

        const hasOpenJpeg = liveBenchmarks['jp2-eval']?.sourceLabel === 'OpenJPEG';
        const method =
          row.id === 'inn-eval'
            ? 'INN + 30 bits + LZMA'
            : row.id === 'zip-eval'
              ? 'ZIP classique (zlib-9)'
              : hasOpenJpeg
                ? 'JPEG2000 Lossless'
                : 'UINT32 (plans float32)';

        const category =
          row.id === 'inn-eval'
            ? 'Modèle INN réel (coupe Studio · 0 bit perdu)'
            : row.id === 'zip-eval'
              ? 'Sans perte générique (float32)'
              : hasOpenJpeg
                ? 'Standard médical float32'
                : 'Plans d’octets IEEE-754 + DEFLATE';

        return {
          ...row,
          method,
          category,
          reductionPct: entry.reductionPct.toFixed(1),
          ratio: entry.ratio.toFixed(2),
          psnrFull: fmtPsnr(entry.psnrFull),
          psnrBrain: fmtPsnr(entry.psnrBrain),
          ssimFull: entry.ssimFull.toFixed(4),
          ssimBrain: entry.ssimBrain.toFixed(4),
          maxDiff: fmtDiff(entry.maxDiff),
        };
      })
    );
  }, [liveBenchmarks, proposedEntry, isRealApiRun]);

  const updateRow = (id: string, field: keyof EvalRow, value: string) => {
    setRows((prev) => prev.map((r) => (r.id === id ? { ...r, [field]: value } : r)));
  };

  const handleReset = () => {
    setRows(DEFAULT_EVAL_ROWS);
    setDriveImportSource(null);
  };

  const exportCsv = () => {
    const header = [
      'Methode',
      'Categorie',
      'Reduction (%)',
      'Rapport',
      'PSNR entier (dB)',
      'PSNR cerveau (dB)',
      'SSIM entier',
      'SSIM cerveau',
      'Diff max',
    ];
    const lines = [
      header.join(';'),
      ...rows.map((r) =>
        [
          r.method,
          r.category,
          r.reductionPct,
          r.ratio,
          r.psnrFull,
          r.psnrBrain,
          r.ssimFull,
          r.ssimBrain,
          r.maxDiff,
        ].join(';')
      ),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'evaluation_test.csv';
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  const bppByRowId = useMemo(() => {
    if (isRealApiRun && liveBenchmarks && proposedEntry) {
      const pixels = proposedEntry.rawBytes / 4;
      const calc = (bytes: number) => (pixels > 0 ? (bytes * 8) / pixels : 0);
      return {
        'inn-eval': calc(proposedEntry.compressedBytes),
        'zip-eval': calc(liveBenchmarks['zip-eval'].compressedBytes),
        'jp2-eval': calc(liveBenchmarks['jp2-eval'].compressedBytes),
      } as Record<string, number>;
    }
    const result: Record<string, number> = {};
    for (const row of rows) {
      const red = parseFloat(row.reductionPct.replace(',', '.').replace('%', ''));
      if (Number.isFinite(red) && red > 0 && red < 100) {
        result[row.id] = 32 * (1 - red / 100);
      }
    }
    return result;
  }, [isRealApiRun, liveBenchmarks, proposedEntry, rows]);

  const chartData = useMemo(() => {
    const barPalette = isDark ? ['#8B5CF6', '#2DD4BF', '#60A5FA'] : ['#6D28D9', '#0D9488', '#2563EB'];
    const textPalette = isDark ? ['#C4B5FD', '#2DD4BF', '#60A5FA'] : ['#6D28D9', '#0D9488', '#2563EB'];

    const base =
      activeMetric === 'bpp'
        ? !bppByRowId
          ? []
          : rows
              .map((r) => ({ method: r.method, value: Number((bppByRowId[r.id] ?? 0).toFixed(2)) }))
              .filter((d) => Number.isFinite(d.value) && d.value > 0)
        : rows
            .map((r) => {
              const parsed = parseFloat(r[activeMetric].replace(',', '.').replace('%', ''));
              return { method: r.method, value: Number.isFinite(parsed) ? parsed : null };
            })
            .filter((d): d is { method: string; value: number } => d.value !== null);

    return base.map((d, idx) => ({
      ...d,
      barColor: barPalette[idx % barPalette.length],
      textColor: textPalette[idx % textPalette.length],
    }));
  }, [rows, activeMetric, bppByRowId, isDark]);

  const infiniteMethods = useMemo(() => {
    if (activeMetric !== 'psnrBrain' && activeMetric !== 'psnrFull') return [];
    return rows.filter((r) => r[activeMetric].trim() === '∞').map((r) => r.method);
  }, [rows, activeMetric]);

  const modelProofs = useMemo(() => {
    if (isRealApiRun && liveBenchmarks && proposedEntry) {
      const rawBytes = Math.max(1, proposedEntry.rawBytes);
      const pixels = Math.max(1, rawBytes / 4);
      const zip = liveBenchmarks['zip-eval'];
      const jp2 = liveBenchmarks['jp2-eval'];

      const fmtBytes = (b: number) => `${Math.round(b).toLocaleString('fr-FR')} o`;
      const fmtPct = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(1).replace('.', ',')} %`;
      const fmtBpp = (b: number) => `${((b * 8) / pixels).toFixed(2).replace('.', ',')} bpp`;

      const savedVsJp2 = jp2.compressedBytes - proposedEntry.compressedBytes;
      const pctVsJp2 = jp2.compressedBytes > 0 ? (savedVsJp2 / jp2.compressedBytes) * 100 : 0;

      const savedVsZip = zip.compressedBytes - proposedEntry.compressedBytes;
      const pctVsZip = zip.compressedBytes > 0 ? (savedVsZip / zip.compressedBytes) * 100 : 0;

      const isExact = (proposedEntry.exactBitwise ?? true) && proposedEntry.maxDiff === 0;

      const hasOpenJpeg = jp2.sourceLabel === 'OpenJPEG';
      const comparisonBars = [
        {
          id: 'proposed',
          label: 'INN + 30 bits + LZMA',
          detail: 'Modèle INN réel (coupe Studio)',
          bytes: proposedEntry.compressedBytes,
          reductionPct: proposedEntry.reductionPct,
          bpp: fmtBpp(proposedEntry.compressedBytes),
          isOurs: true,
        },
        {
          id: 'zip',
          label: 'ZIP classique (zlib-9)',
          detail: 'Sans perte générique',
          bytes: zip.compressedBytes,
          reductionPct: zip.reductionPct,
          bpp: fmtBpp(zip.compressedBytes),
          isOurs: false,
        },
        {
          id: 'jp2',
          label: hasOpenJpeg ? 'JPEG2000 Lossless' : 'UINT32 (plans float32)',
          detail: hasOpenJpeg ? 'Standard médical sans perte' : 'Plans IEEE-754 + DEFLATE',
          bytes: jp2.compressedBytes,
          reductionPct: jp2.reductionPct,
          bpp: fmtBpp(jp2.compressedBytes),
          isOurs: false,
        },
      ];

      const maxBytes = Math.max(...comparisonBars.map((b) => b.bytes), 1);

      const proofs = [
        {
          id: 'learned',
          title: 'Adapté aux IRM cérébrales (appris sur IXI-T1)',
          subtitle:
            'Contrairement à ZIP et JPEG2000 (algorithmes génériques), votre modèle INN exploite la structure du cerveau et le fond noir via PixelUnshuffle.',
          badge: 'IA médicale',
          tone: 'good' as const,
        },
        {
          id: 'correction',
          title: 'Reconstruction exacte (0 bit perdu)',
          subtitle:
            'Votre pipeline INN + résidu 30 bits garantit une fidélité bit-à-bit parfaite : PSNR ∞ et diff max 0.',
          badge: isExact ? '0 erreur' : 'Vérif.',
          tone: isExact ? ('good' as const) : ('neutral' as const),
        },
        {
          id: 'jp2',
          title:
            savedVsJp2 > 0
              ? `Plus compact que ${hasOpenJpeg ? 'JPEG2000 Lossless' : 'UINT32 (plans float32)'} (${fmtPct(pctVsJp2)})`
              : savedVsJp2 === 0
                ? `Égalité avec ${hasOpenJpeg ? 'JPEG2000 Lossless' : 'UINT32 (plans float32)'}`
                : `Face à ${hasOpenJpeg ? 'JPEG2000 Lossless' : 'UINT32 (plans float32)'} : ${fmtBytes(Math.abs(savedVsJp2))}`,
          subtitle:
            savedVsJp2 >= 0
              ? `${fmtBytes(savedVsJp2)} économisés sur cette coupe face à cette baseline sans perte.`
              : `${fmtBytes(proposedEntry.compressedBytes)} contre ${fmtBytes(jp2.compressedBytes)} sur cette coupe.`,
          badge: savedVsJp2 >= 0 ? 'Avantage' : 'Comparé',
          tone: savedVsJp2 >= 0 ? ('good' as const) : ('neutral' as const),
        },
        {
          id: 'zip',
          title:
            savedVsZip > 0
              ? `Dépasse ZIP de ${fmtPct(pctVsZip)}`
              : `Face à ZIP : ${fmtPct(pctVsZip)}`,
          subtitle:
            savedVsZip >= 0
              ? `${fmtBytes(savedVsZip)} gagnés face à ZIP (même base float32 : ${fmtBytes(rawBytes)} → ${fmtBytes(proposedEntry.compressedBytes)}).`
              : `Votre modèle : ${fmtBytes(proposedEntry.compressedBytes)} · ZIP : ${fmtBytes(zip.compressedBytes)} (réseau léger : 58,28 Ko).`,
          badge: fmtBpp(proposedEntry.compressedBytes),
          tone: savedVsZip >= 0 ? ('good' as const) : ('neutral' as const),
        },
      ];

      return {
        isLiveCoupe: true,
        gainLabel: hasOpenJpeg ? 'Gain vs JPEG2000 Lossless' : 'Gain vs UINT32 (float32)',
        gainPct: pctVsJp2,
        gainBytes: savedVsJp2,
        gainUnit: 'o',
        isExact,
        maxDiff: proposedEntry.maxDiff,
        comparisonBars,
        maxBytes,
        proofs,
        proposedBpp: (proposedEntry.compressedBytes * 8) / pixels,
        proposedSizeText: `${proposedEntry.compressedBytes.toLocaleString('fr-FR')} o · coupe Studio`,
      };
    }

    // Référence officielle du modèle entraîné sur les 6 248 images de test (float32)
    const rawBytes = 409468928;
    const pixels = rawBytes / 4;
    const innLzmaBytes = 204923880;
    const zipClassicBytes = 211226597;
    const innZipBytes = 226721632;
    const savedVsZip = zipClassicBytes - innLzmaBytes;
    const pctVsZip = (savedVsZip / zipClassicBytes) * 100;

    const comparisonBars = [
      {
        id: 'proposed',
        label: 'INN + 30 bits + LZMA',
        detail: 'Modèle entraîné (6 248 coupes test)',
        bytes: innLzmaBytes,
        reductionPct: 49.95,
        bpp: '16,01 bpp',
        isOurs: true,
      },
      {
        id: 'zip',
        label: 'ZIP classique (zlib-9)',
        detail: 'Baseline sans perte générique',
        bytes: zipClassicBytes,
        reductionPct: 48.41,
        bpp: '16,51 bpp',
        isOurs: false,
      },
      {
        id: 'inn-zip',
        label: 'INN + ZIP (zlib-9)',
        detail: 'Sans découpage 4 plans / LZMA',
        bytes: innZipBytes,
        reductionPct: 44.63,
        bpp: '17,72 bpp',
        isOurs: false,
      },
    ];

    const proofs = [
      {
        id: 'learned',
        title: 'Adapté aux IRM cérébrales (appris sur IXI-T1)',
        subtitle:
          'Contrairement à ZIP (générique), INN + 4 plans d’octets + 30 bits exploite la structure du cerveau pour regrouper les octets forts (A_byte_4 réduit à 90,16 % par LZMA).',
        badge: 'IA médicale',
        tone: 'good' as const,
      },
      {
        id: 'correction',
        title: 'Reconstruction exacte sur 6 248 / 6 248 coupes',
        subtitle:
          'Fidélité bit-à-bit vérifiée sur tout le jeu de test : 0 bit perdu, max diff = 0.0, PSNR ∞ et SSIM 1,0000.',
        badge: '0 erreur',
        tone: 'good' as const,
      },
      {
        id: 'zip',
        title: `Bat ZIP classique (+${pctVsZip.toFixed(1).replace('.', ',')} % d’économie supplémentaire)`,
        subtitle: `204,92 Mo contre 211,23 Mo pour ZIP sur les 409,47 Mo float32 initiaux (soit 6,30 Mo gagnés sur le jeu de test).`,
        badge: '16,01 bpp',
        tone: 'good' as const,
      },
      {
        id: 'model-weight',
        title: 'Modèle compact (58,28 Ko · 13 896 paramètres)',
        subtitle:
          'Même en incluant le fichier de poids .pth (59 677 o), la réduction globale reste à 49,94 % (1,998:1).',
        badge: '58,28 Ko',
        tone: 'good' as const,
      },
    ];

    return {
      isLiveCoupe: false,
      gainLabel: 'Gain vs ZIP classique (6 248 test)',
      gainPct: pctVsZip,
      gainBytes: savedVsZip,
      gainUnit: 'o',
      isExact: true,
      maxDiff: 0,
      comparisonBars,
      maxBytes: Math.max(...comparisonBars.map((b) => b.bytes), 1),
      proofs,
      proposedBpp: (innLzmaBytes * 8) / pixels,
      proposedSizeText: `${INN_TEST_SUMMARY.lzmaSize} · ${INN_TEST_SUMMARY.imagesTested} test`,
    };
  }, [isRealApiRun, liveBenchmarks, proposedEntry]);

  const metricLabel: Record<ChartMetric, string> = {
    reductionPct: 'Réduction (%)',
    psnrBrain: 'PSNR cerveau (dB)',
    psnrFull: 'PSNR entier (dB)',
    ssimBrain: 'SSIM cerveau',
    bpp: 'bits / pixel',
  };

  const metricUnit: Record<ChartMetric, string> = {
    reductionPct: ' %',
    psnrBrain: ' dB',
    psnrFull: ' dB',
    ssimBrain: '',
    bpp: ' bpp',
  };

  const metricHint: Record<ChartMetric, string> = {
    reductionPct: 'Plus grand = mieux (pourcentage d’espace économisé).',
    bpp: 'Plus petit = mieux : avant compression, un pixel float32 occupe 32 bits (ex. 16 bpp = fichier divisé par 2).',
    psnrBrain: 'Plus grand (ou ∞) = mieux : ∞ signifie MSE = 0 (aucun bit perdu dans la zone cerveau).',
    psnrFull: 'Plus grand (ou ∞) = mieux : ∞ signifie MSE = 0 (image identique bit à bit).',
    ssimBrain: 'Plus proche de 1,0000 = mieux (fidélité anatomique parfaite).',
  };

  const gridColor = isDark ? 'rgba(196,181,253,0.12)' : '#E2E8F0';
  const axisColor = isDark ? '#A5B4FC' : '#475569';

  return (
    <div className="space-y-8 animate-stage-settle">
      {/* Header directly on the background — NO card around it */}
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 py-1">
        <div className="space-y-2 max-w-2xl">
          <p className="text-[11px] font-mono uppercase tracking-wider text-teal-600 dark:text-teal-300">
            Évaluation 100 % sans perte · Preuves en direct
          </p>
          <h1 className="font-display text-3xl sm:text-4xl font-medium tracking-tight text-slate-900 dark:text-white">
            Évaluation &amp; comparaison
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-300">
            Comparaison strictement sans perte de{' '}
            <span className="font-semibold">INN + 30 bits + LZMA</span> face à{' '}
            <span className="font-semibold">ZIP classique</span>,{' '}
            <span className="font-semibold">INN + ZIP</span> et{' '}
            <span className="font-semibold">JPEG2000 Lossless</span> (PSNR, SSIM masque cerveau{' '}
            <span className="font-mono">img &gt; 0.05</span> et débit{' '}
            <span className="font-mono">bits/pixel</span>).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {onOpenDrive && (
            <button
              type="button"
              onClick={onOpenDrive}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-teal-500/40 bg-teal-500/10 text-teal-700 dark:text-teal-200 hover:bg-teal-500/20 cursor-pointer whitespace-nowrap"
            >
              <HardDrive className="w-3.5 h-3.5" />
              Google Drive
            </button>
          )}
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-white/20 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.08] cursor-pointer whitespace-nowrap"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Réinitialiser (6 248 test)
          </button>
          <button
            type="button"
            onClick={exportCsv}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold rounded-lg bg-violet-600 hover:bg-violet-500 text-white cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Exporter CSV
          </button>
        </div>
      </header>

      {/* Official 6,248-image Dataset Benchmark Banner */}
      <section className="glass-panel rounded-2xl p-5 grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="space-y-1">
          <div className="text-[11px] font-mono uppercase tracking-wider text-teal-600 dark:text-teal-300">
            Jeu de test officiel ({INN_TEST_SUMMARY.imagesTested} coupes)
          </div>
          <div className="text-sm font-semibold text-slate-900 dark:text-white">
            INN + 30 bits + LZMA : {INN_TEST_SUMMARY.lzmaReduction}
          </div>
          <div className="text-xs font-mono text-slate-500 dark:text-slate-400 tabular-nums">
            {INN_TEST_SUMMARY.lzmaSize} ({INN_TEST_SUMMARY.lzmaRatio}) · {INN_TEST_SUMMARY.lzmaWithModelReduction} avec .pth
          </div>
        </div>
        <div className="space-y-1">
          <div className="text-[11px] font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
            Baseline sans IA (même base)
          </div>
          <div className="text-sm font-semibold text-slate-900 dark:text-white">
            ZIP classique : {INN_TEST_SUMMARY.zipClassicReduction}
          </div>
          <div className="text-xs font-mono text-slate-500 dark:text-slate-400 tabular-nums">
            {INN_TEST_SUMMARY.zipClassicSize} ({INN_TEST_SUMMARY.zipClassicRatio}) · INN + ZIP : {INN_TEST_SUMMARY.innZipReduction}
          </div>
        </div>
        <div className="space-y-1">
          <div className="text-[11px] font-mono uppercase tracking-wider text-violet-600 dark:text-violet-300">
            Intégrité médicale bit-à-bit
          </div>
          <div className="text-sm font-semibold text-slate-900 dark:text-white">
            {INN_TEST_SUMMARY.identical} / {INN_TEST_SUMMARY.imagesTested} identiques
          </div>
          <div className="text-xs font-mono text-slate-500 dark:text-slate-400 tabular-nums">
            PSNR ∞ · SSIM 1,0000 · {INN_TEST_SUMMARY.diffBits} bit perdu
          </div>
        </div>
      </section>

      {/* Model Advantage KPIs (live API float32 or official 6,248-test model) */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="glass-panel rounded-xl p-5 space-y-2">
          <div className="flex items-center justify-between gap-2 text-slate-500 dark:text-slate-400">
            <span className="text-xs font-medium">{modelProofs.gainLabel}</span>
            <TrendingUp className="w-4 h-4 stroke-[1.6] text-teal-600 dark:text-teal-300 shrink-0" />
          </div>
          <div className="flex items-baseline justify-between gap-2">
            <span
              className={`text-xl font-mono font-semibold tabular-nums ${
                modelProofs.gainBytes >= 0
                  ? 'text-teal-700 dark:text-teal-300'
                  : 'text-slate-900 dark:text-white'
              }`}
            >
              {modelProofs.gainBytes >= 0 ? '+' : ''}
              {modelProofs.gainPct.toFixed(1).replace('.', ',')} %
            </span>
            <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 tabular-nums whitespace-nowrap">
              {modelProofs.gainBytes >= 0 ? '-' : '+'}
              {Math.abs(Math.round(modelProofs.gainBytes)).toLocaleString('fr-FR')} {modelProofs.gainUnit}
            </span>
          </div>
        </div>

        <div className="glass-panel rounded-xl p-5 space-y-2">
          <div className="flex items-center justify-between gap-2 text-slate-500 dark:text-slate-400">
            <span className="text-xs font-medium">Intégrité sans perte</span>
            <ShieldCheck className="w-4 h-4 stroke-[1.6] text-teal-600 dark:text-teal-300 shrink-0" />
          </div>
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-xl font-mono font-semibold tabular-nums text-teal-700 dark:text-teal-300">
              {modelProofs.isExact ? '0 bit perdu' : `diff ${modelProofs.maxDiff}`}
            </span>
            <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 tabular-nums whitespace-nowrap">
              {modelProofs.isExact ? 'PSNR ∞ · SSIM 1,0000' : 'Vérification requise'}
            </span>
          </div>
        </div>

        <div className="glass-panel rounded-xl p-5 space-y-2">
          <div className="flex items-center justify-between gap-2 text-slate-500 dark:text-slate-400">
            <span className="text-xs font-medium">Débit INN + 30 bits + LZMA</span>
            <Award className="w-4 h-4 stroke-[1.6] text-violet-600 dark:text-violet-300 shrink-0" />
          </div>
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-xl font-mono font-semibold tabular-nums text-violet-700 dark:text-violet-300">
              {modelProofs.proposedBpp.toFixed(2).replace('.', ',')} bpp
            </span>
            <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 tabular-nums whitespace-nowrap">
              {modelProofs.proposedSizeText}
            </span>
          </div>
        </div>
      </section>

      {/* Evaluation Matrix */}
      <section className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-base font-semibold text-slate-900 dark:text-white">
            Tableau d’évaluation (éditable)
          </h2>
          <div className="flex flex-wrap items-center gap-3">
            {driveImportSource && (
              <span className="text-[11px] font-mono text-violet-600 dark:text-violet-300">
                Drive : {driveImportSource}
              </span>
            )}
            {isRealApiRun && latestFileName && proposedEntry ? (
              <span className="text-[11px] font-mono text-teal-600 dark:text-teal-300">
                Synchronisé (Modèle réel) : {latestFileName} · base float32 (
                {proposedEntry.rawBytes.toLocaleString('fr-FR')} o)
              </span>
            ) : (
              <span className="text-[11px] font-mono text-teal-600 dark:text-teal-300">
                Résultats réels du modèle INN ({INN_TEST_SUMMARY.imagesTested} test)
              </span>
            )}
          </div>
        </div>

        {latestFileName && proposedEntry && !isRealApiRun && (
          <p className="text-[11px] text-slate-600 dark:text-slate-300 bg-slate-100/80 dark:bg-white/[0.04] border border-slate-200 dark:border-white/10 rounded-lg px-3 py-2">
            L’aperçu importé dans Studio (<span className="font-mono">{latestFileName}</span>) a été traité en mode local navigateur (sans serveur Python <span className="font-mono">.pth + LZMA</span>) — ce tableau conserve donc les résultats officiels du modèle INN entraîné (49,95 % vs ZIP 48,41 %).
          </p>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left border-collapse min-w-[820px]">
            <thead>
              <tr className="border-b border-slate-200 dark:border-white/10 text-xs font-medium text-slate-500 dark:text-slate-400">
                <th className="py-3 pr-3">Méthode</th>
                <th className="py-3 px-2">Réduction (%)</th>
                <th className="py-3 px-2">Rapport</th>
                <th className="py-3 px-2">PSNR entier</th>
                <th className="py-3 px-2">PSNR cerveau</th>
                <th className="py-3 px-2">SSIM entier</th>
                <th className="py-3 px-2">SSIM cerveau</th>
                <th className="py-3 pl-2">Diff max</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-white/5">
              {rows.map((row) => (
                <tr key={row.id}>
                  <td className="py-2.5 pr-3">
                    <div className="font-medium text-slate-900 dark:text-white whitespace-nowrap">
                      {row.method}
                    </div>
                    <div className="text-[11px] text-slate-500 dark:text-slate-400">
                      {row.category}
                    </div>
                  </td>
                  {(
                    [
                      'reductionPct',
                      'ratio',
                      'psnrFull',
                      'psnrBrain',
                      'ssimFull',
                      'ssimBrain',
                      'maxDiff',
                    ] as const
                  ).map((field) => (
                    <td key={field} className="py-2.5 px-2">
                      <input
                        type="text"
                        value={row[field]}
                        placeholder="—"
                        onChange={(e) => updateRow(row.id, field, e.target.value)}
                        className="w-20 px-2 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-white/15 bg-slate-50 dark:bg-[#060714] text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:border-violet-400"
                      />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Evaluation Chart + Live Proof of Model Efficiency */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 glass-panel rounded-2xl p-6 space-y-5 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">
              Graphique d’évaluation
            </h2>
            <div className="inline-flex flex-wrap items-center gap-1 p-1 bg-slate-100 dark:bg-[#060714] rounded-lg border border-slate-200 dark:border-white/10">
              {(['reductionPct', 'bpp', 'psnrBrain', 'psnrFull', 'ssimBrain'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setActiveMetric(m)}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                    activeMetric === m
                      ? 'bg-slate-900 dark:bg-violet-500 text-white'
                      : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
                  }`}
                >
                  {metricLabel[m]}
                </button>
              ))}
            </div>
          </div>

          <p className="text-xs text-slate-600 dark:text-slate-300 bg-slate-100/80 dark:bg-white/[0.04] border border-slate-200 dark:border-white/10 rounded-lg px-3 py-2">
            {metricHint[activeMetric]}
          </p>

          {chartData.length === 0 ? (
            infiniteMethods.length > 0 &&
            (activeMetric === 'psnrBrain' || activeMetric === 'psnrFull') ? (
              <div className="flex-1 min-h-[240px] flex flex-col items-center justify-center rounded-xl border border-teal-400/35 bg-teal-500/10 text-center px-6 py-6 space-y-3">
                <ShieldCheck className="w-9 h-9 text-teal-600 dark:text-teal-300 stroke-[1.5]" />
                <div className="space-y-1">
                  <div className="text-base font-semibold text-teal-800 dark:text-teal-200 font-mono">
                    {metricLabel[activeMetric]} = ∞ (Infini)
                  </div>
                  <p className="text-xs text-slate-700 dark:text-slate-300 max-w-md leading-relaxed">
                    Toutes les méthodes sans perte reconstruisent l’image avec{' '}
                    <span className="font-mono font-semibold">MSE = 0</span> (0 bit perdu). Une
                    valeur infinie ne peut pas être tracée en barre finie — c’est le meilleur
                    résultat possible !
                  </p>
                </div>
                <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                  {infiniteMethods.map((name) => (
                    <span
                      key={name}
                      className="text-[11px] font-mono px-2.5 py-1 rounded-md border border-teal-500/30 bg-white/70 dark:bg-[#060714]/70 text-teal-700 dark:text-teal-300"
                    >
                      {name} : ∞
                    </span>
                  ))}
                </div>
              </div>
            ) : activeMetric === 'psnrBrain' || activeMetric === 'psnrFull' ? (
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={[]} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke={gridColor} vertical={false} />
                    <XAxis
                      dataKey="method"
                      tick={{ fill: axisColor, fontSize: 11 }}
                      axisLine={{ stroke: gridColor }}
                      tickLine={false}
                    />
                    <YAxis
                      tick={{ fill: axisColor, fontSize: 11 }}
                      axisLine={false}
                      tickLine={false}
                      width={54}
                      domain={[0, 100]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex-1 min-h-[220px] flex items-center justify-center rounded-xl border border-dashed border-slate-300 dark:border-white/15 text-sm text-slate-500 dark:text-slate-400 text-center px-6">
                Importez une image dans le Studio pour tracer « {metricLabel[activeMetric]} ».
              </div>
            )
          ) : (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridColor} vertical={false} />
                  <XAxis
                    dataKey="method"
                    tick={{ fill: axisColor, fontSize: 11 }}
                    axisLine={{ stroke: gridColor }}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fill: axisColor, fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                    width={54}
                  />
                  <Tooltip
                    cursor={{ fill: isDark ? 'rgba(167,139,250,0.08)' : 'rgba(15,23,42,0.04)' }}
                    content={
                      <ChartTooltip
                        isDark={isDark}
                        valueFormatter={(v) => [
                          `${Number(v).toLocaleString('fr-FR')}${metricUnit[activeMetric]}`,
                          metricLabel[activeMetric],
                        ]}
                      />
                    }
                  />
                  <Bar dataKey="value" radius={[8, 8, 0, 0]} maxBarSize={68}>
                    {chartData.map((entry) => (
                      <Cell key={entry.method} fill={entry.barColor} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}

          {infiniteMethods.length > 0 && chartData.length > 0 && (
            <p className="text-[11px] font-mono text-teal-600 dark:text-teal-300">
              PSNR = ∞ (sans perte exacte, non borné) : {infiniteMethods.join(' · ')}
            </p>
          )}
        </div>

        {/* Live Proofs of Model Effectiveness */}
        <div className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-5 flex flex-col">
          <div className="flex items-baseline justify-between gap-2">
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">
              Preuves d’efficacité du modèle
            </h2>
            <span className="text-[11px] font-mono text-violet-600 dark:text-violet-300 whitespace-nowrap">
              {modelProofs.isLiveCoupe ? 'Coupe Studio (.pth)' : 'Test officiel (6 248)'}
            </span>
          </div>

          <div className="space-y-4">
              {/* Visual Size Ranking Bars (shorter = more efficient) */}
              <div className="space-y-2.5">
                <div className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                  Taille finale compressée (plus courte = plus efficace)
                </div>
                {modelProofs.comparisonBars.map((bar) => {
                  const widthPct = Math.max(8, (bar.bytes / modelProofs.maxBytes) * 100);
                  return (
                    <div key={bar.id} className="space-y-1">
                      <div className="flex items-baseline justify-between gap-2 text-[11px]">
                        <span
                          className={`truncate ${
                            bar.isOurs
                              ? 'font-semibold text-violet-700 dark:text-violet-300'
                              : 'text-slate-700 dark:text-slate-300'
                          }`}
                        >
                          {bar.label}{' '}
                          <span className="text-slate-400 dark:text-slate-500 font-normal">
                            · {bar.detail}
                          </span>
                        </span>
                        <span className="font-mono tabular-nums text-slate-700 dark:text-slate-200 whitespace-nowrap shrink-0">
                          {bar.bytes.toLocaleString('fr-FR')} o · {bar.reductionPct.toFixed(1).replace('.', ',')}%
                        </span>
                      </div>
                      <div className="h-2 w-full rounded-full bg-slate-200 dark:bg-white/10 overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-500 ${
                            bar.isOurs
                              ? 'bg-gradient-to-r from-violet-500 to-teal-400'
                              : 'bg-slate-400 dark:bg-slate-500'
                          }`}
                          style={{ width: `${widthPct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Concrete Proof Cards */}
              <div className="space-y-2.5 pt-1">
                {modelProofs.proofs.map((proof) => (
                  <div
                    key={proof.id}
                    className={`rounded-xl border p-3 space-y-1 ${
                      proof.tone === 'good'
                        ? 'border-teal-400/30 bg-teal-500/10'
                        : 'border-slate-200 dark:border-white/10 bg-slate-50/70 dark:bg-[#060714]/70'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-1.5 min-w-0">
                        {proof.tone === 'good' ? (
                          <CheckCircle2 className="w-3.5 h-3.5 text-teal-600 dark:text-teal-300 shrink-0" />
                        ) : (
                          <Award className="w-3.5 h-3.5 text-violet-500 dark:text-violet-300 shrink-0" />
                        )}
                        <span className="text-xs font-semibold text-slate-900 dark:text-white truncate">
                          {proof.title}
                        </span>
                      </div>
                      <span className="text-[10.5px] font-mono whitespace-nowrap text-slate-600 dark:text-slate-300 shrink-0">
                        {proof.badge}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-600 dark:text-slate-300 leading-snug">
                      {proof.subtitle}
                    </p>
                  </div>
                ))}
              </div>
            </div>
        </div>
      </section>
    </div>
  );
}
