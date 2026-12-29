import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  HardDrive,
  RotateCcw,
  ShieldCheck,
  XCircle,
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
import { DEFAULT_EVAL_ROWS, EvalRow } from '../data/projectData';
import { LiveBenchmarkRow } from '../utils/mriProcessing';

const EVAL_KEY = 'bmcs_eval_rows_v2';

type ChartMetric = 'reductionPct' | 'psnrBrain' | 'psnrFull' | 'ssimBrain' | 'bpp';

interface EvaluationSectionProps {
  isDark: boolean;
  latestFileName: string | null;
  liveBenchmarks: Record<LiveBenchmarkRow['id'], LiveBenchmarkRow> | null;
}

export function EvaluationSection({
  isDark,
  latestFileName,
  liveBenchmarks,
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

  useEffect(() => {
    try {
      localStorage.setItem(EVAL_KEY, JSON.stringify(rows));
    } catch {
      // ignore
    }
  }, [rows]);

  useEffect(() => {
    if (!liveBenchmarks) return;
    const fmtPsnr = (v: number) => (!Number.isFinite(v) ? '∞' : v.toFixed(2));
    const fmtDiff = (v: number) => (v === 0 ? '0' : Number.isInteger(v) ? String(v) : v.toFixed(5));
    setRows((prev) =>
      prev.map((row) => {
        const entry =
          row.id === 'inn-eval'
            ? liveBenchmarks['inn-eval']
            : row.id === 'zip-eval'
              ? liveBenchmarks['zip-eval']
              : row.id === 'jpeg-eval'
                ? liveBenchmarks['jpeg-eval']
                : row.id === 'jp2-eval'
                  ? liveBenchmarks['jp2-eval']
                  : null;
        if (!entry) return row;
        return {
          ...row,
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
  }, [liveBenchmarks]);

  const updateRow = (id: string, field: keyof EvalRow, value: string) => {
    setRows((prev) => prev.map((r) => (r.id === id ? { ...r, [field]: value } : r)));
  };

  const handleReset = () => {
    setRows(DEFAULT_EVAL_ROWS);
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
    if (!liveBenchmarks) return null;
    const pixels = liveBenchmarks['inn-eval'].rawBytes / 4;
    const calc = (bytes: number) => (pixels > 0 ? (bytes * 8) / pixels : 0);
    return {
      'inn-eval': calc(liveBenchmarks['inn-eval'].compressedBytes),
      'zip-eval': calc(liveBenchmarks['zip-eval'].compressedBytes),
      'jpeg-eval': calc(liveBenchmarks['jpeg-eval'].compressedBytes),
      'jp2-eval': calc(liveBenchmarks['jp2-eval'].compressedBytes),
    } as Record<string, number>;
  }, [liveBenchmarks]);

  const chartData = useMemo(() => {
    if (activeMetric === 'bpp') {
      if (!bppByRowId) return [];
      return rows
        .map((r) => ({ method: r.method, value: Number((bppByRowId[r.id] ?? 0).toFixed(2)) }))
        .filter((d) => Number.isFinite(d.value) && d.value > 0);
    }
    return rows
      .map((r) => {
        const parsed = parseFloat(r[activeMetric].replace(',', '.').replace('%', ''));
        return { method: r.method, value: Number.isFinite(parsed) ? parsed : null };
      })
      .filter((d): d is { method: string; value: number } => d.value !== null);
  }, [rows, activeMetric, bppByRowId]);

  const infiniteMethods = useMemo(() => {
    if (activeMetric !== 'psnrBrain' && activeMetric !== 'psnrFull') return [];
    return rows.filter((r) => r[activeMetric].trim() === '∞').map((r) => r.method);
  }, [rows, activeMetric]);

  const bitwiseAudit = useMemo(() => {
    if (!liveBenchmarks) return [];
    const inn = liveBenchmarks['inn-eval'];
    const zm = liveBenchmarks['zeromask-eval'];
    const zip = liveBenchmarks['zip-eval'];
    const jp2 = liveBenchmarks['jp2-eval'];
    const jpeg = liveBenchmarks['jpeg-eval'];
    const pixels = Math.max(1, inn.rawBytes / 4);
    const fmtBytes = (b: number) => `${b.toLocaleString('fr-FR')} o`;
    const fmtBpp = (b: number) => `${((b * 8) / pixels).toFixed(2).replace('.', ',')} bpp`;
    const fmtDiff = (d: number) => (d === 0 ? '0' : Number.isInteger(d) ? String(d) : d.toFixed(5));

    return [
      {
        id: 'inn',
        label: 'INN (Lossless)',
        sub: inn.diffBits !== undefined ? `${inn.diffBits} bit modifié` : 'float32 continu',
        bytesLabel: fmtBytes(inn.compressedBytes),
        bppLabel: fmtBpp(inn.compressedBytes),
        diffLabel: fmtDiff(inn.maxDiff),
        psnrLabel: !Number.isFinite(inn.psnrFull) ? '∞' : `${inn.psnrFull.toFixed(2)} dB`,
        status: (inn.exactBitwise ?? !Number.isFinite(inn.psnrFull)) ? 'exact' : 'quantized',
        statusText: (inn.exactBitwise ?? !Number.isFinite(inn.psnrFull)) ? 'Exact bit-à-bit' : 'Écart mineur',
        pctWidth: 100,
      },
      {
        id: 'zm',
        label: 'ZeroMaskCNN',
        sub: zm.sourceLabel ? `Modèle : ${zm.sourceLabel}` : 'Masque + zlib',
        bytesLabel: fmtBytes(zm.compressedBytes),
        bppLabel: fmtBpp(zm.compressedBytes),
        diffLabel: fmtDiff(zm.maxDiff),
        psnrLabel: !Number.isFinite(zm.psnrFull) ? '∞' : `${zm.psnrFull.toFixed(2)} dB`,
        status: (zm.exactBitwise || (!Number.isFinite(zm.psnrFull) && zm.maxDiff === 0)) ? 'exact' : 'quantized',
        statusText: (zm.exactBitwise || (!Number.isFinite(zm.psnrFull) && zm.maxDiff === 0)) ? 'Exact bit-à-bit' : 'Arrondi 8 bits',
        pctWidth: (zm.exactBitwise || !Number.isFinite(zm.psnrFull)) ? 100 : Math.min(98, Math.max(40, zm.ssimFull * 100)),
      },
      {
        id: 'zip',
        label: 'ZIP (DEFLATE)',
        sub: 'Standard générique float32',
        bytesLabel: fmtBytes(zip.compressedBytes),
        bppLabel: fmtBpp(zip.compressedBytes),
        diffLabel: '0',
        psnrLabel: '∞',
        status: 'exact' as const,
        statusText: 'Exact bit-à-bit',
        pctWidth: 100,
      },
      {
        id: 'jp2',
        label: 'JPEG2000',
        sub: Number.isFinite(jp2.psnrFull) ? 'Tronqué en 8 bits (uint8)' : 'Wavelet sans perte',
        bytesLabel: fmtBytes(jp2.compressedBytes),
        bppLabel: fmtBpp(jp2.compressedBytes),
        diffLabel: fmtDiff(jp2.maxDiff),
        psnrLabel: !Number.isFinite(jp2.psnrFull) ? '∞' : `${jp2.psnrFull.toFixed(2)} dB`,
        status: !Number.isFinite(jp2.psnrFull) && jp2.maxDiff === 0 ? 'exact' : 'quantized',
        statusText: !Number.isFinite(jp2.psnrFull) && jp2.maxDiff === 0 ? 'Exact bit-à-bit' : 'Perte décimales',
        pctWidth: !Number.isFinite(jp2.psnrFull) ? 100 : Math.min(92, Math.max(55, (jp2.psnrFull / 80) * 100)),
      },
      {
        id: 'jpeg',
        label: 'JPEG (q=85)',
        sub: 'Compression destructive',
        bytesLabel: fmtBytes(jpeg.compressedBytes),
        bppLabel: fmtBpp(jpeg.compressedBytes),
        diffLabel: fmtDiff(jpeg.maxDiff),
        psnrLabel: !Number.isFinite(jpeg.psnrFull) ? '∞' : `${jpeg.psnrFull.toFixed(2)} dB`,
        status: 'lossy' as const,
        statusText: 'Avec perte',
        pctWidth: Math.min(82, Math.max(30, (jpeg.psnrFull / 80) * 100)),
      },
    ];
  }, [liveBenchmarks]);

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

  const innEntry = liveBenchmarks?.['inn-eval'] ?? null;
  const jp2Entry = liveBenchmarks?.['jp2-eval'] ?? null;
  const innExact = innEntry ? (innEntry.exactBitwise ?? !Number.isFinite(innEntry.psnrFull)) : null;
  const innBpp = innEntry ? (innEntry.compressedBytes * 8) / Math.max(1, innEntry.rawBytes / 4) : null;

  const gridColor = isDark ? 'rgba(196,181,253,0.12)' : '#E2E8F0';
  const axisColor = isDark ? '#A5B4FC' : '#475569';
  const tooltipStyle = {
    backgroundColor: isDark ? '#0B0D20' : '#FFFFFF',
    borderColor: isDark ? 'rgba(196,181,253,0.28)' : '#CBD5E1',
    borderRadius: '10px',
    fontSize: '12px',
    color: isDark ? '#F1F5F9' : '#0F172A',
  };

  return (
    <div className="space-y-8 animate-stage-settle">
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 py-1">
        <div className="space-y-2 max-w-2xl">
          <p className="text-[11px] font-mono uppercase tracking-wider text-teal-600 dark:text-teal-300">
            Évaluation comparative · Audit bit-à-bit float32
          </p>
          <h1 className="font-display text-3xl sm:text-4xl font-medium tracking-tight text-slate-900 dark:text-white">
            Évaluation &amp; comparaison
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-300">
            Audit d’intégrité bit-à-bit, PSNR, SSIM (image entière et masque cerveau{' '}
            <span className="font-mono">img &gt; 0.05</span>) et débit{' '}
            <span className="font-mono">bits/pixel</span> face à ZIP, JPEG et JPEG2000.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-white/20 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.08] cursor-pointer whitespace-nowrap"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Vider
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

      {liveBenchmarks && innEntry && jp2Entry && (
        <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="glass-panel rounded-xl p-5 space-y-2">
            <div className="flex items-center justify-between gap-2 text-slate-500 dark:text-slate-400">
              <span className="text-xs font-medium">Intégrité INN (float32)</span>
              <ShieldCheck className="w-4 h-4 stroke-[1.6] text-teal-600 dark:text-teal-300 shrink-0" />
            </div>
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-xl font-mono font-semibold tabular-nums text-teal-700 dark:text-teal-300">
                {innExact ? 'Exacte (∞)' : `${innEntry.psnrFull.toFixed(2)} dB`}
              </span>
              <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                {innEntry.diffBits !== undefined ? `${innEntry.diffBits} bit modifié` : `diff ${innEntry.maxDiff}`}
              </span>
            </div>
          </div>

          <div className="glass-panel rounded-xl p-5 space-y-2">
            <div className="flex items-center justify-between gap-2 text-slate-500 dark:text-slate-400">
              <span className="text-xs font-medium">Écart JPEG2000 (float32)</span>
              <AlertTriangle className="w-4 h-4 stroke-[1.6] text-amber-500 dark:text-amber-400 shrink-0" />
            </div>
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-xl font-mono font-semibold tabular-nums text-amber-600 dark:text-amber-300">
                {jp2Entry.maxDiff === 0
                  ? '0'
                  : Number.isInteger(jp2Entry.maxDiff)
                    ? String(jp2Entry.maxDiff)
                    : jp2Entry.maxDiff.toFixed(5)}
              </span>
              <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                PSNR {!Number.isFinite(jp2Entry.psnrFull) ? '∞' : `${jp2Entry.psnrFull.toFixed(2)} dB`}
              </span>
            </div>
          </div>

          <div className="glass-panel rounded-xl p-5 space-y-2">
            <div className="flex items-center justify-between gap-2 text-slate-500 dark:text-slate-400">
              <span className="text-xs font-medium">Débit INN (vs 32,00 bpp)</span>
              <HardDrive className="w-4 h-4 stroke-[1.6] text-violet-600 dark:text-violet-300 shrink-0" />
            </div>
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-xl font-mono font-semibold tabular-nums text-violet-700 dark:text-violet-300">
                {innBpp !== null ? `${innBpp.toFixed(2).replace('.', ',')} bpp` : '—'}
              </span>
              <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
                {innEntry.compressedBytes.toLocaleString('fr-FR')} o
              </span>
            </div>
          </div>
        </section>
      )}

      <section className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-base font-semibold text-slate-900 dark:text-white">
            Tableau d’évaluation (éditable)
          </h2>
          {latestFileName && liveBenchmarks && (
            <span className="text-[11px] font-mono text-teal-600 dark:text-teal-300">
              Synchronisé : {latestFileName} · base float32 (
              {liveBenchmarks['inn-eval'].rawBytes.toLocaleString('fr-FR')} o)
            </span>
          )}
        </div>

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

          {chartData.length === 0 ? (
            <div className="flex-1 min-h-[220px] flex items-center justify-center rounded-xl border border-dashed border-slate-300 dark:border-white/15 text-sm text-slate-500 dark:text-slate-400 text-center px-6">
              Importez une image dans le Studio pour tracer « {metricLabel[activeMetric]} ».
            </div>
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
                    contentStyle={tooltipStyle}
                    formatter={(v: unknown) => [
                      `${Number(v).toLocaleString('fr-FR')}${metricUnit[activeMetric]}`,
                      metricLabel[activeMetric],
                    ]}
                  />
                  <Bar dataKey="value" radius={[8, 8, 0, 0]} maxBarSize={68}>
                    {chartData.map((entry, idx) => (
                      <Cell
                        key={entry.method}
                        fill={
                          isDark
                            ? ['#8B5CF6', '#2DD4BF', '#38BDF8', '#60A5FA', '#F59E0B'][idx % 5]
                            : ['#6D28D9', '#0D9488', '#0284C7', '#2563EB', '#D97706'][idx % 5]
                        }
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}

          {infiniteMethods.length > 0 && (
            <p className="text-[11px] font-mono text-teal-600 dark:text-teal-300">
              PSNR = ∞ (sans perte exacte, non borné) : {infiniteMethods.join(' · ')}
            </p>
          )}
        </div>

        <div className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-4 flex flex-col">
          <div className="flex items-baseline justify-between gap-2">
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">
              Audit d’intégrité bit-à-bit
            </h2>
            <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
              float32 · 32 bpp
            </span>
          </div>

          {bitwiseAudit.length === 0 ? (
            <div className="flex-1 min-h-[220px] flex items-center justify-center rounded-xl border border-dashed border-slate-300 dark:border-white/15 text-sm text-slate-500 dark:text-slate-400 text-center px-6">
              Importez une coupe IRM (idéalement <span className="font-mono">.npy</span>) dans le
              Studio pour lancer la comparaison bit-à-bit.
            </div>
          ) : (
            <div className="space-y-3">
              {bitwiseAudit.map((item) => {
                const isExact = item.status === 'exact';
                const isLossy = item.status === 'lossy';
                return (
                  <div
                    key={item.id}
                    className="rounded-xl border border-slate-200 dark:border-white/10 bg-slate-50/70 dark:bg-[#060714]/70 p-3.5 space-y-2"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-900 dark:text-white truncate">
                          {item.label}
                        </div>
                        <div className="text-[11px] text-slate-500 dark:text-slate-400 truncate">
                          {item.sub}
                        </div>
                      </div>
                      <span
                        className={`inline-flex items-center gap-1 text-[11px] font-medium shrink-0 ${
                          isExact
                            ? 'text-teal-700 dark:text-teal-300'
                            : isLossy
                              ? 'text-rose-600 dark:text-rose-400'
                              : 'text-amber-600 dark:text-amber-300'
                        }`}
                      >
                        {isExact ? (
                          <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                        ) : isLossy ? (
                          <XCircle className="w-3.5 h-3.5 shrink-0" />
                        ) : (
                          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                        )}
                        {item.statusText}
                      </span>
                    </div>

                    <div className="h-1.5 w-full rounded-full bg-slate-200 dark:bg-white/10 overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          isExact
                            ? 'bg-teal-500 dark:bg-teal-400'
                            : isLossy
                              ? 'bg-rose-500 dark:bg-rose-400'
                              : 'bg-amber-500 dark:bg-amber-400'
                        }`}
                        style={{ width: `${item.pctWidth}%` }}
                      />
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 font-mono text-[10.5px] tabular-nums text-slate-600 dark:text-slate-400">
                      <span className="whitespace-nowrap">
                        {item.bytesLabel} · {item.bppLabel}
                      </span>
                      <span className="whitespace-nowrap">
                        PSNR <span className="text-slate-900 dark:text-slate-200">{item.psnrLabel}</span>
                        {' · '}diff <span className="text-slate-900 dark:text-slate-200">{item.diffLabel}</span>
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
