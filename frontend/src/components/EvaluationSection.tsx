import { useEffect, useMemo, useState } from 'react';
import { CheckSquare, Download, RotateCcw, Square } from 'lucide-react';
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
import { DEFAULT_EVAL_ROWS, EVAL_CHECKLIST, EvalRow } from '../data/projectData';
import { LiveBenchmarkRow } from '../utils/mriProcessing';

const EVAL_KEY = 'bmcs_eval_rows_v1';
const CHECKLIST_KEY = 'bmcs_eval_checklist_v1';

type ChartMetric = 'reductionPct' | 'psnrBrain' | 'psnrFull' | 'ssimBrain';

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

  const [checkedMap, setCheckedMap] = useState<Record<string, boolean>>(() => {
    try {
      const saved = localStorage.getItem(CHECKLIST_KEY);
      if (saved) return JSON.parse(saved) as Record<string, boolean>;
    } catch {
      // ignore
    }
    return {};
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
    try {
      localStorage.setItem(CHECKLIST_KEY, JSON.stringify(checkedMap));
    } catch {
      // ignore
    }
  }, [checkedMap]);

  // Synchronise automatiquement le tableau comparatif (même base float32) dès qu'une image est analysée
  useEffect(() => {
    if (!liveBenchmarks) return;
    const fmtPsnr = (v: number) => (!Number.isFinite(v) ? '∞' : v.toFixed(2));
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
          maxDiff: String(entry.maxDiff),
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

  const chartData = useMemo(() => {
    return rows
      .map((r) => {
        const parsed = parseFloat(r[activeMetric].replace(',', '.').replace('%', ''));
        return { method: r.method, value: Number.isFinite(parsed) ? parsed : null };
      })
      .filter((d): d is { method: string; value: number } => d.value !== null);
  }, [rows, activeMetric]);

  const infiniteMethods = useMemo(() => {
    if (activeMetric !== 'psnrBrain' && activeMetric !== 'psnrFull') return [];
    return rows.filter((r) => r[activeMetric].trim() === '∞').map((r) => r.method);
  }, [rows, activeMetric]);

  const metricLabel: Record<ChartMetric, string> = {
    reductionPct: 'Réduction (%)',
    psnrBrain: 'PSNR cerveau (dB)',
    psnrFull: 'PSNR entier (dB)',
    ssimBrain: 'SSIM cerveau',
  };

  const metricUnit: Record<ChartMetric, string> = {
    reductionPct: ' %',
    psnrBrain: ' dB',
    psnrFull: ' dB',
    ssimBrain: '',
  };

  const completed = EVAL_CHECKLIST.filter((c) => checkedMap[c.id]).length;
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
      {/* Header directly on the background — NO card around it */}
      <header className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 py-1">
        <div className="space-y-2 max-w-2xl">
          <p className="text-[11px] font-mono uppercase tracking-wider text-teal-600 dark:text-teal-300">
            Évaluation comparative · Jeu de test
          </p>
          <h1 className="font-display text-3xl sm:text-4xl font-medium tracking-tight text-slate-900 dark:text-white">
            Évaluation &amp; comparaison
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-300">
            Mesures PSNR, SSIM (image entière et zone cerveau masquée{' '}
            <span className="font-mono">img &gt; 0.05</span>), taux de compression et comparaison
            face à ZIP, JPEG et JPEG2000.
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

      {/* Evaluation Matrix */}
      <section className="glass-panel rounded-2xl p-6 space-y-4">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-base font-semibold text-slate-900 dark:text-white">
            Tableau d’évaluation (éditable)
          </h2>
          {latestFileName && liveBenchmarks && (
            <span className="text-[11px] font-mono text-teal-600 dark:text-teal-300">
              Synchronisé : {latestFileName} · base float32 ({liveBenchmarks['inn-eval'].rawBytes.toLocaleString('fr-FR')} o)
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

      {/* Evaluation Chart + Protocol Checklist */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 glass-panel rounded-2xl p-6 space-y-5 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">
              Graphique d’évaluation
            </h2>
            <div className="inline-flex flex-wrap items-center gap-1 p-1 bg-slate-100 dark:bg-[#060714] rounded-lg border border-slate-200 dark:border-white/10">
              {(['reductionPct', 'psnrBrain', 'psnrFull', 'ssimBrain'] as const).map((m) => (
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
              Renseignez la colonne « {metricLabel[activeMetric]} » pour afficher la comparaison
              graphique.
            </div>
          ) : (
            <div className="h-60 w-full">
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
                            ? ['#8B5CF6', '#2DD4BF', '#F59E0B', '#60A5FA'][idx % 4]
                            : ['#6D28D9', '#0D9488', '#D97706', '#2563EB'][idx % 4]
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
              PSNR = ∞ (sans perte, non borné) : {infiniteMethods.join(' · ')}
            </p>
          )}
        </div>

        <div className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-baseline justify-between">
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">
              Vérifications requises
            </h2>
            <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
              {completed} / {EVAL_CHECKLIST.length}
            </span>
          </div>

          <div className="h-1.5 w-full rounded-full bg-slate-100 dark:bg-[#060714] overflow-hidden">
            <div
              className="h-full bg-teal-500 dark:bg-teal-400 rounded-full transition-all duration-200"
              style={{ width: `${(completed / EVAL_CHECKLIST.length) * 100}%` }}
            />
          </div>

          <div className="divide-y divide-slate-100 dark:divide-white/5">
            {EVAL_CHECKLIST.map((item) => {
              const checked = Boolean(checkedMap[item.id]);
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() =>
                    setCheckedMap((prev) => ({ ...prev, [item.id]: !prev[item.id] }))
                  }
                  className="w-full py-3 flex items-start gap-3 text-left cursor-pointer hover:bg-slate-50 dark:hover:bg-white/[0.03] rounded px-1 -mx-1 transition-colors"
                >
                  {checked ? (
                    <CheckSquare className="w-4 h-4 text-teal-600 dark:text-teal-400 shrink-0 mt-0.5" />
                  ) : (
                    <Square className="w-4 h-4 text-slate-400 dark:text-slate-500 shrink-0 mt-0.5" />
                  )}
                  <span
                    className={`text-sm leading-snug ${
                      checked
                        ? 'line-through text-slate-400 dark:text-slate-500'
                        : 'text-slate-700 dark:text-slate-300'
                    }`}
                  >
                    {item.label}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </section>
    </div>
  );
}
