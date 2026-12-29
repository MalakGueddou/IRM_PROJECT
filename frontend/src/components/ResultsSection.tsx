import { useEffect, useMemo, useState } from 'react';
import { Download, Plus, RotateCcw, Trash2 } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  DEFAULT_LOSS_ROWS,
  DEFAULT_MODEL_RESULTS,
  LossEpochRow,
  ModelResultRow,
} from '../data/projectData';
import { LiveBenchmarkRow, SessionHistoryItem } from '../utils/mriProcessing';

const LOSS_KEY = 'bmcs_loss_rows_v1';
const RESULTS_KEY = 'bmcs_model_results_v1';
const CONFIGURED_API_URL = (import.meta.env.VITE_API_URL as string | undefined)?.trim() || '';

interface ResultsSectionProps {
  isDark: boolean;
  sessionHistory: SessionHistoryItem[];
  latestFileName: string | null;
  liveBenchmarks: Record<LiveBenchmarkRow['id'], LiveBenchmarkRow> | null;
}

export function ResultsSection({
  isDark,
  sessionHistory,
  latestFileName,
  liveBenchmarks,
}: ResultsSectionProps) {
  const [lossRows, setLossRows] = useState<LossEpochRow[]>(() => {
    try {
      const saved = localStorage.getItem(LOSS_KEY);
      if (saved) return JSON.parse(saved) as LossEpochRow[];
    } catch {
      // ignore
    }
    return DEFAULT_LOSS_ROWS;
  });

  const [modelRows, setModelRows] = useState<ModelResultRow[]>(() => {
    try {
      const saved = localStorage.getItem(RESULTS_KEY);
      if (saved) return JSON.parse(saved) as ModelResultRow[];
    } catch {
      // ignore
    }
    return DEFAULT_MODEL_RESULTS;
  });

  useEffect(() => {
    try {
      localStorage.setItem(LOSS_KEY, JSON.stringify(lossRows));
    } catch {
      // ignore
    }
  }, [lossRows]);

  useEffect(() => {
    try {
      localStorage.setItem(RESULTS_KEY, JSON.stringify(modelRows));
    } catch {
      // ignore
    }
  }, [modelRows]);

  const liveSummary = useMemo(() => {
    if (sessionHistory.length === 0) return null;
    const count = sessionHistory.length;
    const avgRaw = sessionHistory.reduce((s, i) => s + i.rawBytes, 0) / count;
    const avgComp = sessionHistory.reduce((s, i) => s + i.compressedBytes, 0) / count;
    const avgRed = sessionHistory.reduce((s, i) => s + i.reductionPct, 0) / count;
    const avgRatio = avgComp > 0 ? avgRaw / avgComp : 1;
    const avgMse = sessionHistory.reduce((s, i) => s + i.mse, 0) / count;
    const maxDiff = Math.max(...sessionHistory.map((i) => i.maxDiff));
    return { count, avgRaw, avgComp, avgRed, avgRatio, avgMse, maxDiff };
  }, [sessionHistory]);

  const fetchTrainingHistory = (force = false) => {
    if (!CONFIGURED_API_URL) return;
    const hasRealManual = lossRows.some((r) => {
      const t = r.trainLoss.trim();
      const v = r.valLoss.trim();
      return (t !== '' && Number(t.replace(',', '.')) !== 0) || (v !== '' && Number(v.replace(',', '.')) !== 0);
    });
    if (!force && hasRealManual) return;

    fetch(`${CONFIGURED_API_URL.replace(/\/+$/, '')}/training-history`)
      .then((res) => ((res.ok && (res.headers.get('content-type') || '').includes('application/json')) ? res.json() : null))
      .then((data: { epochs?: LossEpochRow[] } | null) => {
        if (!data?.epochs || data.epochs.length === 0) return;
        setLossRows(data.epochs);
      })
      .catch((err) => {
        console.error('Impossible de charger /training-history :', err);
      });
  };

  useEffect(() => {
    fetchTrainingHistory(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Synchronise automatiquement TOUTES les lignes (INN, ZeroMaskCNN, Test global UINT32) dès qu'une image est testée
  useEffect(() => {
    if (!liveSummary) return;
    setModelRows((prev) =>
      prev.map((row) => {
        if (row.id === 'inn') {
          return {
            ...row,
            imagesTested: String(liveSummary.count),
            originalSize: `${Math.round(liveSummary.avgRaw).toLocaleString('fr-FR')} o`,
            compressedSize: `${Math.round(liveSummary.avgComp).toLocaleString('fr-FR')} o`,
            reductionPct: `${liveSummary.avgRed.toFixed(1)} %`,
            ratio: `${liveSummary.avgRatio.toFixed(2)}:1`,
            maxDiff: String(liveSummary.maxDiff),
          };
        }
        if (row.id === 'zeromask' && liveBenchmarks?.['zeromask-eval']) {
          const zm = liveBenchmarks['zeromask-eval'];
          return {
            ...row,
            imagesTested: '1',
            originalSize: `${zm.rawBytes.toLocaleString('fr-FR')} o`,
            compressedSize: `${zm.compressedBytes.toLocaleString('fr-FR')} o`,
            reductionPct: `${zm.reductionPct.toFixed(1)} %`,
            ratio: `${zm.ratio.toFixed(2)}:1`,
            maxDiff: String(zm.maxDiff),
          };
        }
        if (row.id === 'uint32' && liveBenchmarks?.['uint32-eval']) {
          const u32 = liveBenchmarks['uint32-eval'];
          return {
            ...row,
            imagesTested: '1',
            originalSize: `${u32.rawBytes.toLocaleString('fr-FR')} o`,
            compressedSize: `${u32.compressedBytes.toLocaleString('fr-FR')} o`,
            reductionPct: `${u32.reductionPct.toFixed(1)} %`,
            ratio: `${u32.ratio.toFixed(2)}:1`,
            maxDiff: String(u32.maxDiff),
          };
        }
        return row;
      })
    );
  }, [liveSummary, liveBenchmarks]);

  const updateLoss = (id: string, field: keyof LossEpochRow, value: string) => {
    setLossRows((prev) => prev.map((r) => (r.id === id ? { ...r, [field]: value } : r)));
  };

  const addEpoch = () => {
    const nextNum = lossRows.length + 1;
    setLossRows((prev) => [
      ...prev,
      { id: `ep-${Date.now()}`, epoch: `Époque ${nextNum}`, trainLoss: '', valLoss: '' },
    ]);
  };

  const removeEpoch = (id: string) => {
    setLossRows((prev) => (prev.length > 1 ? prev.filter((r) => r.id !== id) : prev));
  };

  const updateModelRow = (id: string, field: keyof ModelResultRow, value: string) => {
    setModelRows((prev) => prev.map((r) => (r.id === id ? { ...r, [field]: value } : r)));
  };

  const resetAll = () => {
    setLossRows(DEFAULT_LOSS_ROWS);
    setModelRows(DEFAULT_MODEL_RESULTS);
    fetchTrainingHistory(true);
  };

  const exportCsv = () => {
    const header = [
      'Approche',
      'Images',
      'Taille originale',
      'Taille compressée',
      'Réduction (%)',
      'Rapport',
      'Diff max',
      'Modèle inclus',
    ];
    const lines = [
      header.join(';'),
      ...modelRows.map((r) =>
        [
          r.name,
          r.imagesTested,
          r.originalSize,
          r.compressedSize,
          r.reductionPct,
          r.ratio,
          r.maxDiff,
          r.modelIncluded,
        ].join(';')
      ),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'resultats_modele.csv';
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  const parsedLossData = useMemo(
    () =>
      lossRows
        .map((r) => {
          const t = parseFloat(r.trainLoss.replace(',', '.'));
          const v = parseFloat(r.valLoss.replace(',', '.'));
          return {
            epoch: r.epoch,
            train: Number.isFinite(t) ? t : null,
            val: Number.isFinite(v) ? v : null,
          };
        })
        .filter((d) => d.train !== null || d.val !== null),
    [lossRows]
  );

  const liveMseChartData = useMemo(
    () =>
      [...sessionHistory]
        .reverse()
        .map((item, idx) => ({
          epoch: `Img ${idx + 1}`,
          train: item.mse,
          val: null,
        })),
    [sessionHistory]
  );

  const usingLiveMseFallback = parsedLossData.length === 0 && liveMseChartData.length > 0;
  const activeLossChartData = usingLiveMseFallback ? liveMseChartData : parsedLossData;

  const parsedReductionData = useMemo(
    () =>
      modelRows
        .map((r) => {
          const val = parseFloat(r.reductionPct.replace(',', '.').replace('%', ''));
          return { name: r.name, reduction: Number.isFinite(val) ? val : null };
        })
        .filter((d): d is { name: string; reduction: number } => d.reduction !== null),
    [modelRows]
  );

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
          <p className="text-[11px] font-mono uppercase tracking-wider text-violet-600 dark:text-violet-300">
            Entraînement &amp; performances · Valeurs modifiables
          </p>
          <h1 className="font-display text-3xl sm:text-4xl font-medium tracking-tight text-slate-900 dark:text-white">
            Résultats du modèle
          </h1>
          <p className="text-sm text-slate-600 dark:text-slate-300">
            Renseignez la perte de reconstruction et le taux de compression de vos essais : les
            graphiques se tracent automatiquement et sont sauvegardés dans votre navigateur.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={resetAll}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-slate-300 dark:border-white/20 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.08] cursor-pointer whitespace-nowrap"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Réinitialiser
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

      {/* Live summary directly from Studio uploads */}
      {liveSummary && (
        <section className="glass-panel rounded-2xl p-5 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-0.5">
            <div className="text-[11px] font-mono uppercase tracking-wider text-teal-600 dark:text-teal-300">
              Synchronisé automatiquement avec le Studio
            </div>
            <div className="text-sm font-medium text-slate-900 dark:text-white">
              {liveSummary.count} image{liveSummary.count > 1 ? 's' : ''} testée{liveSummary.count > 1 ? 's' : ''}
              {latestFileName ? ` · dernière : ${latestFileName}` : ''}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-6 font-mono text-xs tabular-nums">
            <div>
              <div className="text-slate-500 dark:text-slate-400">Réduction moy.</div>
              <div className="text-sm font-semibold text-violet-700 dark:text-violet-300">
                {liveSummary.avgRed.toFixed(1).replace('.', ',')} %
              </div>
            </div>
            <div>
              <div className="text-slate-500 dark:text-slate-400">Rapport moy.</div>
              <div className="text-sm font-semibold text-slate-900 dark:text-white">
                {liveSummary.avgRatio.toFixed(2).replace('.', ',')}:1
              </div>
            </div>
            <div>
              <div className="text-slate-500 dark:text-slate-400">MSE moy.</div>
              <div className="text-sm font-semibold text-teal-700 dark:text-teal-300">
                {liveSummary.avgMse === 0 ? '0,0000' : liveSummary.avgMse.toFixed(5)}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Loss Curves Card */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">
              Perte de reconstruction (Loss)
            </h2>
            <button
              type="button"
              onClick={addEpoch}
              className="inline-flex items-center gap-1 text-xs font-medium text-violet-600 dark:text-violet-300 hover:underline cursor-pointer"
            >
              <Plus className="w-3.5 h-3.5" />
              Ajouter époque
            </button>
          </div>

          <div className="space-y-2">
            <div className="grid grid-cols-[1fr_1fr_1fr_24px] gap-2 text-[11px] font-medium text-slate-500 dark:text-slate-400 px-1">
              <span>Époque</span>
              <span>Train Loss</span>
              <span>Val Loss</span>
              <span />
            </div>
            {lossRows.map((row) => (
              <div key={row.id} className="grid grid-cols-[1fr_1fr_1fr_24px] gap-2 items-center">
                <input
                  type="text"
                  value={row.epoch}
                  onChange={(e) => updateLoss(row.id, 'epoch', e.target.value)}
                  className="min-w-0 px-2.5 py-1.5 text-xs rounded-lg border border-slate-200 dark:border-white/15 bg-slate-50 dark:bg-[#060714] text-slate-900 dark:text-slate-100 focus:outline-none focus:border-violet-400"
                />
                <input
                  type="text"
                  value={row.trainLoss}
                  placeholder="—"
                  onChange={(e) => updateLoss(row.id, 'trainLoss', e.target.value)}
                  className="min-w-0 px-2.5 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-white/15 bg-slate-50 dark:bg-[#060714] text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:border-violet-400"
                />
                <input
                  type="text"
                  value={row.valLoss}
                  placeholder="—"
                  onChange={(e) => updateLoss(row.id, 'valLoss', e.target.value)}
                  className="min-w-0 px-2.5 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-white/15 bg-slate-50 dark:bg-[#060714] text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:border-violet-400"
                />
                <button
                  type="button"
                  onClick={() => removeEpoch(row.id)}
                  disabled={lossRows.length <= 1}
                  aria-label="Supprimer l'époque"
                  className="p-1 text-slate-400 hover:text-rose-400 disabled:opacity-25 cursor-pointer disabled:cursor-default"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-7 glass-panel rounded-2xl p-6 flex flex-col justify-between space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-base font-semibold text-slate-900 dark:text-white">
              {usingLiveMseFallback
                ? 'Perte de reconstruction MSE (images testées)'
                : 'Évolution de la perte (Train / Validation)'}
            </h2>
            {usingLiveMseFallback && (
              <span className="text-[11px] font-mono text-teal-600 dark:text-teal-300">
                Direct · Studio (saisissez vos époques pour remplacer)
              </span>
            )}
          </div>
          {activeLossChartData.length === 0 ? (
            <div className="h-56 flex items-center justify-center rounded-xl border border-dashed border-slate-300 dark:border-white/15 text-sm text-slate-500 dark:text-slate-400 text-center px-6">
              Importez une image dans le Studio ou entrez vos valeurs de Train Loss / Val Loss pour tracer la courbe.
            </div>
          ) : (
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={activeLossChartData} margin={{ top: 10, right: 20, left: 4, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridColor} vertical={false} />
                  <XAxis
                    dataKey="epoch"
                    tick={{ fill: axisColor, fontSize: 12 }}
                    axisLine={{ stroke: gridColor }}
                    tickLine={false}
                  />
                  <YAxis
                    tick={{ fill: axisColor, fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                    width={54}
                  />
                  <Tooltip contentStyle={tooltipStyle} />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Line
                    type="monotone"
                    dataKey="train"
                    name={usingLiveMseFallback ? 'Perte MSE (reconstruction)' : 'Train Loss'}
                    stroke={isDark ? '#A78BFA' : '#6D28D9'}
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                    connectNulls
                  />
                  {!usingLiveMseFallback && (
                    <Line
                      type="monotone"
                      dataKey="val"
                      name="Validation Loss"
                      stroke={isDark ? '#2DD4BF' : '#0D9488'}
                      strokeWidth={2.5}
                      strokeDasharray="6 3"
                      dot={{ r: 4 }}
                      connectNulls
                    />
                  )}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </section>

      {/* Model Results Table + Bar Chart */}
      <section className="glass-panel rounded-2xl p-6 space-y-5">
        <h2 className="text-base font-semibold text-slate-900 dark:text-white">
          Comparaison des taux de compression &amp; fidélité
        </h2>

        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left border-collapse min-w-[780px]">
            <thead>
              <tr className="border-b border-slate-200 dark:border-white/10 text-xs font-medium text-slate-500 dark:text-slate-400">
                <th className="py-3 pr-3">Approche</th>
                <th className="py-3 px-2">Images</th>
                <th className="py-3 px-2">Taille originale</th>
                <th className="py-3 px-2">Taille compressée</th>
                <th className="py-3 px-2">Réduction (%)</th>
                <th className="py-3 px-2">Rapport</th>
                <th className="py-3 px-2">Diff max</th>
                <th className="py-3 pl-2">Modèle inclus</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-white/5">
              {modelRows.map((row) => (
                <tr key={row.id}>
                  <td className="py-2.5 pr-3 font-medium text-slate-900 dark:text-white whitespace-nowrap">
                    {row.name}
                  </td>
                  <td className="py-2.5 px-2">
                    <input
                      type="text"
                      value={row.imagesTested}
                      placeholder="—"
                      onChange={(e) => updateModelRow(row.id, 'imagesTested', e.target.value)}
                      className="w-24 px-2 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-white/15 bg-slate-50 dark:bg-[#060714] text-slate-900 dark:text-slate-100 focus:outline-none focus:border-violet-400"
                    />
                  </td>
                  <td className="py-2.5 px-2">
                    <input
                      type="text"
                      value={row.originalSize}
                      placeholder="—"
                      onChange={(e) => updateModelRow(row.id, 'originalSize', e.target.value)}
                      className="w-28 px-2 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-white/15 bg-slate-50 dark:bg-[#060714] text-slate-900 dark:text-slate-100 focus:outline-none focus:border-violet-400"
                    />
                  </td>
                  <td className="py-2.5 px-2">
                    <input
                      type="text"
                      value={row.compressedSize}
                      placeholder="—"
                      onChange={(e) => updateModelRow(row.id, 'compressedSize', e.target.value)}
                      className="w-28 px-2 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-white/15 bg-slate-50 dark:bg-[#060714] text-slate-900 dark:text-slate-100 focus:outline-none focus:border-violet-400"
                    />
                  </td>
                  <td className="py-2.5 px-2">
                    <input
                      type="text"
                      value={row.reductionPct}
                      placeholder="—"
                      onChange={(e) => updateModelRow(row.id, 'reductionPct', e.target.value)}
                      className="w-20 px-2 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-white/15 bg-slate-50 dark:bg-[#060714] text-slate-900 dark:text-slate-100 focus:outline-none focus:border-violet-400"
                    />
                  </td>
                  <td className="py-2.5 px-2">
                    <input
                      type="text"
                      value={row.ratio}
                      placeholder="—"
                      onChange={(e) => updateModelRow(row.id, 'ratio', e.target.value)}
                      className="w-20 px-2 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-white/15 bg-slate-50 dark:bg-[#060714] text-slate-900 dark:text-slate-100 focus:outline-none focus:border-violet-400"
                    />
                  </td>
                  <td className="py-2.5 px-2">
                    <input
                      type="text"
                      value={row.maxDiff}
                      placeholder="—"
                      onChange={(e) => updateModelRow(row.id, 'maxDiff', e.target.value)}
                      className="w-16 px-2 py-1.5 text-xs font-mono tabular-nums rounded-lg border border-slate-200 dark:border-white/15 bg-slate-50 dark:bg-[#060714] text-slate-900 dark:text-slate-100 focus:outline-none focus:border-violet-400"
                    />
                  </td>
                  <td className="py-2.5 pl-2">
                    <select
                      value={row.modelIncluded}
                      onChange={(e) => updateModelRow(row.id, 'modelIncluded', e.target.value)}
                      className="px-2 py-1.5 text-xs rounded-lg border border-slate-200 dark:border-white/15 bg-slate-50 dark:bg-[#060714] text-slate-900 dark:text-slate-100 focus:outline-none focus:border-violet-400"
                    >
                      <option value="Oui">Oui</option>
                      <option value="Non">Non</option>
                      <option value="N/A">N/A</option>
                    </select>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="pt-2">
          {parsedReductionData.length === 0 ? (
            <div className="h-44 flex items-center justify-center rounded-xl border border-dashed border-slate-300 dark:border-white/15 text-sm text-slate-500 dark:text-slate-400 text-center px-6">
              Renseignez la colonne « Réduction (%) » pour tracer le graphique.
            </div>
          ) : (
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={parsedReductionData} margin={{ top: 10, right: 20, left: 0, bottom: 4 }}>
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
                    unit=" %"
                    width={52}
                  />
                  <Tooltip
                    cursor={{ fill: isDark ? 'rgba(167,139,250,0.08)' : 'rgba(15,23,42,0.04)' }}
                    contentStyle={tooltipStyle}
                    formatter={(v: unknown) => [`${Number(v).toFixed(2).replace('.', ',')} %`, 'Réduction']}
                  />
                  <Bar dataKey="reduction" radius={[8, 8, 0, 0]} maxBarSize={72}>
                    {parsedReductionData.map((entry, idx) => (
                      <Cell
                        key={entry.name}
                        fill={
                          isDark
                            ? ['#8B5CF6', '#2DD4BF', '#6366F1'][idx % 3]
                            : ['#6D28D9', '#0D9488', '#4F46E5'][idx % 3]
                        }
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
