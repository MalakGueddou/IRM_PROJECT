import { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  LineChart,
  Menu,
  Moon,
  Sun,
  X,
} from 'lucide-react';
import { BRAIN_ASSETS, StudioTab } from './data/projectData';
import { StudioSection } from './components/StudioSection';
import { ResultsSection } from './components/ResultsSection';
import { EvaluationSection } from './components/EvaluationSection';
import {
  CompressionRunResult,
  LiveBenchmarkRow,
  runFairImageBenchmarks,
  SessionHistoryItem,
} from './utils/mriProcessing';

const NAV_TABS: { id: StudioTab; label: string; icon: typeof Activity }[] = [
  { id: 'studio', label: 'Studio', icon: Activity },
  { id: 'results', label: 'Résultats', icon: LineChart },
  { id: 'evaluation', label: 'Évaluation', icon: BarChart3 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<StudioTab>('studio');
  const [isDark, setIsDark] = useState<boolean>(true);
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);
  const [sessionHistory, setSessionHistory] = useState<SessionHistoryItem[]>([]);
  const [latestFileName, setLatestFileName] = useState<string | null>(null);
  const [liveBenchmarks, setLiveBenchmarks] = useState<Record<
    LiveBenchmarkRow['id'],
    LiveBenchmarkRow
  > | null>(null);

  const handleStudioResult = (res: CompressionRunResult, fileName: string) => {
    setLatestFileName(fileName);
    runFairImageBenchmarks(res)
      .then((benches) => setLiveBenchmarks(benches))
      .catch(() => {
        // keep previous benchmarks if browser API unavailable
      });
  };

  useEffect(() => {
    const root = document.documentElement;
    if (isDark) {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
  }, [isDark]);

  const handleNavigate = (tab: StudioTab) => {
    setActiveTab(tab);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const renderSidebar = () => (
    <div className="flex flex-col h-full justify-between p-5 gap-6">
      <div className="space-y-6">
        {/* Refined 3D Brain Emblem & Brand */}
        <div className="flex flex-col items-center text-center gap-3.5 pb-5 border-b border-slate-200 dark:border-white/10 relative">
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Fermer le menu"
            className="lg:hidden absolute top-0 right-0 p-1.5 rounded-lg text-slate-500 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/10 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>

          <button
            type="button"
            onClick={() => handleNavigate('studio')}
            className="group flex flex-col items-center gap-3 cursor-pointer"
          >
            <div className="relative w-28 h-28 rounded-full overflow-hidden bg-[#060612] ring-1 ring-slate-200 dark:ring-violet-300/25 shadow-[0_14px_34px_-12px_rgba(124,58,237,0.55)]">
              <img
                src={BRAIN_ASSETS.emblem3d}
                alt="Représentation 3D d'un cerveau humain"
                referrerPolicy="no-referrer"
                className="w-full h-full object-cover scale-108 transition-transform duration-500 group-hover:scale-114"
              />
            </div>
            <div className="font-display text-[17px] font-medium leading-snug tracking-tight text-slate-900 dark:text-white">
              Brain MRI Compression Studio
            </div>
          </button>
        </div>

        {/* Clean 3-Item Navigation */}
        <nav aria-label="Navigation principale" className="space-y-1.5">
          {NAV_TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => handleNavigate(tab.id)}
                className={`w-full flex items-center gap-3 px-4 py-2.5 rounded-xl text-sm font-medium transition-all cursor-pointer whitespace-nowrap border ${
                  isActive
                    ? 'bg-slate-900 text-white border-slate-900 dark:bg-violet-500/20 dark:text-white dark:border-violet-400/35'
                    : 'border-transparent text-slate-600 dark:text-slate-400 hover:bg-slate-100 dark:hover:bg-white/[0.06] hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                <Icon
                  className={`w-4 h-4 shrink-0 stroke-[1.7] ${
                    isActive
                      ? 'text-white dark:text-violet-300'
                      : 'text-slate-400 dark:text-slate-500'
                  }`}
                />
                {tab.label}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom Theme Control */}
      <div className="pt-4 border-t border-slate-200 dark:border-white/10">
        <button
          type="button"
          onClick={() => setIsDark((d) => !d)}
          className="w-full inline-flex items-center justify-between px-3.5 py-2.5 rounded-xl border border-slate-200 dark:border-white/12 bg-slate-50 dark:bg-white/[0.04] text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.08] transition-colors cursor-pointer"
        >
          <span>{isDark ? 'Mode clair' : 'Mode sombre'}</span>
          {isDark ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
        </button>
      </div>
    </div>
  );

  return (
    <div className="relative min-h-screen flex flex-col bg-[#F4F5FB] dark:bg-[#070818] text-slate-900 dark:text-[#F1F5F9] transition-colors duration-300 overflow-x-clip">
      {/* Rich Atmospheric 3D Neural Ribbon Backdrop */}
      <div aria-hidden="true" className="pointer-events-none fixed inset-0 z-0 overflow-hidden">
        <img
          src={BRAIN_ASSETS.backdrop3d}
          alt=""
          referrerPolicy="no-referrer"
          className="w-full h-full object-cover opacity-10 dark:opacity-90 transition-opacity duration-500"
        />
        <div className="absolute -top-32 -left-24 w-[560px] h-[560px] rounded-full bg-violet-600/12 dark:bg-violet-600/26 blur-[120px] animate-ambient-drift" />
        <div className="absolute -bottom-32 right-0 w-[580px] h-[580px] rounded-full bg-teal-400/12 dark:bg-teal-400/22 blur-[130px] animate-ambient-drift [animation-delay:4s]" />
        <div className="absolute inset-0 bg-gradient-to-br from-[#F4F5FB]/85 via-[#ECEFFC]/75 to-[#E8F4F6]/85 dark:from-[#070818]/50 dark:via-[#070818]/34 dark:to-[#060916]/58" />
      </div>

      {/* Mobile Header */}
      <header className="lg:hidden sticky top-0 z-30 h-14 px-4 flex items-center justify-between border-b border-slate-200 dark:border-white/10 bg-white/90 dark:bg-[#0A0C1E]/88 backdrop-blur-md">
        <button
          type="button"
          onClick={() => handleNavigate('studio')}
          className="font-display text-base font-semibold text-slate-900 dark:text-white truncate cursor-pointer"
        >
          Brain MRI Compression Studio
        </button>
        <button
          type="button"
          onClick={() => setMobileMenuOpen(true)}
          aria-label="Ouvrir le menu"
          className="p-2 rounded-lg text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/10 cursor-pointer shrink-0"
        >
          <Menu className="w-5 h-5" />
        </button>
      </header>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div
          className="lg:hidden fixed inset-0 z-40 bg-slate-950/70 backdrop-blur-xs"
          onClick={() => setMobileMenuOpen(false)}
        >
          <aside
            className="w-72 max-w-[85vw] h-full bg-white dark:bg-[#0A0C1E]/95 border-r border-slate-200 dark:border-white/10 overflow-y-auto"
            onClick={(e) => e.stopPropagation()}
          >
            {renderSidebar()}
          </aside>
        </div>
      )}

      {/* Desktop Fixed Full-Height Glass Sidebar */}
      <aside className="hidden lg:flex lg:flex-col fixed inset-y-0 left-0 z-20 w-[268px] h-dvh bg-white/92 dark:bg-[#090B1C]/80 backdrop-blur-2xl border-r border-slate-200 dark:border-white/10 overflow-y-auto">
        {renderSidebar()}
      </aside>

      {/* Main Workspace */}
      <div className="relative z-10 flex-1 min-w-0 flex flex-col lg:pl-[268px]">
        <main className="flex-1 w-full max-w-[1140px] mx-auto px-4 sm:px-8 lg:px-10 py-8 lg:py-10">
          <div className={activeTab === 'studio' ? '' : 'hidden'}>
            <StudioSection
              isDark={isDark}
              history={sessionHistory}
              onHistoryChange={setSessionHistory}
              onResultComputed={handleStudioResult}
            />
          </div>
          {activeTab === 'results' && (
            <ResultsSection
              isDark={isDark}
              sessionHistory={sessionHistory}
              latestFileName={latestFileName}
              liveBenchmarks={liveBenchmarks}
            />
          )}
          {activeTab === 'evaluation' && (
            <EvaluationSection
              isDark={isDark}
              latestFileName={latestFileName}
              liveBenchmarks={liveBenchmarks}
            />
          )}
        </main>
      </div>
    </div>
  );
}
