import { useState } from 'react';
import { Check, Copy, Download, X } from 'lucide-react';
import {
  STREAMLIT_APP_PY,
  STREAMLIT_CONFIG_TOML,
  STREAMLIT_REQUIREMENTS,
} from '../data/streamlitTemplate';

interface StreamlitExportModalProps {
  open: boolean;
  onClose: () => void;
}

type ExportTab = 'app' | 'req' | 'cfg';

export function StreamlitExportModal({ open, onClose }: StreamlitExportModalProps) {
  const [tab, setTab] = useState<ExportTab>('app');
  const [copied, setCopied] = useState(false);

  if (!open) return null;

  const content =
    tab === 'app'
      ? STREAMLIT_APP_PY
      : tab === 'req'
        ? STREAMLIT_REQUIREMENTS
        : STREAMLIT_CONFIG_TOML;

  const filename =
    tab === 'app' ? 'app.py' : tab === 'req' ? 'requirements.txt' : 'config.toml';

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleDownload = (text: string, name: string) => {
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = name;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="streamlit-export-title"
      onClick={onClose}
    >
      <div
        className="w-full max-w-4xl max-h-[88vh] bg-white dark:bg-[#101224] border border-slate-200 dark:border-violet-400/20 rounded-2xl flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-200 dark:border-violet-400/15">
          <div>
            <h2
              id="streamlit-export-title"
              className="text-base font-semibold text-slate-900 dark:text-white"
            >
              Fichiers Streamlit pour votre dépôt GitHub
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 font-mono mt-0.5">
              streamlit run app.py · Placez les images 3D dans assets/
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Fermer"
            className="p-2 rounded-lg text-slate-500 hover:text-slate-900 dark:hover:text-white hover:bg-slate-100 dark:hover:bg-white/5 cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 px-6 py-3 bg-slate-50 dark:bg-[#0D0E20] border-b border-slate-200 dark:border-violet-400/15">
          <div className="inline-flex items-center gap-1 p-1 bg-slate-200/70 dark:bg-[#171936] rounded-lg">
            {([
              { id: 'app', label: 'app.py' },
              { id: 'req', label: 'requirements.txt' },
              { id: 'cfg', label: '.streamlit/config.toml' },
            ] as const).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`px-3 py-1 text-xs font-mono font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                  tab === item.id
                    ? 'bg-white dark:bg-violet-600 text-slate-900 dark:text-white shadow-sm'
                    : 'text-slate-600 dark:text-slate-400'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-300 dark:border-violet-400/25 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/5 cursor-pointer"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-teal-500" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'Copié' : 'Copier'}
            </button>
            <button
              type="button"
              onClick={() => handleDownload(content, filename)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold rounded-lg bg-violet-600 hover:bg-violet-700 dark:bg-violet-500 dark:hover:bg-violet-400 text-white cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Télécharger {filename}
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-auto bg-[#070814] text-slate-100 p-6">
          <pre className="text-xs font-mono leading-relaxed whitespace-pre">
            <code>{content}</code>
          </pre>
        </div>
      </div>
    </div>
  );
}
