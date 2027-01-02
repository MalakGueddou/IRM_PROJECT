interface TooltipPayloadItem {
  name?: string;
  value?: number | string;
  color?: string;
  payload?: {
    barColor?: string;
    textColor?: string;
    [key: string]: unknown;
  };
}

interface ChartTooltipProps {
  active?: boolean;
  payload?: TooltipPayloadItem[];
  label?: string | number;
  isDark: boolean;
  labelFormatter?: (label: string | number) => string;
  valueFormatter?: (value: number, name?: string) => [string, string];
}

export function ChartTooltip({
  active,
  payload,
  label,
  isDark,
  labelFormatter,
  valueFormatter,
}: ChartTooltipProps) {
  if (!active || !payload || payload.length === 0) return null;

  const formattedLabel =
    label !== undefined && label !== null
      ? labelFormatter
        ? labelFormatter(label)
        : String(label)
      : '';

  return (
    <div
      className={`rounded-xl border px-3 py-2 text-xs shadow-lg backdrop-blur-md ${
        isDark
          ? 'bg-[#0B0D20]/95 border-violet-300/25 text-slate-100'
          : 'bg-white/95 border-slate-300 text-slate-900'
      }`}
    >
      {formattedLabel && (
        <div
          className={`mb-1 font-medium ${
            isDark ? 'text-slate-100' : 'text-slate-900'
          }`}
        >
          {formattedLabel}
        </div>
      )}
      <div className="space-y-0.5">
        {payload.map((entry, idx) => {
          const rawVal = typeof entry.value === 'number' ? entry.value : Number(entry.value);
          const [displayValue, displayName] = valueFormatter
            ? valueFormatter(rawVal, entry.name)
            : [String(entry.value ?? ''), String(entry.name ?? '')];

          const rawColor =
            entry.payload?.textColor ||
            entry.payload?.barColor ||
            (entry.color &&
            entry.color !== '#000' &&
            entry.color !== '#000000' &&
            entry.color !== '#808080'
              ? entry.color
              : undefined) ||
            (isDark ? '#C4B5FD' : '#6D28D9');

          return (
            <div
              key={`${entry.name ?? 'item'}-${idx}`}
              className="flex items-center gap-2 font-mono tabular-nums font-semibold"
              style={{ color: rawColor }}
            >
              <span
                className="inline-block w-2 h-2 rounded-full shrink-0"
                style={{ backgroundColor: entry.payload?.barColor || rawColor }}
              />
              <span>
                {displayName ? `${displayName} : ` : ''}
                {displayValue}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
