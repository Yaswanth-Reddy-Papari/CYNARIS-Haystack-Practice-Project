"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ThemeMeta } from "@/lib/themes";

export function useChartTooltipStyle(themeMeta: ThemeMeta) {
  return {
    backgroundColor: themeMeta.tooltipBg,
    border: `1px solid ${themeMeta.tooltipBorder}`,
    borderRadius: 12,
    color: themeMeta.tooltipText,
    fontSize: 12,
    backdropFilter: "blur(12px)",
    boxShadow: "0 10px 28px rgba(0, 0, 0, 0.28)",
  };
}

export interface SeriesConfig {
  key: string;
  label: string;
  colorIndex: 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7;
}

export function GroupedComparisonChart({
  data,
  xKey,
  series,
  themeMeta,
  domain = [0, 1],
  height = 290,
  animate = true,
}: {
  data: Record<string, string | number>[];
  xKey: string;
  series: SeriesConfig[];
  themeMeta: ThemeMeta;
  domain?: [number, number];
  height?: number;
  animate?: boolean;
}) {
  const tooltipStyle = useChartTooltipStyle(themeMeta);

  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 10, right: 12, left: -14, bottom: 8 }} barGap={5}>
          <CartesianGrid stroke={themeMeta.chartGrid} strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey={xKey}
            tick={{ fill: themeMeta.chartText, fontSize: 11 }}
            axisLine={{ stroke: themeMeta.chartGrid }}
            tickLine={false}
          />
          <YAxis
            domain={domain}
            tick={{ fill: themeMeta.chartText, fontSize: 11 }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "rgba(128,128,128,0.1)" }} />
          <Legend
            wrapperStyle={{ fontSize: 11, color: themeMeta.chartText, paddingTop: 10 }}
            iconType="circle"
            iconSize={8}
          />
          {series.map((s, idx) => (
            <Bar
              key={s.key}
              dataKey={s.key}
              name={s.label}
              fill={themeMeta.chartSeries[s.colorIndex]}
              radius={[6, 6, 0, 0]}
              maxBarSize={32}
              isAnimationActive={animate}
              animationDuration={620}
              animationBegin={idx * 70}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function LearningCurveChart({
  data,
  themeMeta,
  height = 280,
  animate = true,
}: {
  data: {
    n_train_queries: number;
    train_f1_mean: number;
    val_f1_mean: number;
    generalization_gap: number;
  }[];
  themeMeta: ThemeMeta;
  height?: number;
  animate?: boolean;
}) {
  const tooltipStyle = useChartTooltipStyle(themeMeta);

  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 16, left: -12, bottom: 10 }}>
          <CartesianGrid stroke={themeMeta.chartGrid} strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="n_train_queries"
            tick={{ fill: themeMeta.chartText, fontSize: 11 }}
            axisLine={{ stroke: themeMeta.chartGrid }}
            tickLine={false}
            label={{
              value: "Training Queries",
              position: "insideBottom",
              offset: -4,
              fill: themeMeta.chartText,
              fontSize: 11,
            }}
          />
          <YAxis
            domain={[0.55, 0.92]}
            tick={{ fill: themeMeta.chartText, fontSize: 11 }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip contentStyle={tooltipStyle} />
          <Legend
            wrapperStyle={{ fontSize: 11, color: themeMeta.chartText, paddingTop: 12 }}
            iconType="circle"
            iconSize={8}
          />
          <Line
            type="monotone"
            dataKey="train_f1_mean"
            name="Train F1"
            stroke={themeMeta.chartSeries[1]}
            strokeWidth={2.5}
            dot={{ r: 4.5, fill: themeMeta.chartSeries[1], strokeWidth: 0 }}
            activeDot={{ r: 7 }}
            isAnimationActive={animate}
            animationDuration={750}
          />
          <Line
            type="monotone"
            dataKey="val_f1_mean"
            name="Validation F1"
            stroke={themeMeta.chartSeries[2]}
            strokeWidth={2.5}
            strokeDasharray="6 3"
            dot={{ r: 4.5, fill: themeMeta.chartSeries[2], strokeWidth: 0 }}
            activeDot={{ r: 7 }}
            isAnimationActive={animate}
            animationDuration={850}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function HorizontalImportanceChart({
  data,
  dataKey,
  labelKey,
  seriesName,
  themeMeta,
  colorIndex = 2,
  height = 280,
  animate = true,
}: {
  data: Record<string, string | number>[];
  dataKey: string;
  labelKey: string;
  seriesName: string;
  themeMeta: ThemeMeta;
  colorIndex?: 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7;
  height?: number;
  animate?: boolean;
}) {
  const tooltipStyle = useChartTooltipStyle(themeMeta);

  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 18, left: 16, bottom: 4 }}>
          <CartesianGrid stroke={themeMeta.chartGrid} strokeDasharray="3 3" horizontal={false} />
          <XAxis
            type="number"
            tick={{ fill: themeMeta.chartText, fontSize: 10 }}
            axisLine={{ stroke: themeMeta.chartGrid }}
            tickLine={false}
          />
          <YAxis
            type="category"
            dataKey={labelKey}
            width={136}
            tick={{ fill: themeMeta.chartText, fontSize: 10 }}
            axisLine={false}
            tickLine={false}
          />
          <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "rgba(128,128,128,0.1)" }} />
          <Bar
            dataKey={dataKey}
            name={seriesName}
            fill={themeMeta.chartSeries[colorIndex]}
            radius={[0, 6, 6, 0]}
            maxBarSize={20}
            isAnimationActive={animate}
            animationDuration={650}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function ConfusionMatrixHeatmap({
  matrix,
  modelLabel,
  themeMeta,
}: {
  matrix: number[][];
  modelLabel: string;
  themeMeta: ThemeMeta;
}) {
  const tn = matrix[0]?.[0] ?? 0;
  const fp = matrix[0]?.[1] ?? 0;
  const fn = matrix[1]?.[0] ?? 0;
  const tp = matrix[1]?.[1] ?? 0;
  const total = Math.max(tn + fp + fn + tp, 1);

  // Distinct bright semantic confusion-matrix colors independent of site theme
  const tnColor = themeMeta.isLight ? "rgba(5, 150, 105, 0.22)" : "rgba(52, 211, 153, 0.24)";
  const tpColor = themeMeta.isLight ? "rgba(2, 132, 199, 0.26)" : "rgba(56, 189, 248, 0.28)";
  const fpColor = themeMeta.isLight ? "rgba(217, 119, 6, 0.20)" : "rgba(251, 191, 36, 0.22)";
  const fnColor = themeMeta.isLight ? "rgba(225, 29, 72, 0.20)" : "rgba(251, 113, 133, 0.24)";

  return (
    <div className="w-full max-w-sm">
      <div className="mb-3 flex items-baseline justify-between">
        <p className="text-sm font-semibold text-[var(--text-primary)]">{modelLabel}</p>
        <p className="font-mono text-[11px] text-[var(--text-muted)]">{total} pairs</p>
      </div>
      <div className="grid grid-cols-[64px_1fr_1fr] gap-2.5 items-center">
        <div />
        <p className="text-center font-mono text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
          Pred 0
        </p>
        <p className="text-center font-mono text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
          Pred 1
        </p>

        <p className="text-right pr-2 font-mono text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
          Actual 0
        </p>
        <div
          style={{ backgroundColor: tnColor }}
          className="rounded-xl border border-[var(--border-subtle)] py-4 text-center transition hover:scale-[1.03]"
        >
          <span className="block font-mono text-[10px] text-[var(--text-muted)]">TN</span>
          <span className="mt-0.5 block font-mono text-xl font-bold text-[var(--text-primary)]">
            {tn}
          </span>
        </div>
        <div
          style={{ backgroundColor: fpColor }}
          className="rounded-xl border border-[var(--border-subtle)] py-4 text-center transition hover:scale-[1.03]"
        >
          <span className="block font-mono text-[10px] text-[var(--text-muted)]">FP</span>
          <span className="mt-0.5 block font-mono text-xl font-bold text-[var(--text-primary)]">
            {fp}
          </span>
        </div>

        <p className="text-right pr-2 font-mono text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
          Actual 1
        </p>
        <div
          style={{ backgroundColor: fnColor }}
          className="rounded-xl border border-[var(--border-subtle)] py-4 text-center transition hover:scale-[1.03]"
        >
          <span className="block font-mono text-[10px] text-[var(--text-muted)]">FN</span>
          <span className="mt-0.5 block font-mono text-xl font-bold text-[var(--text-primary)]">
            {fn}
          </span>
        </div>
        <div
          style={{ backgroundColor: tpColor }}
          className="rounded-xl border border-[var(--border-subtle)] py-4 text-center transition hover:scale-[1.03]"
        >
          <span className="block font-mono text-[10px] text-[var(--text-muted)]">TP</span>
          <span className="mt-0.5 block font-mono text-xl font-bold text-[var(--text-primary)]">
            {tp}
          </span>
        </div>
      </div>
    </div>
  );
}
