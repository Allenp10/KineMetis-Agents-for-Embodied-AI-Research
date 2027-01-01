import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export type Series = {
  label: string;
  color: string;
  dash?: string;
  /** Millimetres at step 1, 2, … */
  values: number[];
};
const tick = { fontSize: 11, fill: "#969eb3" };

export function Key({ color, dash }: { color: string; dash?: string }) {
  return (
    <svg width="22" height="8" aria-hidden="true">
      <line
        x1="1"
        x2="21"
        y1="4"
        y2="4"
        stroke={color}
        strokeWidth="2"
        strokeDasharray={dash}
      />
    </svg>
  );
}

function Readout({ active, payload, label, series }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="world-tip">
      <em>
        {label} {label === 1 ? "step" : "steps"} ahead
      </em>
      {series.map((s: Series, i: number) =>
        s.values[label - 1] === undefined ? null : (
          <div key={i}>
            <Key color={s.color} dash={s.dash} />
            <strong>{s.values[label - 1].toFixed(1)} mm</strong>
            <span>{s.label}</span>
          </div>
        ),
      )}
    </div>
  );
}

export function StepChart({
  series,
  step,
  name,
}: {
  series: Series[];
  step: number;
  name: string;
}) {
  const length = Math.max(...series.map((s) => s.values.length));
  const rows = Array.from({ length }, (_, i) => ({
    step: i + 1,
    ...Object.fromEntries(series.map((s, k) => ["s" + k, s.values[i]])),
  }));
  const top = Math.max(1, ...series.flatMap((s) => s.values));
  const gap = [0.5, 1, 2, 5, 10, 20, 50, 100].find((g) => top / g <= 5) || 200;
  const scale = Array.from(
    { length: Math.ceil(top / gap) + 1 },
    (_, i) => i * gap,
  );
  const shown = rows.filter((r) => [1, 5, 10, 15, 20, 25].includes(r.step));
  return (
    <>
      <div className="world-legend">
        {series.map((s) => (
          <span key={s.label}>
            <Key color={s.color} dash={s.dash} />
            {s.label}
          </span>
        ))}
      </div>
      <div role="img" aria-label={name} style={{ height: 230 }}>
        <ResponsiveContainer>
          <LineChart
            data={rows}
            margin={{ top: 10, right: 12, bottom: 18, left: 0 }}
          >
            <CartesianGrid vertical={false} stroke="#262a36" />
            <XAxis
              dataKey="step"
              type="number"
              domain={[1, Math.max(2, length)]}
              ticks={[1, 5, 10, 15, 20, 25].filter((t) => t <= length)}
              tickLine={false}
              axisLine={false}
              tick={tick}
              label={{
                value: "Steps ahead",
                position: "insideBottom",
                offset: -12,
                ...tick,
              }}
            />
            <YAxis
              width={58}
              tickLine={false}
              axisLine={false}
              tick={tick}
              unit=" mm"
              ticks={scale}
              domain={[0, scale[scale.length - 1]]}
            />
            <Tooltip
              content={<Readout series={series} />}
              cursor={{ stroke: "#5b6278" }}
              isAnimationActive={false}
            />
            {step > 0 && <ReferenceLine x={step} stroke="#5b6278" />}
            {series.map((s, k) => (
              <Line
                key={s.label}
                dataKey={"s" + k}
                stroke={s.color}
                strokeWidth={2}
                strokeDasharray={s.dash}
                dot={length < 3}
                activeDot={{ r: 4, stroke: "#13161f", strokeWidth: 2 }}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
      <details>
        <summary>Show as a table</summary>
        <div className="world-scroll">
          <table className="measure world-table">
            <thead>
              <tr>
                <th>Steps ahead</th>
                {series.map((s) => (
                  <th key={s.label}>{s.label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {shown.map((r) => (
                <tr key={r.step}>
                  <td>{r.step}</td>
                  {series.map((s) => (
                    <td key={s.label}>
                      {s.values[r.step - 1]?.toFixed(1) ?? "–"} mm
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </>
  );
}
