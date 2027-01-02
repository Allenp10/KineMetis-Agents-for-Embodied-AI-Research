import { useEffect, useRef } from "react";
import { Export, fileUrl, Point, project, Recording } from "./data";

export type Path = {
  label: string;
  color: string;
  dash?: string;
  /** Position at step 0, 1, 2, … */
  points: Point[];
};

/** Camera image with paths drawn over it. The image is always a real recorded frame. */
export function Viewer({
  data,
  study,
  recording,
  frame,
  step,
  paths,
  close,
}: {
  data: Export;
  study: string;
  recording: Recording;
  frame: number;
  step: number;
  paths: Path[];
  close: boolean;
}) {
  const { size } = data.camera;
  const lines = paths.map((p) => ({
    ...p,
    at: p.points.map((q) => project(q, data.camera)),
  }));
  const all = lines.flatMap((l) => l.at);
  let [x, y, box] = [0, 0, size];
  if (close && all.length) {
    const xs = all.map((p) => p[0]),
      ys = all.map((p) => p[1]);
    const wide = Math.max(
      Math.max(...xs) - Math.min(...xs),
      Math.max(...ys) - Math.min(...ys),
    );
    box = Math.min(size, Math.max(size * 0.6, wide * 1.7));
    const place = (v: number[]) =>
      Math.min(
        size - box,
        Math.max(0, (Math.max(...v) + Math.min(...v)) / 2 - box / 2),
      );
    x = place(xs);
    y = place(ys);
  }
  const unit = box / 100;
  const draw = (p: number[][]) => p.map((q) => q.join(",")).join(" ");
  const column = frame % data.columns,
    row = Math.floor(frame / data.columns);
  return (
    <svg
      role="img"
      aria-label={
        "Camera image at frame " +
        frame +
        " with " +
        paths.map((p) => p.label.toLowerCase()).join(", ")
      }
      className="world-view"
      viewBox={[x, y, box, box].join(" ")}
    >
      <defs>
        <clipPath id="world-frame">
          <rect width={size} height={size} />
        </clipPath>
      </defs>
      <g clipPath="url(#world-frame)">
        <image
          href={fileUrl(recording.sheet, study)}
          x={-column * size}
          y={-row * size}
          width={data.columns * size}
          height={Math.ceil(recording.steps / data.columns) * size}
        />
      </g>
      {lines.map((l) => {
        const here = l.at[Math.min(step, l.at.length - 1)];
        if (!here) return null;
        return (
          <g key={l.label} fill="none" strokeLinecap="round">
            <polyline
              points={draw(l.at)}
              stroke="#0b0d13"
              strokeOpacity={0.55}
              strokeWidth={unit * 1.5}
              strokeLinejoin="round"
            />
            <polyline
              points={draw(l.at)}
              stroke={l.color}
              strokeWidth={unit * 0.7}
              strokeLinejoin="round"
              strokeDasharray={l.dash
                ?.split(" ")
                .map((n) => Number(n) * unit)
                .join(" ")}
            />
            <circle
              cx={here[0]}
              cy={here[1]}
              r={unit * 1.7}
              fill={l.color}
              stroke="#0b0d13"
              strokeWidth={unit * 0.6}
            />
          </g>
        );
      })}
    </svg>
  );
}

/** An 8 by 8 grid of colours summarising V-JEPA 2 patch features. */
export function PatchMap({
  colours,
  label,
}: {
  colours?: Uint8Array;
  label: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context || !colours || colours.length < 192) return;
    const image = context.createImageData(8, 8);
    for (let i = 0; i < 64; i++) {
      image.data.set(colours.subarray(i * 3, i * 3 + 3), i * 4);
      image.data[i * 4 + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  }, [colours]);
  return (
    <figure>
      {colours ? (
        <canvas
          ref={canvas}
          width={8}
          height={8}
          role="img"
          aria-label={label}
        />
      ) : (
        <div className="world-blank">Saved for recorded actions only</div>
      )}
      <figcaption>{label}</figcaption>
    </figure>
  );
}
