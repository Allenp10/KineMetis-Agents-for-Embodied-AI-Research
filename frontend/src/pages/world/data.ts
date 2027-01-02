import { useEffect, useRef, useState } from "react";
import { api, Obj } from "../../lib";

export type FileInfo = { name: string; bytes: number; sha256: string };
export type Option = { id: string; label: string };
export type Recording = {
  name: string;
  steps: number;
  first_start: number;
  starts: number;
  pickup: number;
  positions: number[][];
  reader: number[][];
  gripper: number[];
  sheet: FileInfo;
  paths: FileInfo;
  maps: FileInfo;
};
export type Result = {
  windows: number;
  real_mm: number[];
  shuffled_mm: number[];
  mean_difference_mm: number;
  interval_over_demonstrations: number[];
  stays_still_mm: number[];
  reader_on_true_future_mm: number[];
  arm?: { windows: number; real_mm: number[]; shuffled_mm: number[] };
};
export type Export = {
  synthetic: boolean;
  task: string;
  benchmark: string;
  encoder: string;
  split: string;
  rate_hz: number;
  horizon: number;
  columns: number;
  models: Option[];
  actions: Option[];
  seeds: number[];
  camera: {
    position: number[];
    rotation: number[][];
    fovy: number;
    size: number;
  };
  training_recordings: number;
  recordings: Recording[];
  results: Record<string, Result>;
  uses_actions: boolean;
  recomputed: boolean;
  hashes: Record<string, string>;
};
/** One way to run the forecast. The recording and moment are shared. */
export type Setup = { model: string; action: string; seed: number };
/** Millimetres. Arm is columns 0 to 2, bowl is 3 to 5. */
export type Point = [number, number, number];
export type Track = "bowl" | "arm";

const EMPTY = -32768;
const CELLS = 64 * 3;
/** Empty for the saved result, or the ID of the study that made the forecasts. */
const from = (study: string) => study && "?study=" + encodeURIComponent(study);
export const fileUrl = (f: FileInfo, study: string) =>
  "/api/world-model/files/" + encodeURIComponent(f.name) + from(study);
export const isRecorded = (s: Setup) => s.action === "recorded";
export const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

export function point(row: ArrayLike<number>, track: Track, offset = 0): Point {
  const c = offset + (track === "bowl" ? 3 : 0);
  return [row[c] / 10, row[c + 1] / 10, row[c + 2] / 10];
}
export const distance = (a: Point, b: Point) =>
  Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
/** Same measure as the reported results: root mean square over x, y and z. */
export const axisError = (a: Point, b: Point) => distance(a, b) / Math.sqrt(3);

/** Pixel position of a point on the upright camera image. */
export function project(p: Point, camera: Export["camera"]): [number, number] {
  const d = p.map((v, i) => v / 1000 - camera.position[i]);
  const [x, y, z] = [0, 1, 2].map((k) =>
    d.reduce((t, v, i) => t + v * camera.rotation[i][k], 0),
  );
  const half = camera.size / 2;
  const focal = half / Math.tan((camera.fovy * Math.PI) / 360);
  return [half - (focal * x) / z, half + (focal * y) / z];
}

/** Predicted positions for steps 1, 2, … up to the end of the recording. */
export function forecast(
  e: Export,
  r: Recording,
  paths: Int16Array,
  s: Setup,
  start: number,
  track: Track,
): Point[] {
  const m = e.models.findIndex((o) => o.id === s.model),
    a = e.actions.findIndex((o) => o.id === s.action),
    k = e.seeds.indexOf(s.seed);
  const row =
    ((m * e.seeds.length + k) * e.actions.length + a) * r.starts +
    (start - r.first_start);
  const made: Point[] = [];
  for (let step = 0; step < e.horizon; step++) {
    const at = (row * e.horizon + step) * 6;
    if (paths[at] === EMPTY) break;
    made.push(point(paths, track, at));
  }
  return made;
}

export const seenMap = (maps: Uint8Array, frame: number) =>
  maps.subarray(frame * CELLS, (frame + 1) * CELLS);
/** Predicted patch colours. Saved for recorded actions only. */
export function predictedMap(
  e: Export,
  r: Recording,
  maps: Uint8Array,
  s: Setup,
  start: number,
  step: number,
) {
  const m = e.models.findIndex((o) => o.id === s.model),
    k = e.seeds.indexOf(s.seed);
  const row = (m * e.seeds.length + k) * r.starts + (start - r.first_start);
  const at = (r.steps + row * e.horizon + step - 1) * CELLS;
  return maps.subarray(at, at + CELLS);
}

export function useExport(study: string) {
  const [state, set] = useState<{
    loading: boolean;
    data?: Export;
    sha?: string;
    problem?: string;
  }>({ loading: true });
  useEffect(() => {
    let current = true;
    set({ loading: true });
    api("world-model" + from(study))
      .then((d: Obj) => {
        if (current)
          set({
            loading: false,
            data: d.export || undefined,
            sha: d.sha256 || undefined,
          });
      })
      .catch((e: Error) => {
        if (current)
          set({
            loading: false,
            problem:
              e.message === "Not Found"
                ? "The running controller is older than this page. Restart KineMetis, then refresh."
                : e.message,
          });
      });
    return () => {
      current = false;
    };
  }, [study]);
  return state;
}

type Loaded = { name: string; paths: Int16Array; maps: Uint8Array };
/** Loads one recording's forecasts and keeps the previous one on screen meanwhile. */
export function useForecasts(r: Recording | undefined, study: string) {
  const kept = useRef(new Map<string, Loaded>());
  const [loaded, set] = useState<Loaded>();
  const [problem, fail] = useState("");
  useEffect(() => {
    if (!r) return;
    let current = true;
    fail("");
    async function get(f: FileInfo) {
      const response = await fetch(fileUrl(f, study));
      if (!response.ok)
        throw Error(
          (await response.json().catch(() => ({}))).detail ||
            "Saved forecasts cannot be read.",
        );
      return response.arrayBuffer();
    }
    async function load(r: Recording) {
      let found = kept.current.get(r.name);
      if (!found) {
        const [paths, maps] = await Promise.all([get(r.paths), get(r.maps)]);
        found = {
          name: r.name,
          paths: new Int16Array(paths),
          maps: new Uint8Array(maps),
        };
        kept.current.set(r.name, found);
      }
      if (current) set(found);
    }
    load(r).catch((e: Error) => {
      if (current) fail(e.message);
    });
    return () => {
      current = false;
    };
  }, [r, study]);
  return { loaded, problem };
}
