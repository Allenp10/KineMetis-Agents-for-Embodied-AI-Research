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
  /** What each model's position reader sees on the true frames. */
  readers: number[][][];
  gripper: number[];
  sheet: FileInfo;
  paths: FileInfo;
  maps: FileInfo;
};
export type Version = "candidate" | "baseline";
/** A lead above zero favors the candidate. */
export type Result = {
  windows: number;
  candidate_mm: number[];
  baseline_mm: number[];
  mean_lead_mm: number;
  interval_over_recordings: number[];
  stays_still_mm: number;
  reader_mm: Record<Version, number>;
  arm?: { windows: number; candidate_mm: number[]; baseline_mm: number[] };
};
export type Model = {
  id: Version;
  label: string;
  /** Finishes a sentence about the model, such as "trained on real actions". */
  words: string;
  encoder: string;
  history: number;
  updates?: number;
  recordings: number;
};
export type Export = {
  synthetic: boolean;
  task: string;
  benchmark: string;
  encoders: Record<string, string>;
  compare: "actions" | "encoder" | "history" | "updates" | "recordings";
  /** Steps ahead of the main measure. */
  main: number;
  seen_maps: number;
  split: string;
  rate_hz: number;
  horizon: number;
  columns: number;
  models: Model[];
  actions: Option[];
  seeds: number[];
  camera: {
    position: number[];
    rotation: number[][];
    fovy: number;
    size: number;
  };
  recordings: Recording[];
  results: Record<string, Result>;
  better?: Version;
  recomputed: boolean;
  hashes: Record<string, string>;
};
/** One way to run the forecast. The recording and moment are shared. */
export type Setup = { model: Version; action: string; seed: number };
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

const place = (e: Export, s: Setup) =>
  e.models.findIndex((o) => o.id === s.model);
/** What the model's own position reader sees on a true frame. */
export const reading = (e: Export, r: Recording, s: Setup, frame: number) =>
  r.readers[place(e, s)][frame];

/** Predicted positions for steps 1, 2, … up to the end of the recording. */
export function forecast(
  e: Export,
  r: Recording,
  paths: Int16Array,
  s: Setup,
  start: number,
  track: Track,
): Point[] {
  const m = place(e, s),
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

/** Patch colours of a true frame. Older files hold them once for both models. */
export function seenMap(
  e: Export,
  r: Recording,
  maps: Uint8Array,
  s: Setup,
  frame: number,
) {
  const block = e.seen_maps > 1 ? place(e, s) : 0;
  const at = (block * r.steps + frame) * CELLS;
  return maps.subarray(at, at + CELLS);
}
/** Predicted patch colours. Saved for recorded actions only. */
export function predictedMap(
  e: Export,
  r: Recording,
  maps: Uint8Array,
  s: Setup,
  start: number,
  step: number,
) {
  const k = e.seeds.indexOf(s.seed);
  const row =
    (place(e, s) * e.seeds.length + k) * r.starts + (start - r.first_start);
  const at = (e.seen_maps * r.steps + row * e.horizon + step - 1) * CELLS;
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
