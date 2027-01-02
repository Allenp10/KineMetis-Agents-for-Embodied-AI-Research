import { Obj, running, sum } from "../../lib";
import { PHASES } from "./AgentReview";

export const day = (t: number) =>
  new Date(t * 1000).toLocaleString([], {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
export function time(seconds: number) {
  if (seconds < 60) return `${Math.max(1, Math.round(seconds))} s`;
  const m = Math.round(seconds / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}
export const paused = (t: Obj) =>
  ["PAUSED", "BUDGET_EXCEEDED"].includes(t.state);
/** Only one study or campaign can be open at a time. */
export const open = (t?: Obj) => !!t && (running(t) || paused(t));

const PLANNING: Obj = {
  Propose: "Engineer is planning",
  Question: "Supervisor is questioning the plan",
  Answer: "Engineer is answering",
  Approve: "Supervisor is deciding on the plan",
  Run: "Running",
};
/** What a running study is doing. */
export const phase = (t: Obj) =>
  PLANNING[t.research.phase] || PHASES[t.research.phase] || "Working";

export function Progress({ r }: { r: Obj }) {
  const jobs: Obj[] = r.jobs;
  const finished = jobs.filter((j) => j.status === "done");
  const job = jobs.find((j) => j.status !== "done");
  const step = job?.progress?.step ?? job?.checkpoint?.step;
  const steps = job?.progress?.steps ?? (job?.checkpoint ? job.steps || 0 : 0);
  const part = job && steps ? job.estimate * Math.min(1, step / steps) : 0;
  const all = sum(jobs, "estimate"),
    done = sum(finished, "estimate") + part;
  return (
    <div className="world-progress">
      <progress max={all} value={done} aria-label="Study progress" />
      <p>
        {job ? job.label : "All jobs finished"}
        {job && steps > 0 && (
          <>
            {" · "}
            {step.toLocaleString()} of {steps.toLocaleString()}
            {job.stage === "train" ? " updates" : " models"}
          </>
        )}
        {job?.progress?.gpu_c && ` · GPU at ${job.progress.gpu_c} °C, cooling`}
      </p>
      {r.waiting && <p>{r.waiting}. It starts by itself.</p>}
      <p>
        <em>
          {finished.length} of {jobs.length} jobs done. About {time(all - done)}{" "}
          left.
        </em>
      </p>
    </div>
  );
}
