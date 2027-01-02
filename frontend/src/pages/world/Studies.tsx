import { FormEvent, useEffect, useState } from "react";
import { FlaskConical, Pause, Play, X } from "lucide-react";
import { api, Obj, running, sum, useApp } from "../../lib";
import { ExportStudy } from "../controls";
import { Exchange, PHASES, Statement } from "./AgentReview";

type Option = {
  id: string;
  label: string;
  synthetic: boolean;
  gpu: boolean;
  updates: number;
  fixed_seconds: number;
  seconds_per_update: number;
};

const PLANNING: Obj = {
  Propose: "Engineer is planning",
  Question: "Supervisor is questioning the plan",
  Answer: "Engineer is answering",
  Approve: "Supervisor is deciding on the plan",
  Run: "Running",
};
const day = (t: number) =>
  new Date(t * 1000).toLocaleString([], {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
function time(seconds: number) {
  if (seconds < 60) return `${Math.max(1, Math.round(seconds))} s`;
  const m = Math.round(seconds / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

/** Studies that the app ran by itself, newest first. */
export function useStudies(): Obj[] {
  const { tasks } = useApp();
  return tasks
    .filter((t: Obj) => t.research?.study === "world_study")
    .sort((a: Obj, b: Obj) => b.created - a.created);
}

function outcome(t: Obj) {
  const r = t.research;
  if (t.state === "COMPLETED")
    return r.verified.outcome === "Improved"
      ? "Improvement confirmed"
      : "No clear improvement";
  if (t.state === "PAUSED") return "Paused";
  if (t.state === "CANCELLED") return "Cancelled";
  if (!running(t)) return "Stopped, no finding";
  return PLANNING[r.phase] || PHASES[r.phase] || "Working";
}

function Progress({ r }: { r: Obj }) {
  const jobs: Obj[] = r.jobs;
  const finished = jobs.filter((j) => j.status === "done");
  const job = jobs.find((j) => j.status !== "done");
  const step = job?.progress?.step ?? job?.checkpoint?.step;
  const steps =
    job?.progress?.steps ?? (job?.checkpoint ? r.config.updates : 0);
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

function Plan({ p }: { p: Obj }) {
  return (
    <ol className="world-exchange">
      {p.proposal && (
        <Statement who="Engineer" did="plan">
          <p>{p.proposal.summary}</p>
          <p>{p.proposal.hypothesis}</p>
        </Statement>
      )}
      {p.question && (
        <Statement who="Supervisor" did="question">
          <p>{p.question.summary}</p>
        </Statement>
      )}
      {p.answer && (
        <Statement who="Engineer" did="answer">
          <p>{p.answer.summary}</p>
        </Statement>
      )}
      {p.approval && (
        <Statement who="Supervisor" did="decision">
          <p>{p.approval.summary}</p>
        </Statement>
      )}
    </ol>
  );
}

function Jobs({ jobs }: { jobs: Obj[] }) {
  return (
    <div className="world-scroll">
      <table className="measure world-table world-jobs">
        <thead>
          <tr>
            <th>Job</th>
            <th>Time</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {jobs.map((j) => (
            <tr key={j.id}>
              <td>{j.label}</td>
              <td>{j.seconds ? time(j.seconds) : "–"}</td>
              <td>
                {j.status.charAt(0).toUpperCase() + j.status.slice(1)}
                {j.attempts > 1 && `, started ${j.attempts} times`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Study({
  t,
  shown,
  show,
}: {
  t: Obj;
  shown: string;
  show: (id: string) => void;
}) {
  const { act } = useApp();
  const r = t.research,
    active = running(t);
  const command = (k: string) => act("tasks/" + t.id + "/" + k);
  const stopped = ["WAITING_FOR_HUMAN", "FAILED"].includes(t.state);
  return (
    <>
      {t.state === "COMPLETED" && <p>{r.finding}</p>}
      {t.state === "COMPLETED" && r.verified.synthetic && (
        <p>
          <em>
            This data is made up, so the finding only shows that the app works.
          </em>
        </p>
      )}
      {stopped && (
        <p className="bad" role="alert">
          {t.gate || "The study failed. Start a new one."}
        </p>
      )}
      {t.state === "PAUSED" && <p role="status">{t.gate || "Paused."}</p>}
      {r.jobs.length > 0 && (active || t.state === "PAUSED") && (
        <Progress r={r} />
      )}
      <div className="actions">
        {t.state === "COMPLETED" && (
          <>
            <button disabled={shown === t.id} onClick={() => show(t.id)}>
              {shown === t.id ? "Shown below" : "Show its forecasts"}
            </button>
            <ExportStudy id={t.id} />
          </>
        )}
        {active && (
          <button onClick={() => command("pause")}>
            <Pause size={15} />
            Pause
          </button>
        )}
        {t.state === "PAUSED" && (
          <button className="primary" onClick={() => command("resume")}>
            <Play size={15} />
            Resume
          </button>
        )}
        {(active || t.state === "PAUSED") && (
          <button
            onClick={() => {
              if (confirm("Cancel this study? It cannot be continued."))
                command("cancel");
            }}
          >
            <X size={15} />
            Cancel
          </button>
        )}
      </div>
      {r.plan.proposal && (
        <details>
          <summary>What the agents said</summary>
          <p>
            <em>
              Scripted agents. They follow fixed rules, and no AI model made
              these decisions.
            </em>
          </p>
          <Plan p={r.plan} />
          <Exchange r={r} />
        </details>
      )}
      {r.jobs.length > 0 && (
        <details>
          <summary>Jobs and time</summary>
          <Jobs jobs={r.jobs} />
        </details>
      )}
    </>
  );
}

// A hot GPU needs longer breaks. The slowest run so far took a third longer than the estimate.
const suggested = (o: Option) =>
  Math.ceil((o.fixed_seconds + o.seconds_per_update * o.updates) / 450) * 10;

function NewStudy({ options }: { options: Option[] }) {
  const { act, error } = useApp();
  const [id, choose] = useState(options[0].id),
    [updates, train] = useState(options[0].updates),
    [limit, allow] = useState(suggested(options[0])),
    [agreed, agree] = useState(false),
    [busy, setBusy] = useState(false);
  const option = options.find((o) => o.id === id) || options[0];
  const need = option.fixed_seconds + option.seconds_per_update * updates;

  async function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const typed = String(new FormData(event.currentTarget).get("seeds"));
    const seeds = typed.split(/[\s,]+/).filter(Boolean);
    if (!seeds.every((s) => /^\d{1,4}$/.test(s)))
      return error("Write three whole numbers as seeds, for example 0, 1, 2.");
    setBusy(true);
    await act("world-model/studies", {
      data: id,
      seeds: seeds.map(Number),
      updates,
      gpu_minutes: option.gpu ? limit : 0,
      allow_gpu: option.gpu && agreed,
    });
    setBusy(false);
    agree(false);
  }

  return (
    <form className="world-form" onSubmit={start}>
      <label>
        Recordings
        <select
          aria-label="Recordings"
          value={id}
          onChange={(e) => {
            const next = options.find((o) => o.id === e.target.value)!;
            choose(next.id);
            train(next.updates);
            allow(suggested(next));
            agree(false);
          }}
        >
          {options.map((o) => (
            <option key={o.id} value={o.id}>
              {o.label}
            </option>
          ))}
        </select>
      </label>
      {option.gpu && (
        <label>
          GPU limit in minutes
          <input
            type="number"
            min={10}
            max={720}
            required
            value={limit}
            onChange={(e) => {
              allow(Number(e.target.value));
              agree(false);
            }}
          />
        </label>
      )}
      <p className="wide">
        {option.gpu
          ? need / 60 > limit
            ? `This needs about ${time(need)} of GPU time, cooling included. The agents will shorten the training to fit your limit.`
            : `This needs about ${time(need)} of GPU time, cooling included.`
          : `Made-up data that only tests the app. It takes about ${time(need)} and doesn't use the GPU.`}
      </p>
      <details className="wide">
        <summary>More settings</summary>
        <div className="world-form">
          <label>
            Training updates per model
            <input
              type="number"
              min={100}
              max={4000}
              step={50}
              required
              value={updates}
              onChange={(e) => train(Number(e.target.value))}
            />
          </label>
          <label>
            Three seeds
            <input name="seeds" defaultValue="0, 1, 2" required />
          </label>
        </div>
      </details>
      {option.gpu && (
        <label className="world-check wide">
          <input
            type="checkbox"
            checked={agreed}
            onChange={(e) => agree(e.target.checked)}
          />
          Allow up to {limit} minutes of GPU time
        </label>
      )}
      <div className="actions wide">
        <button
          className="primary"
          disabled={busy || (option.gpu && !agreed)}
          type="submit"
        >
          <Play size={15} />
          Start study
        </button>
      </div>
    </form>
  );
}

export function Studies({
  shown,
  show,
}: {
  shown: string;
  show: (id: string) => void;
}) {
  const studies = useStudies();
  const [setup, load] = useState<{ available: boolean; options: Option[] }>();
  useEffect(() => {
    api("world-model/studies")
      .then(load)
      .catch(() => {});
  }, []);
  const [latest, ...earlier] = studies;
  const open = latest && (running(latest) || latest.state === "PAUSED");
  const label = (t: Obj) =>
    setup?.options.find((o) => o.id === t.research.config.data)?.label ||
    "Study";
  return (
    <section className="pad">
      <div className="row">
        <h2>
          <FlaskConical />
          Studies
        </h2>
        {latest && (
          <span className="status" role="status">
            {outcome(latest)}
          </span>
        )}
      </div>
      {latest ? (
        <>
          <p>
            <strong>{label(latest)}</strong>{" "}
            <em>
              {day(latest.created)} · seeds{" "}
              {latest.research.config.seeds.join(", ")} ·{" "}
              {latest.research.config.updates.toLocaleString()} updates per
              model
            </em>
          </p>
          <Study key={latest.id} t={latest} shown={shown} show={show} />
        </>
      ) : (
        <p>
          KineMetis can run a whole study by itself. The agents agree on a plan,
          six small models are trained, separate code checks every error again,
          and the agents debate the result. You only start it.
        </p>
      )}
      {earlier.length > 0 && (
        <details>
          <summary>Earlier studies ({earlier.length})</summary>
          <ul className="world-list">
            {earlier.map((t) => (
              <li key={t.id}>
                {label(t)}, {day(t.created)}. {outcome(t)}.{" "}
                {t.state === "COMPLETED" && (
                  <button disabled={shown === t.id} onClick={() => show(t.id)}>
                    {shown === t.id ? "Shown below" : "Show its forecasts"}
                  </button>
                )}
              </li>
            ))}
          </ul>
        </details>
      )}
      {!open && setup && (
        <details>
          <summary>New study</summary>
          {setup.available ? (
            <NewStudy options={setup.options} />
          ) : (
            <p>Studies need Ubuntu in WSL on this computer.</p>
          )}
        </details>
      )}
    </section>
  );
}
