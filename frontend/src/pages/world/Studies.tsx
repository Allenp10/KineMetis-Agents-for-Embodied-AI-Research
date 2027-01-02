import { FormEvent, useEffect, useState } from "react";
import { FlaskConical, Pause, Play, X } from "lucide-react";
import { api, Obj, running, sum, useApp } from "../../lib";
import { ExportStudy } from "../controls";
import { Exchange, PHASES, Statement } from "./AgentReview";

type Key = "encoder" | "history" | "updates" | "recordings";
type Option = {
  id: string;
  label: string;
  synthetic: boolean;
  gpu: boolean;
  encoders: { id: string; label: string }[];
  usual: Record<Key, string | number>;
  limits: Record<Exclude<Key, "encoder">, [number, number]>;
};
/** What the controller says a request would do. */
type Preview = {
  question: string;
  shared: string;
  main: number;
  minutes: number;
  suggested: number;
};

const SETTINGS: { id: Key; label: string; compare: string }[] = [
  { id: "encoder", label: "Encoder", compare: "Two encoders" },
  {
    id: "history",
    label: "Past frames the model sees",
    compare: "Two numbers of past frames",
  },
  {
    id: "updates",
    label: "Training updates",
    compare: "Two training lengths",
  },
  {
    id: "recordings",
    label: "Training recordings",
    compare: "Two amounts of training data",
  },
];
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

/** The two versions of a study. The first studies only compared actions. */
const versions = (t: Obj): string[] =>
  t.research.about?.models || ["Real actions", "Shuffled actions"];
const comparesActions = (t: Obj) =>
  (t.research.config.compare || "actions") === "actions";
function title(t: Obj) {
  const [first, second] = versions(t);
  return `${first} against ${comparesActions(t) ? second.toLowerCase() : second}`;
}

function outcome(t: Obj) {
  const r = t.research;
  if (t.state === "COMPLETED") {
    const [first, second] = versions(t);
    if (r.verified.outcome === "Tied")
      return comparesActions(t) ? "No clear improvement" : "No clear winner";
    const won = r.verified.outcome === "Improved" ? first : second;
    return comparesActions(t) && won === first
      ? "Improvement confirmed"
      : `Better with ${won}`;
  }
  if (t.state === "PAUSED") return "Paused";
  if (t.state === "CANCELLED") return "Cancelled";
  if (!running(t)) return "Stopped, no finding";
  return PLANNING[r.phase] || PHASES[r.phase] || "Working";
}

/** Settings that the agents changed while they planned. */
function Changed({ r, options }: { r: Obj; options?: Option[] }) {
  const show = (key: Key, value: string | number) =>
    key === "encoder"
      ? options?.flatMap((o) => o.encoders).find((e) => e.id === value)
          ?.label || value
      : value.toLocaleString();
  const made = SETTINGS.filter((s) => r.config[s.id] !== r.requested[s.id]);
  if (!made.length) return null;
  return (
    <p>
      The agents changed{" "}
      {made
        .map(
          (s) =>
            `${s.label.charAt(0).toLowerCase() + s.label.slice(1)} from ${show(s.id, r.requested[s.id])} to ${show(s.id, r.config[s.id])}`,
        )
        .join(", ")}
      .
    </p>
  );
}

function Progress({ r }: { r: Obj }) {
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
  options,
  shown,
  show,
}: {
  t: Obj;
  options?: Option[];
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
      <Changed r={r} options={options} />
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

/** A whole number, or nothing if the field is empty. */
const number = (value: string) => (value.trim() ? Number(value) : undefined);

function NewStudy({ options }: { options: Option[] }) {
  const { act, error } = useApp();
  const [id, choose] = useState(options[0].id),
    [compare, vary] = useState<"actions" | Key>("actions"),
    // Empty means that the agents decide, except for the two values being compared.
    [chosen, set] = useState<Partial<Record<Key | "candidate", string>>>({}),
    [limit, allow] = useState<number>(),
    [agreed, agree] = useState(false),
    [busy, setBusy] = useState(false),
    [preview, show] = useState<Preview>(),
    [problem, fail] = useState("");
  const option = options.find((o) => o.id === id) || options[0];
  const change = (key: Key | "candidate", value: string) => {
    set({ ...chosen, [key]: value });
    agree(false);
  };
  const wanted = {
    data: id,
    compare,
    candidate:
      compare === "actions"
        ? undefined
        : compare === "encoder"
          ? chosen.candidate
          : number(chosen.candidate || ""),
    encoder: chosen.encoder || undefined,
    history: number(chosen.history || ""),
    updates: number(chosen.updates || ""),
    recordings: number(chosen.recordings || ""),
  };
  const key = JSON.stringify(wanted);
  useEffect(() => {
    let current = true;
    const timer = setTimeout(() => {
      api("world-model/studies/preview", wanted)
        .then((p) => {
          if (!current) return;
          show(p);
          fail("");
        })
        .catch((e: Error) => {
          if (!current) return;
          show(undefined);
          fail(e.message);
        });
    }, 200);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [key]);
  const minutes = limit ?? preview?.suggested ?? 10;

  function compared(next: "actions" | Key, from = option) {
    vary(next);
    agree(false);
    if (next === "actions") return set({});
    const usual = String(from.usual[next]);
    const other =
      next === "encoder"
        ? from.encoders.find((e) => e.id !== usual)?.id || usual
        : "";
    set({ [next]: usual, candidate: other });
  }

  async function start(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const typed = String(new FormData(event.currentTarget).get("seeds"));
    const seeds = typed.split(/[\s,]+/).filter(Boolean);
    if (!seeds.every((s) => /^\d{1,4}$/.test(s)))
      return error("Write three whole numbers as seeds, for example 0, 1, 2.");
    setBusy(true);
    await act("world-model/studies", {
      ...wanted,
      seeds: seeds.map(Number),
      gpu_minutes: option.gpu ? minutes : 0,
      allow_gpu: option.gpu && agreed,
    });
    setBusy(false);
    agree(false);
  }

  /** One setting. The agents decide it if it may be left empty and is. */
  function field(setting: Key, name: string, value: Key | "candidate") {
    const open = value !== "candidate" && setting !== compare;
    const usual = option.usual[setting];
    const free =
      "Up to the agents, usually " +
      (option.encoders.find((e) => e.id === usual)?.label ||
        usual.toLocaleString());
    if (setting === "encoder")
      return (
        <label>
          {name}
          <select
            aria-label={name}
            value={chosen[value] || ""}
            onChange={(e) => change(value, e.target.value)}
          >
            {open && <option value="">{free}</option>}
            {option.encoders.map((e) => (
              <option key={e.id} value={e.id}>
                {e.label}
              </option>
            ))}
          </select>
        </label>
      );
    const [least, most] = option.limits[setting];
    return (
      <label>
        {name}
        <input
          type="number"
          min={least}
          max={most}
          required={!open}
          placeholder={open ? free : `${least} to ${most}`}
          value={chosen[value] || ""}
          onChange={(e) => change(value, e.target.value)}
        />
      </label>
    );
  }

  const about = SETTINGS.find((s) => s.id === compare);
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
            allow(undefined);
            compared(compare, next);
          }}
        >
          {options.map((o) => (
            <option key={o.id} value={o.id}>
              {o.label}
            </option>
          ))}
        </select>
      </label>
      <label>
        Compare
        <select
          aria-label="Compare"
          value={compare}
          onChange={(e) => compared(e.target.value as "actions" | Key)}
        >
          <option value="actions">Real and shuffled actions</option>
          {SETTINGS.map((s) => (
            <option key={s.id} value={s.id}>
              {s.compare}
            </option>
          ))}
        </select>
      </label>
      {about && field(about.id, "New version", "candidate")}
      {about && field(about.id, "Compared with", about.id)}
      {option.gpu && (
        <label>
          GPU limit in minutes
          <input
            type="number"
            min={10}
            max={720}
            required
            value={minutes}
            onChange={(e) => {
              allow(Number(e.target.value));
              agree(false);
            }}
          />
        </label>
      )}
      {preview && (
        <p className="wide">
          <strong>{preview.question}</strong> The main measure is the bowl error{" "}
          {preview.main} steps ahead.{" "}
          {option.gpu
            ? `This needs about ${time(preview.minutes * 60)} of GPU time, cooling included.` +
              (preview.minutes > minutes
                ? compare === "updates"
                  ? " That is over your limit, so the agents will stop before anything runs."
                  : " The agents will shorten the training to fit your limit."
                : "")
            : `This is made-up data that only tests the app. It takes about ${time(preview.minutes * 60)} and doesn't use the GPU.`}
        </p>
      )}
      {problem && (
        <p className="wide" role="status">
          {problem}
        </p>
      )}
      <details className="wide">
        <summary>More settings</summary>
        <p>
          <em>
            The agents decide what you leave open, within fixed limits. They can
            always shorten the training to fit your GPU limit.
          </em>
        </p>
        <div className="world-form">
          {SETTINGS.filter((s) => s.id !== compare).map((s) => (
            <div key={s.id}>{field(s.id, s.label, s.id)}</div>
          ))}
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
          Allow up to {minutes} minutes of GPU time
        </label>
      )}
      <div className="actions wide">
        <button
          className="primary"
          disabled={busy || !preview || (option.gpu && !agreed)}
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
            <strong>
              {label(latest)}: {title(latest)}
            </strong>{" "}
            <em>
              {day(latest.created)} · seeds{" "}
              {latest.research.config.seeds.join(", ")} ·{" "}
              {latest.research.about?.shared ||
                latest.research.config.updates.toLocaleString() + " updates"}
            </em>
          </p>
          <Study
            key={latest.id}
            t={latest}
            options={setup?.options}
            shown={shown}
            show={show}
          />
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
                {label(t)}: {title(t)}, {day(t.created)}. {outcome(t)}.{" "}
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
