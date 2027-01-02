import { FormEvent, useState } from "react";
import { FlaskConical, Pause, Play, X } from "lucide-react";
import { Obj, running, useApp } from "../../lib";
import { ExportStudy } from "../controls";
import { Exchange, Statement } from "./AgentReview";
import { RepeatStudy } from "./Campaigns";
import {
  against,
  begin,
  Compared,
  Fold,
  Key,
  Limit,
  Option,
  Permission,
  Recordings,
  SETTINGS,
  Setup,
  Shared,
  told,
  usePreview,
} from "./ideas";
import { day, open, paused, phase, Progress, time } from "./Progress";

/** What the controller says a request would do. */
type Preview = {
  question: string;
  shared: string;
  main: number;
  minutes: number;
  suggested: number;
};

/** Every study that the app ran by itself, newest first. Campaigns run studies too. */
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
function outcome(t: Obj) {
  const r = t.research;
  if (t.state === "COMPLETED") {
    const [first, second] = versions(t);
    if (r.verified.outcome === "Tied")
      return comparesActions(t) ? "No clear improvement" : "No clear winner";
    const won = r.verified.outcome === "Improved" ? first : second;
    return comparesActions(t) && won === first
      ? "Looks better"
      : `Looks better with ${won}`;
  }
  if (paused(t)) return "Paused";
  if (t.state === "CANCELLED") return "Cancelled";
  if (!running(t)) return "Stopped, no finding";
  return phase(t);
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
  const data = options?.find((o) => o.id === r.config.data);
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
      {paused(t) && <p role="status">{t.gate || "Paused."}</p>}
      {r.jobs.length > 0 && open(t) && <Progress r={r} />}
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
        {paused(t) && (
          <button className="primary" onClick={() => command("resume")}>
            <Play size={15} />
            Resume
          </button>
        )}
        {open(t) && (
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
      {data &&
        r.verified?.outcome === "Improved" &&
        t.state === "COMPLETED" && <RepeatStudy t={t} gpu={data.gpu} />}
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

function NewStudy({ options }: { options: Option[] }) {
  const { act, error } = useApp();
  const [id, choose] = useState(options[0].id),
    [idea, vary] = useState(begin("actions", options[0])),
    [limit, allow] = useState<number>(),
    [agreed, agree] = useState(false),
    [busy, setBusy] = useState(false);
  const option = options.find((o) => o.id === id) || options[0];
  const fields = {
    option,
    idea,
    set: (next: typeof idea) => {
      vary(next);
      agree(false);
    },
    free: "Up to the agents, usually",
  };
  const wanted = { data: id, ...told(idea) };
  const [preview, problem] = usePreview<Preview>(
    "world-model/studies/preview",
    wanted,
  );
  const minutes = limit ?? preview?.suggested ?? 10;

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

  return (
    <form className="world-form" onSubmit={start}>
      <Recordings
        options={options}
        value={id}
        choose={(next) => {
          choose(next.id);
          allow(undefined);
          fields.set(begin(idea.compare, next));
        }}
      />
      <Compared {...fields} />
      {option.gpu && (
        <Limit
          minutes={minutes}
          least={10}
          most={720}
          allow={(m) => {
            allow(m);
            agree(false);
          }}
        />
      )}
      {preview && (
        <p className="wide">
          <strong>{preview.question}</strong> The main measure is the bowl error{" "}
          {preview.main} steps ahead.{" "}
          {option.gpu
            ? `This needs about ${time(preview.minutes * 60)} of GPU time, cooling included.` +
              (preview.minutes > minutes
                ? idea.compare === "updates"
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
          <Shared {...fields} />
          <label>
            Three seeds
            <input name="seeds" defaultValue="0, 1, 2" required />
          </label>
        </div>
      </details>
      {option.gpu && (
        <Permission minutes={minutes} agreed={agreed} agree={agree} />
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
  setup,
  shown,
  show,
}: {
  setup?: Setup;
  shown: string;
  show: (id: string) => void;
}) {
  const { tasks } = useApp();
  const studies = useStudies().filter((t) => !t.research.campaign);
  const [latest, ...earlier] = studies;
  const busy = tasks.some(
    (t: Obj) =>
      ["world_study", "world_campaign"].includes(t.research?.study) && open(t),
  );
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
              {label(latest)}: {against(versions(latest))}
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
                {label(t)}: {against(versions(t))}, {day(t.created)}.{" "}
                {outcome(t)}.{" "}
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
      {!busy && setup && (
        <Fold title="New study">
          {setup.available ? (
            <NewStudy options={setup.options} />
          ) : (
            <p>Studies need Ubuntu in WSL on this computer.</p>
          )}
        </Fold>
      )}
    </section>
  );
}
