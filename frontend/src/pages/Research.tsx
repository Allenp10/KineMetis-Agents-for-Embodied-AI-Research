import { useState } from "react";
import {
  ArrowRight,
  FlaskConical,
  Play,
  ShieldCheck,
  Route,
} from "lucide-react";
import { useApp, Obj, Status, link, json, running } from "../lib";
import { Numeric, DownloadText } from "./controls";

const stages = [
  "Plan",
  "Design",
  "Train",
  "Verify",
  "Analyze",
  "Statistics",
  "Critique",
  "Challenge",
  "Respond",
  "Resolve",
  "Review",
  "Publish",
  "Complete",
];
const defaults = {
  baseline: 0.1,
  candidate: 0.3,
  seeds: [11, 22, 33],
  episodes: 100,
  negotiate: true,
  parent: null as string | null,
};

function Effects({ study }: { study: Obj }) {
  const records = [...study.previous, ...(study.verified ? [study] : [])];
  const extent = Math.max(
    1,
    ...records.flatMap((stage: Obj) =>
      stage.verified.differences.map(Math.abs),
    ),
  );
  return (
    <div className="effects">
      <h3>Paired return by candidate</h3>
      <p>
        Each dot represents one training seed. The bar shows the mean change
        against baseline. Higher is better.
      </p>
      {records.map((stage: Obj) => {
        const v = stage.verified,
          d = v.delta;
        return (
          <div key={stage.runs[0]} className="effect-row">
            <span>
              α {stage.config.candidate}
              {stage.stage === "Confirm" ? " · confirm" : ""}
            </span>
            <div className="effect-track">
              <div
                style={{
                  position: "absolute",
                  top: "35%",
                  height: "30%",
                  left: 50 + (Math.min(0, d) * 46) / extent + "%",
                  width: (Math.abs(d) * 46) / extent + "%",
                  background: d >= 0 ? "var(--cyan)" : "var(--purple)",
                }}
              />
              {v.differences.map((value: number, i: number) => (
                <span
                  key={i}
                  title={
                    "Seed " + stage.config.seeds[i] + " · " + value.toFixed(2)
                  }
                  style={{
                    left: 50 + (46 * value) / extent + "%",
                    top: 50 + (i - (v.differences.length - 1) / 2) * 12 + "%",
                  }}
                />
              ))}
            </div>
            <strong>
              {d > 0 ? "+" : ""}
              {d.toFixed(2)}
            </strong>
          </div>
        );
      })}
    </div>
  );
}
function Replay({ rows, task }: { rows: Obj[]; task: string }) {
  const [index, choose] = useState(1),
    [at, seek] = useState(100);
  const row = rows[index] || rows[0],
    trace: number[] = row.final.trace;
  const step = Math.min(at, trace.length - 1);
  const x = (n: number) => (n % 6) * 40 + 20,
    y = (n: number) => Math.floor(n / 6) * 40 + 20;
  return (
    <section className="pad replay">
      <h2>
        <Route />
        Policy replay
      </h2>
      <p>Final policy from the training start</p>
      <select
        aria-label="Replay policy"
        value={row.id}
        onChange={(ev) => {
          choose(rows.findIndex((a) => a.id === ev.target.value));
          seek(100);
        }}
      >
        {rows.map((a) => (
          <option key={a.id} value={a.id}>
            {a.arm} · seed {a.seed}
          </option>
        ))}
      </select>
      <svg
        role="img"
        aria-label="GridWorld policy trajectory"
        viewBox="0 0 240 240"
      >
        {Array.from({ length: 36 }, (_, i) => (
          <rect
            key={i}
            x={x(i) - 18}
            y={y(i) - 18}
            width="36"
            height="36"
            rx="5"
            fill={
              [2, 8, 14, 20].includes(i)
                ? "#45485e"
                : i === 35
                  ? "#135445"
                  : "#202535"
            }
          />
        ))}
        <polyline
          points={trace
            .slice(0, step + 1)
            .map((n) => [x(n), y(n)].join(","))
            .join(" ")}
          stroke="#54d9ef"
          strokeWidth="3"
          fill="none"
          strokeLinejoin="round"
        />
        <circle cx={20} cy={20} r={5} fill="#a486ff" />
        <circle
          cx={x(trace[step])}
          cy={y(trace[step])}
          r={8}
          fill="#54d9ef"
          stroke="#e3fcff"
          strokeWidth={2}
        />
      </svg>
      <label>
        Step {step} of {trace.length - 1} ·{" "}
        {trace[step] === 35
          ? "Goal reached"
          : step === trace.length - 1
            ? "Timed out"
            : "In progress"}
        <input
          type="range"
          min={0}
          max={trace.length - 1}
          value={step}
          onChange={(ev) => seek(+ev.target.value)}
        />
      </label>
      <p>
        <a href={link(task, row.final.path) + "&download=true"}>
          Download final Q table
        </a>
      </p>
    </section>
  );
}
function Negotiation({ study }: { study: Obj }) {
  const n = study.negotiation;
  if (!n?.challenge) return null;
  return (
    <section className="pad">
      <div className="row">
        <h3>Evidence negotiation</h3>
        <span className="status">{n.status}</span>
      </div>
      <small>
        Seed {n.challenge.seed} · paired change {n.difference.toFixed(3)} ·{" "}
        {n.challenge.concern}
      </small>
      <p>
        <strong>Supervisor challenge</strong> · {n.challenge.summary}
      </p>
      {n.turns.map((turn: Obj, i: number) => (
        <div key={i}>
          <p>
            <strong>Engineer · {turn.response.position}</strong> ·{" "}
            {turn.response.summary}
          </p>
          {turn.resolution && (
            <p>
              <strong>Supervisor · {turn.resolution.decision}</strong> ·{" "}
              {turn.resolution.summary}
            </p>
          )}
        </div>
      ))}
    </section>
  );
}

export function Research() {
  const {
    tasks,
    experiments,
    config,
    open,
    act,
    error,
    id,
    go,
    show,
    research_version,
    negotiation_enabled,
  } = useApp();
  const [key, select] = useState(id),
    [configured, useModels] = useState(false),
    [busy, setBusy] = useState(false);
  const rounds: Obj[] = tasks.filter((x: Obj) => x.research);
  const t = rounds.find((x) => x.id === key) || rounds[0],
    r = t?.research,
    v = r?.verified;
  const [draft, edit] = useState(defaults);
  const [expanded, expand] = useState(!t);
  const [rev, reset] = useState(0);
  const [planned, setPlanned] = useState(1);
  const active = t && running(t);
  const count = r?.runs.filter((k: string) =>
    experiments.some((x: Obj) => x.id === k && x.state === "COMPLETED"),
  ).length;
  function prepare(fresh: boolean) {
    const c = r.config;
    const used = new Set<number>([
      ...c.seeds,
      ...(r.previous || []).flatMap((p: Obj) => p.config.seeds),
    ]);
    let next = Math.max(...used);
    const seeds = fresh
      ? c.seeds.map(() => {
          do {
            next = (next + 1) % 2147483648;
          } while (used.has(next));
          used.add(next);
          return next;
        })
      : c.seeds;
    setPlanned(1);
    edit({ ...c, seeds, parent: t.id });
    reset(rev + 1);
    expand(true);
    useModels(false);
    window.scrollTo(0, 0);
  }
  return (
    <>
      <section className="pad research-banner">
        <div className="row">
          <h2>
            <FlaskConical />
            GridWorld · Learning rate comparison
          </h2>
          <span className="status">CPU simulation</span>
        </div>
        <p>
          Does changing the learning rate help a policy reach the goal from
          alternative starting positions? Train a baseline and a candidate with
          matching seeds, then replay their saved policies.
        </p>
        {!expanded ? (
          <button
            onClick={() => {
              edit(defaults);
              setPlanned(1);
              reset(rev + 1);
              expand(true);
              useModels(false);
            }}
          >
            New comparison
          </button>
        ) : (
          <form
            key={rev}
            onChange={(ev) => {
              const data = new FormData(ev.currentTarget);
              setPlanned(
                1 +
                  String(data.get("rates") || "")
                    .split(",")
                    .filter((x) => x.trim()).length +
                  Number(data.has("replicate")),
              );
            }}
            onSubmit={async (ev) => {
              ev.preventDefault();
              const f = Object.fromEntries(new FormData(ev.currentTarget));
              const rates = String(f.rates || "").trim()
                ? String(f.rates).split(",").map(Number)
                : [];
              if (
                rates.length > 3 ||
                rates.some((x) => !Number.isFinite(x) || x < 0.01 || x > 1) ||
                new Set([...rates, +f.baseline, +f.candidate]).size !==
                  rates.length + 2
              )
                return error(
                  "Use distinct rates from 0.01 to 1 and up to three extra rates.",
                );
              const rounds = 1 + rates.length + Number(!!f.replicate);
              const list = String(f.seeds)
                  .split(",")
                  .map((x) => x.trim()),
                seeds = list.map(Number);
              if (
                list.some((x) => !/^\d+$/.test(x)) ||
                new Set(seeds).size !== seeds.length ||
                seeds.length > 6 ||
                seeds.some((x) => x > 2147483647)
              )
                return error(
                  "Use 1–6 distinct seeds between 0 and 2147483647.",
                );
              if (Number(f.baseline) === Number(f.candidate))
                return error("Choose two different learning rates.");
              if (
                configured &&
                !confirm(
                  "Allow the selected models to receive the protocol, public summaries and measurements? This study requests up to " +
                    rounds * ((f.panel ? 6 : 4) + (f.negotiate ? 5 : 0)) +
                    " model responses plus configured retries. Charges may apply. The budget covers the full study.",
                )
              )
                return;
              setBusy(true);
              try {
                const task = await act("research", {
                  ...f,
                  rates,
                  replicate: !!f.replicate,
                  panel: !!f.panel,
                  ...(negotiation_enabled ? { negotiate: !!f.negotiate } : {}),
                  seeds,
                  parent: draft.parent,
                  configured,
                });
                if (task) {
                  select(task.id);
                  expand(false);
                  useModels(false);
                }
              } finally {
                setBusy(false);
              }
            }}
          >
            {draft.parent && (
              <time>
                Follow-up to {draft.parent} · current simulator version
              </time>
            )}
            <div className="board">
              <Numeric
                label="Baseline rate"
                k="baseline"
                v={draft.baseline}
                min={0.01}
                max={1}
                step={0.01}
              />
              <Numeric
                label="Candidate rate"
                k="candidate"
                v={draft.candidate}
                min={0.01}
                max={1}
                step={0.01}
              />
              <Numeric
                label="Episodes per run"
                k="episodes"
                v={draft.episodes}
                min={10}
                max={5000}
              />
              <label>
                Training seeds
                <input
                  name="seeds"
                  defaultValue={draft.seeds.join(", ")}
                  required
                />
              </label>
            </div>
            {negotiation_enabled && (
              <>
                <label className="check">
                  <input
                    type="checkbox"
                    name="negotiate"
                    defaultChecked={draft.negotiate}
                  />
                  Negotiate the evidence before publishing
                </label>
                <p>
                  The supervisor challenges one measured seed. The engineer can
                  defend or amend the conclusion. Two unresolved replies stop
                  publication for review. Adds up to five model responses per
                  comparison when using configured models.
                </p>
              </>
            )}
            <details>
              <summary>
                Automate follow-up rounds and specialist reviews
              </summary>
              <label>
                Additional learning rates · up to three
                <input name="rates" placeholder="0.5, 0.7, 0.9" />
              </label>
              <p>
                Screen each approved rate against the same baseline. The
                supervisor can prioritize the remaining rates. Every comparison
                uses the same episode count and original seeds.
              </p>
              <label className="check">
                <input type="checkbox" name="replicate" />
                Confirm the highest scoring candidate on new training seeds
              </label>
              <label className="check">
                <input type="checkbox" name="panel" />
                Add a statistical audit and critical review using the two
                selected roles
              </label>
              <p>
                One launch authorizes the full sequence. The same token and
                dollar limits cover all rounds.
              </p>
            </details>
            <label className="check">
              <input
                type="checkbox"
                checked={configured}
                onChange={(ev) => useModels(ev.target.checked)}
              />
              Use models from Settings for planning and review
            </label>
            {configured && (
              <div className="grid">
                <div>
                  <p>
                    Engineer · {config.worker.model}
                    <br />
                    Supervisor · {config.supervisor.model}
                  </p>
                  <button type="button" onClick={() => go("Settings")}>
                    Choose models
                  </button>
                </div>
                <div className="grid">
                  <Numeric
                    label="Token limit"
                    k="budget"
                    min={1}
                    max={1000000}
                    v={100000}
                  />
                  <Numeric
                    label="USD limit"
                    k="dollars"
                    v={1}
                    step={0.01}
                    max={1000}
                  />
                </div>
              </div>
            )}
            <div className="row">
              <span>
                {configured
                  ? "Models advise. The controller runs and checks the simulation."
                  : "Offline · Scripted agents, real training, no API calls"}
              </span>
              <div className="actions">
                {t && (
                  <button type="button" onClick={() => expand(false)}>
                    Close setup
                  </button>
                )}
                <button
                  className="primary"
                  disabled={busy || active || !research_version}
                >
                  <Play size={14} />
                  {planned === 1 ? "Run one round" : `Run ${planned} rounds`}
                </button>
              </div>
            </div>
          </form>
        )}
      </section>
      <section className="pad">
        <div className="row">
          <h2>Agent-led experiment</h2>
          <button onClick={() => show("New experiment")}>New experiment</button>
        </div>
        <p>
          Set a research objective and require a measured result. Use GridWorld
          or configure a custom simulation with approval in Settings.
        </p>
        {tasks
          .filter((x: Obj) => x.evaluation)
          .slice(0, 5)
          .map((x: Obj) => (
            <button key={x.id} className="full row" onClick={() => open(x.id)}>
              <span>{x.objective}</span>
              <Status s={x.state} />
            </button>
          ))}
      </section>
      {!t && (
        <section className="pad">
          <h2>What gets verified</h2>
          <p>
            Every run saves two policies. KineMetis checks their hashes and
            replays them from the original start. It tests each final policy on
            all 30 other legal starting cells. The report includes per-seed
            differences, limitations and a proposed next experiment.
          </p>
        </section>
      )}
      {t && (
        <>
          <section className="pad">
            <div className="row">
              <select
                aria-label="Research history"
                value={t.id}
                onChange={(ev) => select(ev.target.value)}
              >
                {rounds.map((a) => (
                  <option key={a.id} value={a.id}>
                    {new Date(a.created * 1000).toLocaleString()} ·{" "}
                    {a.research.config.baseline} → {a.research.config.candidate}{" "}
                    · {a.id}
                  </option>
                ))}
              </select>
              <Status s={t.state} />
            </div>
            <h3>{t.objective}</h3>
            <div className="stagebar">
              {stages
                .filter(
                  (s) =>
                    (r.config.panel ||
                      !["Statistics", "Critique"].includes(s)) &&
                    (r.config.negotiate ||
                      !["Challenge", "Respond", "Resolve"].includes(s)),
                )
                .map((s) => (
                  <span
                    key={s}
                    className={
                      s === r.phase
                        ? "now"
                        : stages.indexOf(r.phase) > stages.indexOf(s)
                          ? "past"
                          : ""
                    }
                  >
                    {s}
                  </span>
                ))}
            </div>
            <p aria-live="polite">
              {count} / {r.config.seeds.length * 2} runs finished ·{" "}
              {r.config.episodes} episodes each ·{" "}
              {r.config.configured
                ? r.team.worker.model + " + " + r.team.supervisor.model
                : "Scripted agents"}
            </p>
            {r.stage && r.stage !== "Single" && (
              <>
                <h3>
                  {r.stage === "Confirm"
                    ? "Fresh-seed confirmation"
                    : "Screening"}{" "}
                  · comparison {r.previous.length + 1} of{" "}
                  {1 + r.original.rates.length + Number(r.original.replicate)}
                </h3>
                <p>
                  Current seeds · {r.config.seeds.join(", ")} ·{" "}
                  {r.remaining_rates.length} rates left after this comparison
                </p>
                {r.previous.length > 0 && <Effects study={r} />}
                {r.previous.map((prev: Obj) => (
                  <details key={prev.runs[0]}>
                    <summary>
                      Rate {prev.config.candidate} · mean change{" "}
                      {prev.verified.delta.toFixed(2)} · {prev.verified.outcome}
                    </summary>
                    <p>{prev.analysis.summary}</p>
                    <Negotiation study={prev} />
                    <p>{prev.assessment.summary}</p>
                  </details>
                ))}
              </>
            )}
            {r.comparison && <p>{r.comparison}</p>}
            {r.protocol && <p>Hypothesis · {r.protocol.hypothesis}</p>}
            {r.engineering && <p>Engineer · {r.engineering.summary}</p>}
            {t.parent && (
              <button onClick={() => select(t.parent)}>
                View parent round
              </button>
            )}
            {(t.gate || t.error) && (
              <p className="bad">
                {t.gate || t.error} · Check task history before starting another
                round.
              </p>
            )}
            <div className="actions">
              <button onClick={() => open(t.id)}>Task details</button>
              <button onClick={() => go("History", t.id)}>
                History <ArrowRight size={14} />
              </button>
              {active && (
                <button onClick={() => act("tasks/" + t.id + "/cancel")}>
                  Cancel round
                </button>
              )}
              {t.report && (
                <DownloadText
                  text={t.report}
                  filename={"round-" + t.id + ".md"}
                />
              )}
              {t.state === "COMPLETED" && t.report && (
                <button
                  onClick={async () => {
                    try {
                      const response = await fetch(
                        "/api/research/" + encodeURIComponent(t.id) + "/bundle",
                      );
                      if (!response.ok) throw Error();
                      const a = document.createElement("a");
                      a.href = URL.createObjectURL(await response.blob());
                      a.download = "research-" + t.id + ".zip";
                      a.click();
                      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
                    } catch {
                      error(
                        "Could not export the study. Check the connection and original checkpoints.",
                      );
                    }
                  }}
                >
                  Verify & export ZIP
                </button>
              )}
              {v && (
                <a
                  download={"evidence-" + t.id + ".json"}
                  href={
                    "data:application/json;charset=utf-8," +
                    encodeURIComponent(json(r))
                  }
                >
                  Evidence JSON
                </a>
              )}
            </div>
          </section>
          {v && (
            <div className="columns">
              <section className="pad">
                <div className="row">
                  <h2>
                    <ShieldCheck />
                    Verified comparison
                  </h2>
                  <span className="status">{v.outcome}</span>
                </div>
                <div className="scores">
                  {["baseline", "candidate", "delta"].map((k, i) => (
                    <div key={k}>
                      {["Baseline", "Candidate", "Mean change"][i]}
                      <strong>
                        {i === 2 && v[k] > 0 ? "+" : ""}
                        {v[k].toFixed(2)}
                      </strong>
                    </div>
                  ))}
                </div>
                <p>
                  Mean final policy return over 30 alternate starts. Paired
                  difference SD {v.deviation.toFixed(2)} across{" "}
                  {v.differences.length} seed pairs. These cells may have been
                  visited in training.
                </p>
                <div style={{ overflowX: "auto" }}>
                  <table className="measure">
                    <thead>
                      <tr>
                        {[
                          "Seed",
                          "Policy",
                          "Final",
                          "Best",
                          "Alternate",
                          "Goals",
                        ].map((h) => (
                          <th key={h}>{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {v.rows.map((a: Obj) => (
                        <tr key={a.id}>
                          <td>{a.seed}</td>
                          <td>{a.arm}</td>
                          <td>{a.final.score}</td>
                          <td>
                            <a
                              title="Download best checkpoint"
                              href={link(t.id, a.best.path) + "&download=true"}
                            >
                              {a.best.score}
                            </a>
                          </td>
                          <td>{a.alternate.toFixed(2)}</td>
                          <td>{a.goals}/30</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <p>
                  Final and best use the original start. Select a best score to
                  download its checkpoint.
                </p>
              </section>
              <Replay key={t.id} rows={v.rows} task={t.id} />
            </div>
          )}
          {r.analysis && (
            <section className="pad">
              <h2>Research findings</h2>
              <p>{r.analysis.summary}</p>
              <p>{r.analysis.limitation}</p>
              {r.statistics && (
                <>
                  <h3>Statistical audit</h3>
                  <p>
                    {r.statistics.summary} {r.statistics.caveat}
                  </p>
                </>
              )}
              {r.critique && (
                <>
                  <h3>Critical review</h3>
                  <p>
                    {r.critique.summary} {r.critique.test}
                  </p>
                </>
              )}
              <Negotiation study={r} />
              {r.assessment && (
                <>
                  <h3>Supervisor · {r.assessment.decision}</h3>
                  <p>{r.assessment.summary}</p>
                  <p>Next experiment · {r.assessment.next_experiment}</p>
                </>
              )}
              {t.report && (
                <div className="actions">
                  <button className="primary" onClick={() => prepare(true)}>
                    Prepare fresh seeds
                  </button>
                  <button onClick={() => prepare(false)}>
                    Repeat this pair
                  </button>
                </div>
              )}
            </section>
          )}
        </>
      )}
    </>
  );
}
