import { useState } from "react";
import { Play } from "lucide-react";
import {
  useApp,
  Chart,
  Obj,
  Status,
  name,
  now,
  Code,
  json,
  link,
} from "../lib";
import { Numeric, fields } from "./controls";
export function Experiments() {
  const { experiments, act, open, studies, cartpole, error } = useApp(),
    [mode, chooseMode] = useState("grid"),
    [seeds, changeSeeds] = useState("42"),
    [pending, busy] = useState(false),
    [key, set] = useState(""),
    [compare, second] = useState(""),
    [metric, change] = useState("reward");
  const r = experiments.find((x: Obj) => x.id === key) || experiments[0],
    other = experiments.find((x: Obj) => x.id === compare);
  const launch = async (config: Obj) => {
    const values = seeds.split(",").map((x) => x.trim());
    const numbers = values.map(Number);
    if (
      values.some((x) => !/^\d+$/.test(x)) ||
      numbers.length > 12 ||
      new Set(numbers).size !== numbers.length ||
      numbers.some((n) => n > 4294965296)
    ) {
      error("Enter up to 12 distinct whole-number seeds, separated by commas.");
      return;
    }
    busy(true);
    try {
      if (numbers.length === 1) await start({ ...config, seed: numbers[0] });
      else {
        const study = await act("studies", { config, seeds: numbers });
        if (study) {
          set(study.experiments[0]);
          second(study.experiments[1]);
        }
      }
    } finally {
      busy(false);
    }
  };
  const start = async (v: Obj) => {
    const res = await act("experiments", v);
    if (res) set(res.id);
  };
  const options = experiments.map((x: Obj) => (
    <option key={x.id} value={x.id}>
      {x.config.name} · seed {x.config.seed} · {x.id.slice(0, 5)}
    </option>
  ));
  const best = r?.metrics
    .filter((x: Obj) => x.checkpoint && typeof x.evaluation === "number")
    .sort((a: Obj, b: Obj) => b.evaluation - a.evaluation)[0];
  const points = new Map<number, Obj>();
  for (const [run, k] of [
    [r, "primary"],
    [other, "comparison"],
  ])
    for (const m of run?.metrics || [])
      points.set(m.step, {
        ...points.get(m.step),
        step: m.step,
        [k]: m[metric],
      });
  return (
    <>
      <section className="pad">
        <div className="row">
          <h2>Launch simulation</h2>
          <span className="status">Local · No model calls</span>
        </div>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            launch({ ...fields(new FormData(e.currentTarget)), mode });
          }}
        >
          <div className="grid">
            <label>
              Environment
              <select value={mode} onChange={(e) => chooseMode(e.target.value)}>
                <option value="grid">GridWorld · Q-learning</option>
                <option disabled={!cartpole} value="cartpole">
                  CartPole-v1 · PPO{" "}
                  {cartpole ? "(CPU)" : "(install RL packages)"}
                </option>
              </select>
            </label>
            <label>
              Run name
              <input
                key={mode}
                name="name"
                defaultValue={
                  mode === "grid" ? "GridWorld · Q-learning" : "CartPole · PPO"
                }
                required
                maxLength={150}
              />
            </label>
            <label>
              Training seeds
              <input
                value={seeds}
                onChange={(e) => changeSeeds(e.target.value)}
                placeholder="42, 43, 44"
                required
              />
            </label>
            {mode === "grid" ? (
              <Numeric
                label="Episodes"
                k="episodes"
                v={400}
                min={10}
                max={2000000}
              />
            ) : (
              <Numeric
                label="Rounds · 2,048 steps each"
                k="rounds"
                v={3}
                min={1}
                max={100}
              />
            )}
            {mode === "grid" && (
              <Numeric
                label="Learning rate"
                k="alpha"
                v={0.3}
                step={0.01}
                min={0.01}
                max={1}
              />
            )}
          </div>
          <div className="row">
            <time>Separate seeds with commas to compare runs.</time>
            <button className="primary" disabled={pending}>
              <Play size={14} />
              {seeds.includes(",") ? "Start study" : "Start training"}
            </button>
          </div>
        </form>
      </section>
      {studies.map((study: Obj) => (
        <section className="pad" key={study.id}>
          <div className="row">
            <h2>{study.name} · Seed study</h2>
            <time>
              {study.scored} / {study.runs.length} evaluated
            </time>
          </div>
          <p>
            Final score{" "}
            {study.mean == null
              ? "pending"
              : study.mean.toFixed(2) + " ± " + study.stdev.toFixed(2)}{" "}
            · {study.successes} reached the goal · Standard deviation across
            completed seeds
          </p>
          {study.best_mean != null && (
            <p>
              Mean best checkpoint score · {study.best_mean.toFixed(2)} ·
              selected on validation
            </p>
          )}
          {study.holdout && (
            <p>
              Held-out return difference · selected minus final ·{" "}
              {study.holdout.mean.toFixed(2)} ± {study.holdout.stdev.toFixed(2)}{" "}
              across {study.holdout.count} completed training seeds
            </p>
          )}
          <div className="actions">
            {study.runs.map((job: Obj) => (
              <button
                key={job.id}
                className={job.id === r?.id ? "selected" : ""}
                onClick={() => {
                  set(job.id);
                  second(study.runs.find((x: Obj) => x.id !== job.id).id);
                }}
              >
                Seed {job.seed} <Status s={job.state} />{" "}
                {job.evaluation != null && "Final " + job.evaluation}{" "}
                {job.best != null && " · Best " + job.best}
              </button>
            ))}
          </div>
        </section>
      ))}
      {r && (
        <>
          <div className="actions">
            <select value={r.id} onChange={(e) => set(e.target.value)}>
              {options}
            </select>
            <select value={compare} onChange={(e) => second(e.target.value)}>
              <option value="">Compare with…</option>
              {options}
            </select>
            <select value={metric} onChange={(e) => change(e.target.value)}>
              {["reward", "loss", "evaluation"].map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
          </div>
          <section className="pad">
            <h2>
              {r.config.name} <Status s={r.state} />
            </h2>
            <p>
              {r.metrics.at(-1)?.step || 0} / {r.config.episodes} steps ·{" "}
              {Math.round((r.end || now()) - r.start)}s · {r.agent} · Host GPU{" "}
              {r.gpu ? r.gpu[0] + "%" : "unavailable"}
            </p>
            {r.config.mode === "cartpole" && (
              <p>
                Mean return over 25 evaluation episodes · Target 475 ·{" "}
                {r.metrics.at(-1)?.evaluation ?? "Waiting for first checkpoint"}
              </p>
            )}
            {r.holdout && (
              <section>
                <h3>Held-out comparison</h3>
                <p>
                  Selected at {r.holdout.selected_step.toLocaleString()} steps ·{" "}
                  {r.holdout.selected.toFixed(2)} return · Final{" "}
                  {r.holdout.final.toFixed(2)} · Difference{" "}
                  {r.holdout.delta.toFixed(2)}
                </p>
                <p>
                  Both policies used the same {r.holdout.episodes} new resets.
                  The trainer reported each return. The controller checked the
                  scores, selection and checkpoint hashes.
                </p>
              </section>
            )}
            {best && (
              <div className="actions">
                <a
                  href={link(r.task, best.checkpoint) + "&download=true"}
                  download={best.checkpoint}
                >
                  Best checkpoint · {best.step.toLocaleString()} steps ·{" "}
                  {best.evaluation.toFixed(2)} return
                </a>
                {r.metrics.some((x: Obj) => x.regression) && (
                  <span className="status PAUSED">
                    Performance dropped during training
                  </span>
                )}
              </div>
            )}
            <Chart
              data={[...points.values()].sort((a, b) => a.step - b.step)}
              axis="step"
              keys={other ? ["primary", "comparison"] : ["primary"]}
              height={250}
            />
            <div className="actions">
              <button onClick={() => open(r.task)}>Task</button>
              {["RUNNING", "QUEUED"].includes(r.state) ? (
                <button onClick={() => act("experiments/" + r.id + "/cancel")}>
                  Cancel job
                </button>
              ) : (
                ["grid", "cartpole"].includes(r.config.mode) && (
                  <button onClick={() => start(r.config)}>Reproduce</button>
                )
              )}
              {r.checkpoints.map((cp: Obj) => (
                <a
                  key={cp.path}
                  href={link(r.task, cp.path) + "&download=true"}
                  download={cp.path}
                >
                  Checkpoint {cp.step} · {cp.bytes} B
                </a>
              ))}
            </div>
            <div className="grid">
              {[r, other].filter(Boolean).map((x: Obj, i) => (
                <div key={i}>
                  <h3>
                    {i ? "Comparison" : "Primary"} · {x.id}
                  </h3>
                  <Code
                    text={json({
                      ...x.config,
                      source: x.source,
                      latest: x.metrics.at(-1),
                    })}
                  />
                </div>
              ))}
            </div>
            <details>
              <summary>Training log</summary>
              <pre>{r.log}</pre>
            </details>
          </section>
        </>
      )}
    </>
  );
}
