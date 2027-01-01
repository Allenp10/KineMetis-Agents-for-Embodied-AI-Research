import { useState } from "react";
import { FlaskConical, Play } from "lucide-react";
import { Obj } from "../lib";
import { Numeric } from "./controls";

export function StudySetup({
  busy,
  launch,
}: {
  busy: boolean;
  launch: (body: Obj) => void;
}) {
  const [budget, setBudget] = useState(312);
  return (
    <section className="pad research-banner">
      <div className="row">
        <h2>
          <FlaskConical /> Adaptive reach study
        </h2>
        <span className="status">MuJoCo · CPU only</span>
      </div>
      <p>
        Can one damping setting lower tip error for both a standard arm and an
        arm with twice the outer link mass?
      </p>
      <form
        onSubmit={(ev) => {
          ev.preventDefault();
          const f = new FormData(ev.currentTarget);
          launch({ seed: Number(f.get("seed")), budget });
        }}
      >
        <div className="grid">
          <Numeric k="seed" label="Study seed" v={20261230} max={2147483647} />
          <label>
            Rollout budget
            <select
              value={budget}
              onChange={(ev) => setBudget(Number(ev.target.value))}
            >
              {[216, 312, 408].map((n) => (
                <option key={n} value={n}>
                  {n} max · {(n - 120) / 12} targets per fresh set
                </option>
              ))}
            </select>
          </label>
        </div>
        <details>
          <summary>Review the protocol and decision rule</summary>
          <p>
            Screen five shared gains and double the outer link mass on the same
            targets. Use six new targets to test separate shoulder and elbow
            gains. Freeze one alternative, then compare it with the 2.5 / 2.5
            baseline on two disjoint target sets.
          </p>
          <p>
            Each set must show a mean reduction of at least 2 mm, a positive
            lower bound for the paired 95% bootstrap interval, improvement at
            each mass and no reduction in the number of settled targets.
            Otherwise keep the baseline.
          </p>
        </details>
        <div className="row">
          <small>Five stages · 180 s study timeout · No API calls</small>
          <button disabled={busy} className="primary">
            <Play size={14} />
            Run adaptive study
          </button>
        </div>
      </form>
    </section>
  );
}
const names = ["Screen", "Challenge", "Correct", "Confirm", "Replicate"];
const signed = (v: number) => (v > 0 ? "+" : "") + v.toFixed(3);

function FreshSet({
  data,
  name,
  extent,
}: {
  data: Obj;
  name: string;
  extent: number;
}) {
  const [a, b] = data.scores;
  const [lo, hi] = data.interval;
  const x = (v: number) => 50 + (46 * v) / extent;
  return (
    <section className="pad">
      <div className="row">
        <h3>{name}</h3>
        <span className={"status " + (data.passed ? "COMPLETED" : "PAUSED")}>
          {data.passed ? "Rule met" : "Rule missed"}
        </span>
      </div>
      <h2>{signed(data.delta)} mm</h2>
      <p>
        95% paired interval [{signed(lo)}, {signed(hi)}] mm
      </p>
      <div
        role="img"
        aria-label={name + " mean reduction and 95% interval"}
        style={{
          height: 34,
          position: "relative",
          borderRadius: 6,
          background:
            "linear-gradient(90deg,#a586ff18 49.8%,#999ab1 50%,#52e3dd12 50.2%)",
        }}
      >
        <span
          style={{
            position: "absolute",
            left: x(lo) + "%",
            width: x(hi) - x(lo) + "%",
            top: 15,
            height: 4,
            background: "var(--cyan)",
          }}
        />
        <span
          style={{
            position: "absolute",
            left: x(data.delta) + "%",
            transform: "translateX(-50%)",
            top: 10,
            width: 14,
            height: 14,
            borderRadius: "100%",
            background: "#fff",
          }}
        />
      </div>
      <div className="row">
        <small>−{extent} mm</small>
        <small>0</small>
        <small>+{extent} mm</small>
      </div>
      <p>
        Improved on {data.wins} of {data.n} paired targets across the two
        masses.
      </p>
      {a.conditions.map((c: Obj, i: number) => (
        <p key={c.mass}>
          {c.mass} kg · {c.mm.toFixed(2)} → {b.conditions[i].mm.toFixed(2)} mm ·
          settled {c.settled} → {b.conditions[i].settled}
        </p>
      ))}
      {!data.passed && <p>Review · {data.reasons.join(" · ")}</p>}
    </section>
  );
}

export function StudyResult({
  study,
  launch,
  busy,
}: {
  study: Obj;
  launch: (body: Obj) => void;
  busy: boolean;
}) {
  const stages: Obj[] = study.history;
  const tests = stages.slice(3);
  const extent = Math.ceil(
    Math.max(
      2,
      ...tests.flatMap((t) => [...t.interval, t.delta].map(Math.abs)),
    ),
  );
  const result = study.result;
  return (
    <>
      <div className="stagebar">
        {names.map((name, i) => (
          <span
            key={name}
            className={
              i < stages.length ? "past" : i === stages.length ? "now" : ""
            }
          >
            {name}
          </span>
        ))}
      </div>
      <p>
        Seed {study.plan.seed} · {stages.reduce((n, s) => n + s.rollouts, 0)} /{" "}
        {study.plan.budget} reaches · Damping shown as shoulder / elbow
      </p>
      {stages.length >= 3 && (
        <p>
          Locked alternative · {stages[2].winner.join(" / ")} · Baseline 2.5 /
          2.5
        </p>
      )}
      {tests.length > 0 && (
        <>
          <h3>Reduction in mean tip error</h3>
          <p>
            Positive values favor the alternative. Error is averaged over the
            entire two-second movement.
          </p>
          <div className="grid">
            {tests.map((t, i) => (
              <FreshSet
                key={t.stage}
                name={names[3 + i]}
                data={t}
                extent={extent}
              />
            ))}
          </div>
        </>
      )}
      {stages.slice(0, 3).map((s, i) => (
        <details key={s.stage}>
          <summary>
            {names[i]} · {s.winner.join(" / ")} selected
          </summary>
          <div style={{ overflowX: "auto" }}>
            <table className="measure">
              <thead>
                <tr>
                  <th>Gain pair</th>
                  <th>Mass</th>
                  <th>Mean error</th>
                  <th>Reduction</th>
                </tr>
              </thead>
              <tbody>
                {s.scores.flatMap((v: Obj) =>
                  v.conditions.map((c: Obj) => (
                    <tr key={v.gains.join("-") + "-" + c.mass}>
                      <td>{v.gains.join(" / ")}</td>
                      <td>{c.mass} kg</td>
                      <td>{c.mm.toFixed(3)} mm</td>
                      <td>{signed(c.delta)} mm</td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </div>
        </details>
      ))}
      {result && (
        <div className="actions">
          <button
            disabled={busy}
            onClick={() =>
              launch({ seed: study.plan.seed, budget: study.plan.budget })
            }
          >
            Reproduce this study
          </button>
          <button
            disabled={busy}
            onClick={() =>
              launch({
                seed: (study.plan.seed + 1) % 2147483648,
                budget: study.plan.budget,
              })
            }
          >
            New study · seed {(study.plan.seed + 1) % 2147483648}
          </button>
        </div>
      )}
    </>
  );
}
