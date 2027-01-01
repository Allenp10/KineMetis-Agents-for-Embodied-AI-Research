import { useState } from "react";
import { FlaskConical, Play, ShieldCheck } from "lucide-react";
import { Obj, running, Status, useApp } from "../../lib";

const PHASES: Record<string, string> = {
  Propose: "Engineer proposes",
  Scrutinize: "Supervisor challenges the plan",
  Work: "Train, forecast and recheck",
  Check: "Controller checks the numbers",
  Analyze: "Engineer interprets",
  Challenge: "Supervisor challenges the result",
  Respond: "Engineer responds",
  Resolve: "Supervisor rules",
  Review: "Supervisor's verdict",
  Publish: "Save the finding",
};
const ORDER = [...Object.keys(PHASES), "Complete"];
const signed = (v: number) => (v > 0 ? "+" : "") + v.toFixed(1) + " mm";
const average = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const MEANING: Record<string, string> = {
  Improved: "The model trained on real actions was clearly better.",
  Declined: "The model trained on real actions was clearly worse.",
  Tied: "There was no clear difference.",
};

function jobName(j: Obj) {
  if (j.stage === "train")
    return `training on ${j.arm} actions, seed ${j.seed}`;
  if (j.stage === "forecast") return `forecasting, seed ${j.seed}`;
  return (
    {
      make: "making practice data",
      inspect: "checking the recordings",
      combine: "applying the three-seed rule",
      recheck: "recomputing every number",
    } as Record<string, string>
  )[j.stage];
}

function Progress({ w, active }: { w: Obj; active: boolean }) {
  const at = ORDER.indexOf(w.phase);
  const done = w.jobs.filter((j: Obj) => j.state === "done").length;
  const job = w.jobs.find((j: Obj) => j.state !== "done");
  return (
    <ol className="study-steps" aria-label="Study progress">
      {Object.entries(PHASES).map(([key, text], i) => (
        <li
          key={key}
          className={i < at ? "done" : i === at ? "now" : ""}
          aria-current={i === at ? "step" : undefined}
        >
          {text}
          {key === "Work" && i <= at && (
            <em>
              {done} of {w.jobs.length} jobs done
              {i === at && job && `, ${active ? "now" : "next"} ${jobName(job)}`}
              {i === at &&
                w.progress &&
                ` (${w.progress.done} of ${w.progress.of} updates)`}
              {i === at && w.waiting && `. ${w.waiting}`}
            </em>
          )}
        </li>
      ))}
    </ol>
  );
}

function Finding({ t, error }: { t: Obj; error: (s: string) => void }) {
  const w = t.world,
    v = w.verified,
    n = w.negotiation;
  async function save() {
    try {
      const r = await fetch(`/api/world-studies/${t.id}/bundle`, {
        headers: { "X-Control": "1" },
      });
      if (!r.ok) throw Error((await r.json()).detail);
      const a = document.createElement("a");
      a.href = URL.createObjectURL(await r.blob());
      a.download = `world-${t.id}.zip`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    } catch (e: any) {
      error(e.message);
    }
  }
  return (
    <>
      <p>
        <strong>{MEANING[v.outcome]}</strong> Its average lead at 10 steps was{" "}
        {signed(v.delta)} (95% range {signed(v.interval[0])} to{" "}
        {signed(v.interval[1])}).
      </p>
      <div className="world-scroll">
        <table className="measure world-table">
          <thead>
            <tr>
              <th>Bowl error while it moves</th>
              <th>Real actions</th>
              <th>Shuffled actions</th>
              <th>Lead</th>
              <th>Bowl stays still</th>
              <th>Position reader alone</th>
            </tr>
          </thead>
          <tbody>
            {["1", "5", "10", "25"].map((h) => {
              const r = v.horizons[h].bowl_moving;
              return (
                <tr key={h} className={h === "10" ? "main" : ""}>
                  <td>
                    {h} {h === "1" ? "step" : "steps"}
                    {h === "10" && " (main)"}
                  </td>
                  <td>{average(r.real_mm).toFixed(1)} mm</td>
                  <td>{average(r.shuffled_mm).toFixed(1)} mm</td>
                  <td>{signed(-r.mean_difference_mm)}</td>
                  <td>{average(r.stays_still_mm).toFixed(1)} mm</td>
                  <td>{average(r.reader_on_true_future_mm).toFixed(1)} mm</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {n?.challenge && (
        <dl className="study-talk">
          <dt>Engineer</dt>
          <dd>{w.analysis.summary}</dd>
          <dt>Supervisor</dt>
          <dd>{n.challenge.summary}</dd>
          {n.turns.map((turn: Obj, i: number) => (
            <div key={i}>
              <dt>Engineer</dt>
              <dd>{turn.response.summary}</dd>
              {turn.resolution && (
                <>
                  <dt>Supervisor</dt>
                  <dd>{turn.resolution.summary}</dd>
                </>
              )}
            </div>
          ))}
          {w.verdict && (
            <>
              <dt>Suggested next question</dt>
              <dd>{w.verdict.next_question}</dd>
            </>
          )}
        </dl>
      )}
      {!Object.keys(w.team).length && (
        <p>
          <em>
            The engineer and supervisor used scripted replies here, so this
            debate is not independent judgement.
          </em>
        </p>
      )}
      {t.state === "COMPLETED" && (
        <button onClick={save}>
          <ShieldCheck size={14} />
          Verify & export study
        </button>
      )}
    </>
  );
}

export function Study() {
  const { tasks, world_study: caps, act, open, error } = useApp();
  const studies: Obj[] = tasks.filter((t: Obj) => t.world);
  const [key, choose] = useState(""),
    [sure, confirm] = useState(false),
    [busy, wait] = useState(false);
  const t = studies.find((x) => x.id === key) || studies[0];
  if (!caps) return null;
  async function start(body: Obj) {
    wait(true);
    const made = await act("world-studies", body);
    if (made) choose(made.id);
    confirm(false);
    wait(false);
  }
  const busyNow = busy || studies.some(running);
  return (
    <section className="pad" aria-label="Agent-run studies">
      <div className="row">
        <h2>
          <FlaskConical />
          Agent-run studies
        </h2>
        {t && <Status s={t.state} />}
      </div>
      <p>
        One click runs a whole study: the engineer proposes it, the supervisor
        challenges it, then the models are trained, checked and debated.
      </p>
      {caps.practice ? (
        <>
          <div className="actions">
            <button disabled={busyNow} onClick={() => start({ practice: true })}>
              <Play size={14} />
              Run a practice study
            </button>
            {caps.gpu && (
              <button
                disabled={busyNow || !sure}
                onClick={() => start({ practice: false, confirm: true })}
              >
                <Play size={14} />
                Run the real study
              </button>
            )}
          </div>
          <p>
            <em>
              Practice uses made-up data on the processor and takes a few
              minutes.
              {!caps.gpu && " The real study is not turned on here."}
            </em>
          </p>
          {caps.gpu && (
            <label className="world-check">
              <input
                type="checkbox"
                checked={sure}
                onChange={(e) => confirm(e.target.checked)}
              />
              I approve one real study on my GPU, for up to 4 hours
            </label>
          )}
        </>
      ) : (
        <p className="world-note">
          To run studies, set up the world model environment as described in{" "}
          <code>worldmodel/README.md</code>, then restart KineMetis.
        </p>
      )}
      {t && (
        <div className="study">
          {studies.length > 1 && (
            <label>
              Study
              <select
                aria-label="Study"
                value={t.id}
                onChange={(e) => choose(e.target.value)}
              >
                {studies.map((x) => (
                  <option key={x.id} value={x.id}>
                    {x.world.config.practice ? "Practice" : "Real"} ·{" "}
                    {new Date(x.created * 1000).toLocaleString()}
                  </option>
                ))}
              </select>
            </label>
          )}
          {t.world.config.practice && (
            <p className="world-note" role="note">
              Practice study. Every recording is made up, so the result says
              nothing about robots.
            </p>
          )}
          {t.state === "WAITING_FOR_HUMAN" && (
            <p className="bad" role="alert">
              {t.gate}
            </p>
          )}
          {t.world.verified && t.world.analysis && (
            <Finding t={t} error={error} />
          )}
          {t.state !== "COMPLETED" && (
            <Progress w={t.world} active={t.active} />
          )}
          <div className="actions">
            {running(t) && (
              <button onClick={() => act(`tasks/${t.id}/pause`)}>Pause</button>
            )}
            {t.state === "PAUSED" && (
              <button onClick={() => act(`tasks/${t.id}/resume`)}>
                Continue
              </button>
            )}
            {t.state === "WAITING_FOR_HUMAN" && t.world.retry && (
              <button onClick={() => act(`tasks/${t.id}/retry`)}>
                Retry this step
              </button>
            )}
            {!["COMPLETED", "CANCELLED", "FAILED"].includes(t.state) && (
              <button onClick={() => act(`tasks/${t.id}/cancel`)}>
                Cancel study
              </button>
            )}
            <button onClick={() => open(t.id)}>Full report and history</button>
          </div>
        </div>
      )}
    </section>
  );
}
