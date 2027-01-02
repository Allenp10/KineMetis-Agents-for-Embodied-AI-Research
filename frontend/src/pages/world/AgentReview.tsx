import { useState } from "react";
import { MessagesSquare, Play } from "lucide-react";
import { Obj, running, useApp } from "../../lib";
import { ExportStudy } from "../controls";

export const PHASES: Obj = {
  Verify: "Rechecking the numbers",
  Analyze: "Engineer is writing the analysis",
  Challenge: "Supervisor is writing a challenge",
  Respond: "Engineer is answering",
  Resolve: "Supervisor is weighing the answer",
  Review: "Supervisor is deciding",
  Publish: "Rechecking the numbers before publishing",
};

/** Reviews of this result, newest first. */
export function useReviews(): Obj[] {
  const { tasks } = useApp();
  return tasks
    .filter((t: Obj) => t.research?.study === "world_model")
    .sort((a: Obj, b: Obj) => b.created - a.created);
}

/** True once a finished review matches the forecasts on this page. */
export const covers = (t: Obj | undefined, sha: string) =>
  t?.state === "COMPLETED" && t.research.verified?.manifest === sha;

export function Statement({
  who,
  did,
  children,
}: {
  who: "Engineer" | "Supervisor";
  did: string;
  children: React.ReactNode;
}) {
  return (
    <li>
      <strong>
        {who} <em>{did}</em>
      </strong>
      {children}
    </li>
  );
}

export function Exchange({ r }: { r: Obj }) {
  const n = r.negotiation;
  return (
    <ol className="world-exchange">
      {r.analysis && (
        <Statement who="Engineer" did="analysis">
          <p>{r.analysis.summary}</p>
          <p>{r.analysis.limitation}</p>
        </Statement>
      )}
      {n?.challenge && (
        <Statement who="Supervisor" did="challenge">
          <p>{n.challenge.summary}</p>
        </Statement>
      )}
      {n?.turns.map((turn: Obj, i: number) => (
        <Statement key={i} who="Engineer" did="answer">
          <p>{turn.response.summary}</p>
          {turn.resolution && (
            <p>
              <strong>Supervisor:</strong> {turn.resolution.summary}
            </p>
          )}
        </Statement>
      ))}
      {r.assessment && (
        <Statement who="Supervisor" did="verdict">
          <p>{r.assessment.summary}</p>
        </Statement>
      )}
    </ol>
  );
}

export function AgentReview({ sha }: { sha: string }) {
  const { act } = useApp();
  const [busy, setBusy] = useState(false);
  const t = useReviews()[0];
  const r = t?.research;
  const active = t && running(t);
  const current = covers(t, sha);
  const outdated = t?.state === "COMPLETED" && !current;

  async function start() {
    setBusy(true);
    await act("world-model/review");
    setBusy(false);
  }

  return (
    <section className="pad world-review">
      <div className="row">
        <h2>
          <MessagesSquare />
          Agent review
        </h2>
        {current && (
          <span className="status">
            {r.verified.outcome === "Improved"
              ? "Claim accepted, with limits"
              : "Claim not supported"}
          </span>
        )}
        {outdated && <span className="status">Out of date</span>}
        {active && (
          <span className="status" role="status">
            {PHASES[r.phase] || "Working"}
          </span>
        )}
      </div>
      <p className="world-note" role="note">
        Scripted offline agents. They follow fixed rules, and no AI model judged
        this result. The controller's own recheck of the numbers is what counts.
      </p>
      {!t && (
        <p>
          Not reviewed yet. The controller recomputes the errors from the saved
          paths first. Then the engineer and supervisor debate what they show.
        </p>
      )}
      {outdated && (
        <p className="bad" role="alert">
          The forecasts changed after this review. It no longer applies.
        </p>
      )}
      {t && ["WAITING_FOR_HUMAN", "FAILED"].includes(t.state) && (
        <p className="bad" role="alert">
          {t.gate || "The review failed. Start a new one."}
        </p>
      )}
      {t?.state === "PAUSED" && <p>Paused. Resume it from Tasks.</p>}
      {t?.state === "CANCELLED" && <p>The last review was cancelled.</p>}
      {r?.verified && t.state !== "CANCELLED" && (
        <p>
          <strong>Controller recheck:</strong> leads of{" "}
          {r.verified.differences.map((d: number) => d.toFixed(1)).join(", ")}{" "}
          mm at {r.verified.horizon} steps, one per training run. These match
          the saved result.
        </p>
      )}
      {r && t.state !== "CANCELLED" && <Exchange r={r} />}
      {current && (
        <>
          <h3>Suggested next experiment</h3>
          <p>{r.assessment.next_experiment}</p>
          <p>
            <em>Nothing runs until you approve it.</em>
          </p>
        </>
      )}
      <div className="actions">
        {!active && t?.state !== "PAUSED" && (
          <button
            className={current ? "" : "primary"}
            disabled={busy}
            onClick={start}
          >
            <Play size={15} />
            {t ? "Review again" : "Start review"}
          </button>
        )}
        {current && <ExportStudy id={t.id} />}
      </div>
    </section>
  );
}
