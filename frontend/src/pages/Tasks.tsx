import { useState } from "react";
import { Pause } from "lucide-react";
import {
  useApp,
  Obj,
  Empty,
  Status,
  ago,
  name,
  Code,
  json,
  running,
  MD,
} from "../lib";
import { Numeric, DownloadText, fields } from "./controls";
export function TaskForm({
  editing,
  experiment = false,
}: {
  editing: boolean;
  experiment?: boolean;
}) {
  const {
      task,
      tasks,
      act,
      open,
      mock,
      config,
      sources,
      error,
      negotiation_enabled,
    } = useApp(),
    t = editing ? task : {};
  const [mode, selectMode] = useState<string>(
    t.evaluation?.mode || (experiment ? "grid" : ""),
  );
  return (
    <form
      onSubmit={async (e) => {
        e.preventDefault();
        const f = new FormData(e.currentTarget),
          v = fields(f);
        const minimum = v.minimum;
        delete v.minimum;
        if (mode && mock && v.demo !== "training")
          return error(
            "Choose GridWorld Q-learning for an offline evaluation.",
          );
        if (mode && v.assignee === "human")
          return error("An evaluation requires the engineering worker.");
        if (
          !editing &&
          [config.worker, config.supervisor].some((a) =>
            ["openai", "deepseek", "compatible"].includes(a.provider),
          ) &&
          !confirm(
            "Send task data to the configured models and allow billable requests up to the configured limits?",
          )
        )
          return;
        let r = await act(
          editing ? "tasks/" + t.id : "tasks",
          {
            ...v,
            parent: v.parent || null,
            criteria: String(v.criteria).split("\n").filter(Boolean),
            dependencies: f.getAll("dependencies"),
            approval: f.has("approval"),
            ...(negotiation_enabled ? { negotiate: f.has("negotiate") } : {}),
            evaluation: mode
              ? { mode, minimum: minimum === "" ? null : Number(minimum) }
              : null,
          },
          editing ? "PUT" : "POST",
        );
        if (r) open(r.id);
      }}
    >
      <label>
        Objective
        <textarea
          autoFocus
          name="objective"
          defaultValue={
            t.objective ||
            (experiment
              ? "Train a GridWorld policy and report the final greedy evaluation with checkpoint evidence."
              : "")
          }
          placeholder="Validate a route across a 4 × 4 grid"
          minLength={3}
          required
        />
      </label>
      {mock ? (
        <>
          <label>
            Offline scenario
            <select
              name="demo"
              defaultValue={t.demo || (experiment ? "training" : "navigation")}
            >
              <option value="navigation">Grid navigation</option>
              <option value="revision">
                Navigation with a review revision
              </option>
              <option value="training">GridWorld Q-learning</option>
            </select>
          </label>
          <p>
            Mock agents execute only the selected fixture. Objectives and extra
            criteria are recorded for operator review.
          </p>
        </>
      ) : (
        <p>
          {config.worker.model} · {config.supervisor.model} · Model calls may
          incur charges.
        </p>
      )}
      {!editing && (
        <label>
          Initial workspace
          <select name="source">
            <option value="">Empty task folder</option>
            {sources.map((s: string) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </label>
      )}
      <label>
        Acceptance criteria
        <textarea
          name="criteria"
          placeholder="One per line"
          defaultValue={t.criteria?.join("\n")}
        />
      </label>
      <label>
        Required experiment
        <select value={mode} onChange={(ev) => selectMode(ev.target.value)}>
          <option value="">No numeric requirement</option>
          <option value="grid">GridWorld · independent replay</option>
          <option
            value="evaluate"
            disabled={mock || config.execution === "disabled"}
          >
            Custom evaluation · recorded score
          </option>
          <option
            value="train"
            disabled={mock || config.execution === "disabled"}
          >
            Custom training · recorded score
          </option>
        </select>
      </label>
      {mode && (
        <label>
          Minimum final evaluation (optional)
          <input
            name="minimum"
            type="number"
            step="any"
            defaultValue={t.evaluation?.minimum ?? ""}
            placeholder="Any measured score"
          />
        </label>
      )}
      {mode && (
        <small>
          Requires a completed run in the current revision. Custom experiments
          require configured models, an enabled command runner and approval of
          the exact command. Their scores come from the program.
        </small>
      )}
      <div className="grid">
        <Numeric
          label="Priority · 5 highest"
          k="priority"
          v={t.priority ?? 2}
          max={5}
        />
        <label>
          Assignee
          <select name="assignee" defaultValue={t.assignee}>
            <option value="worker">Worker</option>
            <option value="human">Operator</option>
          </select>
        </label>
        <Numeric
          label="Token budget"
          k="budget"
          min={1}
          v={t.budget ?? 100000}
        />
        <Numeric
          label="Budget · USD"
          k="dollars"
          step={0.01}
          v={t.dollars ?? 5}
        />
        {tasks.length > 0 &&
          ["parent", "dependencies"].map((k) => (
            <label key={k}>
              {name(k)}
              <select
                name={k}
                multiple={k === "dependencies"}
                defaultValue={t[k] || undefined}
              >
                {k === "parent" && <option value="">None</option>}
                {tasks
                  .filter((x: Obj) => x.id !== t.id)
                  .map((x: Obj) => (
                    <option key={x.id} value={x.id}>
                      {x.objective}
                    </option>
                  ))}
              </select>
            </label>
          ))}
      </div>
      {negotiation_enabled && (
        <label className="check">
          <input
            name="negotiate"
            type="checkbox"
            defaultChecked={t.negotiate ?? false}
          />
          Allow one engineer counterproposal per revision · up to two extra
          model responses
        </label>
      )}
      <label className="check">
        <input name="approval" type="checkbox" defaultChecked={t.approval} />
        Require approval for the offline route validator
      </label>
      <button className="primary">
        {editing ? "Save changes" : "Create task"}
      </button>
    </form>
  );
}
export function Details() {
  const { task: t, act, show, go, tasks, config } = useApp();
  const run = (k: string) => {
    if (
      ["revise", "retry", "resume"].includes(k) &&
      !t.research &&
      [config.worker, config.supervisor].some((a) =>
        ["openai", "deepseek", "compatible"].includes(a.provider),
      ) &&
      !confirm(
        "Continue with " +
          config.worker.model +
          " and " +
          config.supervisor.model +
          "? Workspace contents may be shared and charges may apply.",
      )
    )
      return;
    return act(
      "tasks/" + t.id + "/" + k,
      k === "approve" ? { call: t.call } : {},
    );
  };
  const wait = t.state === "WAITING_FOR_HUMAN",
    done = ["COMPLETED", "CANCELLED"].includes(t.state);
  return (
    <>
      <h3>{t.objective}</h3>
      <Status s={t.state} />
      <p>
        {t.id} · Priority {t.priority} · {t.assignee} · {t.tokens} / {t.budget}{" "}
        tokens · ${t.cost.toFixed(5)} / ${t.dollars}
      </p>
      {t.dependencies.map((k: string) => (
        <p key={k}>
          Depends on {tasks.find((x: Obj) => x.id === k)?.objective}
        </p>
      ))}
      {t.error && <p>Last error · {t.error}</p>}
      {t.evaluation && (
        <p>
          Required experiment · {t.evaluation.mode} ·{" "}
          {t.verification?.summary || "Awaiting evaluation"}
        </p>
      )}
      {t.recovery && (
        <p>
          Worker correction limit reached · {t.recovery}
          {t.state === "WAITING_FOR_REVIEW" &&
            " · Awaiting supervisor diagnosis"}
        </p>
      )}
      {(wait || t.state === "FAILED") && t.changed?.length > 0 && (
        <p>
          Retry keeps the workspace. Inspect saved changes in Files before
          starting a new plan.
        </p>
      )}
      {t.exchanges?.map((entry: Obj, index: number) => (
        <details key={index}>
          <summary>
            Revision {entry.round} ·{" "}
            {entry.ruling?.decision ?? entry.answer.position}
          </summary>
          <p>Supervisor · {entry.request}</p>
          <p>Engineer · {entry.answer.summary}</p>
          {entry.answer.result_id && (
            <small>Result {entry.answer.result_id}</small>
          )}
          {entry.ruling && <p>Supervisor · {entry.ruling.summary}</p>}
        </details>
      ))}
      {t.state === "PAUSED" && t.gate && <p>{t.gate}</p>}
      {wait &&
        (t.gate === "tool" ? (
          <>
            <h3>Review operation · {t.call}</h3>
            <p>
              Custom commands · {config.execution}. Review the exact tool and
              inputs.
              {config.execution === "host" &&
                " Host commands can access local files, devices and the network."}
            </p>
            <Code text={json(t.pending)} />
            <button className="primary" onClick={() => run("approve")}>
              Approve once
            </button>
          </>
        ) : (
          <p>{t.gate}</p>
        ))}
      {t.state === "BUDGET_EXCEEDED" && (
        <p>Check project, task and context limits before resuming.</p>
      )}
      <div className="actions">
        {t.research && (
          <button
            onClick={() =>
              t.research.study
                ? go("World Models")
                : go("Research Center", t.id)
            }
          >
            {t.research.study === "world_study"
              ? "View study"
              : t.research.study === "world_campaign"
                ? "View campaign"
                : t.research.study
                  ? "View review"
                  : "View research round"}
          </button>
        )}
        {t.research && running(t) && (
          <button onClick={() => run("pause")}>Pause</button>
        )}
        {t.research && ["PAUSED", "BUDGET_EXCEEDED"].includes(t.state) && (
          <button onClick={() => run("resume")}>Resume</button>
        )}
        {t.benchmark && (
          <button onClick={() => go("Simulation Lab", t.id)}>
            Inspect benchmark
          </button>
        )}
        {!done && !t.standalone && !t.research && !t.benchmark && (
          <>
            {running(t) ? (
              <button onClick={() => run("pause")}>
                <Pause size={14} />
                {t.pause ? "Pausing…" : "Pause"}
              </button>
            ) : (
              <button onClick={() => show("Edit task")}>Edit</button>
            )}
            {["PAUSED", "BUDGET_EXCEEDED"].includes(t.state) && (
              <button onClick={() => run("resume")}>Resume</button>
            )}
            {(wait || t.state === "FAILED") && (
              <button onClick={() => run("retry")}>Retry from plan</button>
            )}
            {wait &&
              t.review?.decision === "revise" &&
              t.review.human &&
              t.gate !== "tool" &&
              t.gate === t.review.summary &&
              t.round < config.max_reviews && (
                <button className="primary" onClick={() => run("revise")}>
                  Continue supervisor revision
                </button>
              )}
            {wait && !t.evaluation && (
              <button
                onClick={() => {
                  if (confirm("Complete by operator override?"))
                    run("override");
                }}
              >
                Override & complete
              </button>
            )}
          </>
        )}
        {!done && t.state !== "FAILED" && (
          <button onClick={() => run("cancel")}>Cancel task</button>
        )}
        {!t.research && (
          <button onClick={() => go("Conversations", t.id)}>
            Conversation
          </button>
        )}
        <button onClick={() => go("Code & artifacts", t.id)}>Files</button>
        <button onClick={() => go("History", t.id)}>History</button>
      </div>
      {["plan", "review", "results", "instructions"]
        .filter((k) => t[k])
        .map((k) => (
          <details key={k}>
            <summary>{name(k)}</summary>
            <Code text={json(t[k])} />
          </details>
        ))}
      {t.report && (
        <>
          <DownloadText text={t.report} filename={t.id + ".md"} />
          <MD text={t.report} />
        </>
      )}
    </>
  );
}
export function Tasks() {
  const { tasks, open } = useApp(),
    [tree, set] = useState(false);
  const card = (t: Obj) => (
    <button key={t.id} className="tile" onClick={() => open(t.id)}>
      <time>
        P{t.priority} · {ago(t.updated)}
      </time>
      <strong>{t.objective}</strong>
      <Status s={t.state} />
    </button>
  );
  function branch(id: string | null): any {
    return tasks
      .filter((t: Obj) => t.parent === id)
      .map((t: Obj) => (
        <div className="branch" key={t.id}>
          {card(t)}
          {branch(t.id)}
        </div>
      ));
  }
  return (
    <>
      <button onClick={() => set(!tree)}>
        {tree ? "Kanban board" : "Task tree"}
      </button>
      {!tasks.length && <Empty>Start with New task.</Empty>}
      {tree ? (
        branch(null)
      ) : (
        <div className="board">
          {["Queue", "In progress", "Needs input", "Finished"].map((s, i) => (
            <div key={s}>
              <h3>{s}</h3>
              {tasks
                .filter(
                  (t: Obj) =>
                    (["CREATED", "QUEUED", "PLANNING"].includes(t.state)
                      ? 0
                      : running(t)
                        ? 1
                        : ["COMPLETED", "CANCELLED"].includes(t.state)
                          ? 3
                          : 2) === i,
                )
                .map(card)}
            </div>
          ))}
        </div>
      )}
    </>
  );
}
