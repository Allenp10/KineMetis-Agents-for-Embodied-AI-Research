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
export function TaskForm({ editing }: { editing: boolean }) {
  const { task, tasks, act, open, mock, config, sources } = useApp(),
    t = editing ? task : {};
  return (
    <form
      onSubmit={async (e) => {
        e.preventDefault();
        const f = new FormData(e.currentTarget),
          v = fields(f);
        let r = await act(
          editing ? "tasks/" + t.id : "tasks",
          {
            ...v,
            parent: v.parent || null,
            criteria: String(v.criteria).split("\n").filter(Boolean),
            dependencies: f.getAll("dependencies"),
            approval: f.has("approval"),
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
          defaultValue={t.objective}
          placeholder="Validate a route across a 4 × 4 grid"
          minLength={3}
          required
        />
      </label>
      {mock ? (
        <>
          <label>
            Offline scenario
            <select name="demo" defaultValue={t.demo}>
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
  const run = (k: string) =>
    act("tasks/" + t.id + "/" + k, k === "approve" ? { call: t.call } : {});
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
        {!done && !t.standalone && (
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
            {wait && (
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
        <button onClick={() => go("Conversations", t.id)}>Conversation</button>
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
