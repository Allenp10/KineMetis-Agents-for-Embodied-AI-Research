import { useEffect, useState } from "react";
import { api, useApp, Obj } from "../lib";

const scopes = ["project", "shared", "worker", "supervisor"];
export function Memory() {
  const { memory, act, open, error, tasks } = useApp();
  const [query, search] = useState(""),
    [scope, filter] = useState(""),
    [origin, select] = useState("all"),
    [offset, move] = useState(0);
  const [note, set] = useState<Obj>({}),
    [results, display] = useState<Obj>({ items: [] }),
    [busy, wait] = useState(false);
  const latest = memory[0]?.at;
  useEffect(() => {
    let live = true;
    const handle = setTimeout(async () => {
      const params = new URLSearchParams({
        q: query,
        origin,
        offset: String(offset),
      });
      if (scope) params.set("scope", scope);
      try {
        const page = await api("memory?" + params);
        if (live) display(page);
      } catch {
        if (live) error("Could not load project notes.");
      }
    }, 140);
    return () => {
      live = false;
      clearTimeout(handle);
    };
  }, [query, origin, scope, offset, latest]);
  const saved = note.id && note.source !== "operator";
  const source = tasks.find(
    (x: Obj) => x.id === note.source || x.id === note.source_task,
  );
  return (
    <div className="columns">
      <section className="pad">
        <h2>Project knowledge</h2>
        <label>
          Search notes
          <input
            type="search"
            placeholder="Topic or task ID"
            maxLength={180}
            value={query}
            onChange={(e) => {
              search(e.target.value);
              move(0);
            }}
          />
        </label>
        <div className="grid">
          <select
            aria-label="Memory scope"
            value={scope}
            onChange={(e) => {
              filter(e.target.value);
              move(0);
            }}
          >
            <option value="">All scopes</option>
            {scopes.map((x) => (
              <option key={x}>{x}</option>
            ))}
          </select>
          <select
            aria-label="Memory source"
            value={origin}
            onChange={(e) => {
              select(e.target.value);
              move(0);
            }}
          >
            <option value="all">All sources</option>
            <option value="task">Task summaries</option>
            <option value="operator">Operator notes</option>
          </select>
        </div>
        {results.items.map((m: Obj) => (
          <button
            key={m.id}
            className={"tile " + (note.id === m.id ? "selected" : "")}
            onClick={() => set(m)}
          >
            <time>
              {m.scope} · {m.source} ·{" "}
              {new Date(m.at * 1000).toLocaleDateString()}
            </time>
            {m.text.slice(0, 200)}
          </button>
        ))}
        {!results.items.length && <p>No matching notes.</p>}
        {(offset > 0 || results.more) && (
          <div className="row">
            <button disabled={!offset} onClick={() => move(offset - 24)}>
              Previous
            </button>
            <span>Page {offset / 24 + 1}</span>
            <button disabled={!results.more} onClick={() => move(offset + 24)}>
              Next
            </button>
          </div>
        )}
      </section>
      <section className="pad">
        <div className="row">
          <h2>
            {saved
              ? "Task summary"
              : note.id
                ? "Edit memory"
                : note.reference
                  ? "Linked note"
                  : "New memory"}
          </h2>
          <button onClick={() => set({})}>New note</button>
        </div>
        {source && (
          <button onClick={() => open(source.id)}>
            View source task · {source.id}
          </button>
        )}
        {saved ? (
          <>
            <p style={{ whiteSpace: "pre-wrap" }}>{note.text}</p>
            <button
              className="primary"
              onClick={() =>
                set({
                  reference: note.id,
                  source_task: note.source,
                  scope: note.scope,
                })
              }
            >
              Add linked note
            </button>
          </>
        ) : (
          <form
            key={note.id || note.reference || "-"}
            onSubmit={async (ev) => {
              ev.preventDefault();
              const data = new FormData(ev.currentTarget);
              wait(true);
              try {
                const item = await act(
                  "memory",
                  {
                    id: note.id,
                    reference: note.reference,
                    text: data.get("text"),
                    scope: data.get("scope"),
                  },
                  "PUT",
                );
                if (item) {
                  set(item);
                  select("all");
                  search("");
                  filter("");
                  move(0);
                }
              } finally {
                wait(false);
              }
            }}
          >
            <p>
              Relevant notes can be shared with the selected models for
              open-ended tasks. Fixed research rounds and benchmarks exclude
              these notes.
            </p>
            <label>
              Scope
              <select name="scope" defaultValue={note.scope || "project"}>
                {scopes.map((x) => (
                  <option key={x}>{x}</option>
                ))}
              </select>
            </label>
            <label>
              Note text
              <textarea
                required
                maxLength={8000}
                name="text"
                defaultValue={note.text || ""}
              />
            </label>
            <button disabled={busy} className="primary">
              Save note
            </button>
          </form>
        )}
      </section>
    </div>
  );
}
