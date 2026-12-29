import { useState } from "react";
import { useApp, Obj, name } from "../lib";
import { fields } from "./controls";
export function Memory() {
  const { memory, act } = useApp(),
    [note, set] = useState<Obj>({});
  return (
    <div className="columns">
      <section className="pad">
        <h2>Project knowledge</h2>
        {memory.map((m: Obj) => (
          <button key={m.id} className="tile" onClick={() => set(m)}>
            <time>
              {m.scope} · {m.source}
            </time>
            {m.text.slice(0, 200)}
          </button>
        ))}
      </section>
      <section className="pad">
        <h2>{note.id ? "Edit memory" : "New memory"}</h2>
        <form
          key={note.id || "-"}
          onSubmit={async (e) => {
            e.preventDefault();
            const f = e.currentTarget;
            if (
              await act(
                "memory",
                { ...fields(new FormData(f)), id: note.id },
                "PUT",
              )
            ) {
              set({});
              f.reset();
            }
          }}
        >
          <select name="scope" defaultValue={note.scope}>
            {["project", "shared", "worker", "supervisor"].map((x) => (
              <option key={x}>{x}</option>
            ))}
          </select>
          <textarea required name="text" defaultValue={note.text} />
          <button>Save</button>
        </form>
        <button className="plain" onClick={() => set({})}>
          New note
        </button>
      </section>
    </div>
  );
}
