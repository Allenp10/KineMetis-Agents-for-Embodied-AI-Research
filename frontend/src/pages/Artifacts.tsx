import { useState, useEffect } from "react";
import {
  useApp,
  api,
  artifactEndpoint,
  Obj,
  Empty,
  Code,
  json,
  SelectTask,
  MD,
  link,
} from "../lib";
export function Artifacts() {
  const { tasks, id, events } = useApp(),
    [key, set] = useState(id || tasks[0]?.id || ""),
    [list, files] = useState<string[]>([]),
    [f, choose] = useState(""),
    [text, read] = useState("");
  const t = tasks.find((x: Obj) => x.id === key);
  useEffect(() => {
    let active = true;
    if (t)
      api(artifactEndpoint(t.id)).then((names) => {
        if (active) files(names);
      });
    return () => {
      active = false;
    };
  }, [t?.id, t?.updated]);
  const url = t && f ? link(t.id, f) : "",
    image = /\.(png|jpe?g|webp)$/i.test(f),
    video = /\.(mp4|webm)$/i.test(f),
    binary = /\.(pt|pth|bin|zip|safetensors)$/i.test(f);
  useEffect(() => {
    let active = true;
    if (url && !image && !video && !binary)
      fetch(url)
        .then((r) => r.text())
        .then((data) => {
          if (active) read(data);
        });
    return () => {
      active = false;
    };
  }, [url, t?.updated]);
  if (!t) return <Empty>Task files will appear here.</Empty>;
  return (
    <>
      <SelectTask
        id={key}
        change={(v) => {
          set(v);
          files([]);
          read("");
          choose("");
        }}
      />
      <div className="split">
        <section className="pad">
          <h2>Workspace</h2>
          <button className="full" onClick={() => choose("")}>
            Report & changes
          </button>
          {list.map((x) => (
            <button
              key={x}
              className={"full " + (x === f ? "selected" : "")}
              onClick={() => choose(x)}
            >
              {x}
            </button>
          ))}
        </section>
        <section className="pad">
          {f ? (
            <>
              <div className="row">
                <strong>{f}</strong>
                <a href={url + "&download=true"} download={f}>
                  Download
                </a>
              </div>
              {image ? (
                <img src={url} />
              ) : video ? (
                <video controls src={url} />
              ) : binary ? (
                <p>Binary artifact</p>
              ) : (
                <Code text={text} lang={f.split(".").pop()} />
              )}
            </>
          ) : (
            <>
              {events
                .filter((x: Obj) => x.task === key && x.type === "diff")
                .map((e: Obj) => (
                  <details key={e.id}>
                    <summary>Diff · {e.message}</summary>
                    <Code lang="diff" text={e.diff} />
                    <Code text={json(t.backups?.[e.message])} />
                  </details>
                ))}
              {t.report ? <MD text={t.report} /> : <p>No final report yet.</p>}
            </>
          )}
        </section>
      </div>
    </>
  );
}
