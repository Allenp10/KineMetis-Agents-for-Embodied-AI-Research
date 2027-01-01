import { useState, useEffect } from "react";
import { Pause, Send } from "lucide-react";
import { useApp, Obj, Empty, name, Code, json, SelectTask, MD } from "../lib";
import { DownloadText, fields } from "./controls";
export function HistoryPage() {
  const { page, id, events, act, tasks } = useApp(),
    chat = page === "Conversations";
  const [q, search] = useState(""),
    [task, set] = useState(id),
    [agent, filter] = useState(""),
    [time, since] = useState(""),
    [idx, jump] = useState(-1),
    [play, toggle] = useState(false),
    [n, more] = useState(80);
  const rows = events.filter(
    (e: Obj) =>
      (!task || task === e.task) &&
      (!agent || agent === e.agent) &&
      (!time || e.at * 1000 >= Date.parse(time)) &&
      (!q || json(e).toLowerCase().includes(q.toLowerCase())) &&
      (!chat ||
        [
          "response",
          "instruction",
          "objective",
          "tool.start",
          "tool.end",
          "experiment",
          "error",
          "tool.error",
          "warning",
          "stream",
          "stdout",
          "stderr",
        ].includes(e.type)),
  );
  useEffect(() => {
    if (!play) return;
    const timer = setInterval(() => jump((i) => i + 1), 650);
    return () => clearInterval(timer);
  }, [play]);
  useEffect(() => {
    if (idx >= rows.length - 1) toggle(false);
  }, [idx, rows.length]);
  const visible = rows
    .slice(0, idx < 0 ? undefined : idx + 1)
    .slice(-n)
    .reverse();
  return (
    <>
      <div className="actions">
        <SelectTask id={task} change={set} all />
        <input
          placeholder="Search events"
          value={q}
          onChange={(e) => search(e.target.value)}
        />
        <select value={agent} onChange={(e) => filter(e.target.value)}>
          <option value="">All agents</option>
          {["worker", "supervisor", "system", "human"].map((x) => (
            <option key={x}>{x}</option>
          ))}
        </select>
        <input
          type="datetime-local"
          aria-label="Since"
          onChange={(e) => since(e.target.value)}
        />
        <DownloadText text={json(rows)} filename="events.json" />
      </div>
      {chat && tasks.some((x: Obj) => x.id === task && x.research) ? (
        <p>
          Research protocols are fixed after launch. Use Research Center to set
          up a follow-up.
        </p>
      ) : chat ? (
        <form
          className="row"
          onSubmit={async (e) => {
            e.preventDefault();
            const f = e.currentTarget;
            if (
              await act("tasks/" + task + "/instruct", fields(new FormData(f)))
            )
              f.reset();
          }}
        >
          <input
            className="grow"
            name="message"
            required
            placeholder={
              task
                ? "Send an instruction for the next agent step"
                : "Select a task to send instructions"
            }
          />
          <button disabled={!task}>
            <Send size={15} />
            Send
          </button>
        </form>
      ) : (
        <div className="row">
          <button
            disabled={!rows.length}
            onClick={() => {
              if (idx < 0 || idx >= rows.length - 1) jump(0);
              toggle(!play);
            }}
          >
            {play ? "Pause" : "Replay"}
          </button>
          <input
            type="range"
            className="grow"
            min={0}
            max={Math.max(0, rows.length - 1)}
            value={idx < 0 ? rows.length - 1 : idx}
            onChange={(e) => jump(+e.target.value)}
          />
          <button
            onClick={() => {
              toggle(false);
              jump(-1);
            }}
          >
            Live
          </button>
        </div>
      )}
      <section className="pad">
        {!visible.length && <Empty>No matching events</Empty>}
        {visible.map((e: Obj) => (
          <article key={e.id}>
            <div className="row">
              <strong className={e.agent}>{name(e.agent)}</strong>
              <span>
                {e.type} · {e.provider || e.task}
              </span>
              <time>{new Date(e.at * 1000).toLocaleString()}</time>
            </div>
            {chat && <MD text={e.message} />}
            <details>
              <summary>
                {chat ? "Inspect message" : e.message.slice(0, 140)}
              </summary>
              <Code text={json(e)} />
            </details>
          </article>
        ))}
        {rows.length > n && (
          <button onClick={() => more(n + 80)}>Older events</button>
        )}
      </section>
    </>
  );
}
