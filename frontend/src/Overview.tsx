import { useState, useId } from "react";
import {
  Activity,
  ArrowUpRight,
  Bot as Robot,
  Layers3,
  Coins,
  DollarSign,
  Cpu,
  MemoryStick,
  Gpu,
  Network,
  Check,
  Terminal,
  SquareDashedMousePointer,
  FlaskConical,
  ChartNoAxesCombined,
  ChevronRight,
  Clock3,
  Radio,
  ArrowRight,
  User,
  ShieldCheck,
  FileCode2,
} from "lucide-react";
import { Bot } from "./Bot";
import {
  useApp,
  Chart,
  Obj,
  Empty,
  Status,
  fmt,
  ago,
  name,
  sum,
  now,
  clock,
  Code,
  json,
  running,
} from "./lib";

function Spark({ data, color }: { data: number[]; color: string }) {
  const key = useId(),
    max = Math.max(0.00001, ...data);
  const line = data
    .map((v, i) =>
      [(i * 105) / (data.length - 1), 34 - (30 * v) / max].join(","),
    )
    .join(" ");
  return (
    <svg className="spark" viewBox="0 0 105 40">
      <defs>
        <linearGradient id={key} x1="0" y1="0" x2="0" y2="1">
          <stop stopColor={color} stopOpacity=".32" />
          <stop offset="1" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <polygon points={"0,40 " + line + " 105,40"} fill={"url(#" + key + ")"} />
      <polyline
        points={line}
        stroke={color}
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
        fill="none"
      />
    </svg>
  );
}
function focus(tasks: Obj[], role: string) {
  return tasks.find(
    (t) =>
      running(t) &&
      !t.standalone &&
      (role === "supervisor"
        ? ["PLANNING", "WAITING_FOR_REVIEW"].includes(t.state)
        : !["PLANNING", "WAITING_FOR_REVIEW"].includes(t.state)),
  );
}
function NetworkPanel({ choose }: { choose?: (s: string) => void }) {
  const { tasks, go, config, events } = useApp();
  const last = events.findLast((e: Obj) => e.type === "response");
  return (
    <section className="network">
      <div className="row head">
        <h2>
          <Network />
          Agent orchestration
        </h2>
        {!choose && (
          <button className="plain" onClick={() => go("Agents")}>
            View agents <ArrowUpRight size={14} />
          </button>
        )}
      </div>
      <div className="map">
        <div className="wires">
          <svg viewBox="0 0 230 60" preserveAspectRatio="none">
            <path
              d="M0 17H223M7 45H230"
              stroke="#55536f"
              strokeDasharray="5 6"
            />
            <path
              d="M221 12L229 17L221 22"
              fill="none"
              stroke="#b198ff"
              strokeWidth="2"
            />
            <path
              d="M9 40L1 45L9 50"
              fill="none"
              stroke="#5edfff"
              strokeWidth="2"
            />
            {last?.agent === "supervisor" && now() - last.at < 4 && (
              <circle key={last.id} r="3" fill="#bd9dff" cy="17">
                <animate
                  attributeName="cx"
                  from="0"
                  to="220"
                  dur="4s"
                  repeatCount="1"
                />
              </circle>
            )}
            {last?.agent === "worker" && now() - last.at < 4 && (
              <circle key={last.id} r="3" fill="#65e9ff" cy="45">
                <animate
                  attributeName="cx"
                  from="230"
                  to="9"
                  dur="4s"
                  repeatCount="1"
                />
              </circle>
            )}
          </svg>
          <small>Assign</small>
          <small>Report</small>
        </div>
        {["supervisor", "worker"].map((role, i) => {
          let t = focus(tasks, role);
          return (
            <button
              key={role}
              className={"node n" + i}
              onClick={() => (choose ? choose(role) : go("Agents", role))}
            >
              <Bot worker={!!i} />
              <strong>
                {name(role)}
                <i className={t ? "busy" : ""} />
              </strong>
              <span>
                {config[role].provider === "mock"
                  ? "Mock · Offline"
                  : config[role].model}
              </span>
            </button>
          );
        })}
      </div>
      <div className="foot">
        <Radio size={15} />
        <span>
          {last
            ? name(last.agent) + " · " + last.message
            : "Ready for a new objective"}
        </span>
        {last && <time>{ago(last.at)}</time>}
      </div>
    </section>
  );
}
function Feed() {
  const { events, go, open } = useApp();
  const list = events
    .filter(
      (e: Obj) =>
        [
          "response",
          "objective",
          "tool.end",
          "error",
          "experiment",
          "instruction",
          "warning",
        ].includes(e.type) ||
        ["COMPLETED", "WAITING_FOR_HUMAN", "REVISION_REQUESTED"].includes(
          e.message,
        ),
    )
    .slice(-5)
    .reverse();
  return (
    <section className="feed">
      <div className="row head">
        <h2>
          <Activity />
          Live activity
        </h2>
        <button className="plain" onClick={() => go("History")}>
          View all <ArrowUpRight size={14} />
        </button>
      </div>
      {!list.length && <Empty>Activity appears when you start a task.</Empty>}
      {list.map((e: Obj) => {
        const done = e.message === "COMPLETED",
          tool = e.type === "tool.end",
          Icon = done
            ? Check
            : tool
              ? Terminal
              : e.type === "experiment"
                ? FlaskConical
                : e.agent === "human"
                  ? User
                  : e.agent === "worker"
                    ? Robot
                    : ShieldCheck;
        return (
          <button
            key={e.id}
            className="event"
            onClick={() => (e.task ? open(e.task) : go("History"))}
          >
            <b className={done ? "green" : tool ? "amber" : e.agent}>
              <Icon size={15} />
            </b>
            <span>
              <strong>
                {done
                  ? "Task completed"
                  : tool
                    ? "Tool executed"
                    : e.type === "objective"
                      ? "Task created"
                      : name(e.agent)}
              </strong>
              <em>
                {done
                  ? "Accepted and recorded"
                  : e.message.replaceAll("_", " ")}
              </em>
            </span>
            <time>{ago(e.at)}</time>
          </button>
        );
      })}
    </section>
  );
}
function Trend({ rows }: { rows: Obj[] }) {
  const [metric, set] = useState("tokens");
  const { tasks } = useApp();
  let data: Obj[] = [];
  const list: Obj[] =
    metric === "completions"
      ? tasks
          .filter((t: Obj) => t.state === "COMPLETED")
          .map((t: Obj) => ({
            at: t.updated,
            agent: "completed",
            completions: 1,
          }))
          .sort((a: Obj, b: Obj) => a.at - b.at)
      : [...rows].sort((a, b) => a.at - b.at);
  if (list.length) {
    const n = Math.min(30, Math.max(2, list.length)),
      start = list[0].at,
      span = Math.max(0.1, list.at(-1)!.at - start);
    data = Array.from({ length: n }, (_, i) => ({
      time: clock(start + (span * i) / (n - 1)),
      worker: 0,
      supervisor: 0,
      completed: 0,
    }));
    for (let r of list) {
      let d = data[Math.round(((n - 1) * (r.at - start)) / span)];
      d[r.agent] += r[metric] || 0;
    }
  }
  return (
    <section>
      <div className="head row">
        <h2>
          <ChartNoAxesCombined />
          {metric === "cost"
            ? "Estimated cost"
            : metric === "tokens"
              ? "Token usage"
              : metric === "duration"
                ? "Agent time (s)"
                : "Tasks completed"}
        </h2>
        <select
          aria-label="Chart metric"
          value={metric}
          onChange={(e) => set(e.target.value)}
        >
          {["tokens", "cost", "duration", "completions"].map((x) => (
            <option key={x} value={x}>
              {name(x)}
            </option>
          ))}
        </select>
      </div>
      <div className="legend">
        {metric !== "completions" && (
          <>
            <i />
            Supervisor
            <i />
            Worker
          </>
        )}
        <time>{list.length} samples</time>
      </div>
      <Chart
        data={data}
        keys={
          metric === "completions" ? ["completed"] : ["supervisor", "worker"]
        }
        height={160}
      />
    </section>
  );
}
export function Overview() {
  const {
    tasks,
    events,
    usage,
    waiting,
    health: h,
    experiments,
    go,
    open,
  } = useApp();
  const active = tasks.filter(running),
    finished = tasks.filter((t: Obj) => t.state === "COMPLETED"),
    failed = tasks.filter((t: Obj) => t.state === "FAILED");
  const series = Array.from({ length: 20 }, (_, i) =>
    usage.slice(
      Math.floor((usage.length * i) / 20),
      Math.floor((usage.length * (i + 1)) / 20),
    ),
  );
  const cards = [
    [
      Robot,
      "Active agents",
      ["worker", "supervisor"].filter((r) => focus(tasks, r)).length + " / 2",
      waiting.length + " need input",
      "#ab8cff",
      series.map((x) => new Set(x.map((r: Obj) => r.agent)).size),
      "Agents",
    ],
    [
      Layers3,
      "Running tasks",
      active.length,
      finished.length + " completed · " + failed.length + " failed",
      "#66aeff",
      series.map((x) => new Set(x.map((r: Obj) => r.task)).size),
      "Tasks",
    ],
    [
      Coins,
      "Tokens used",
      fmt(sum(usage, "tokens")),
      fmt(
        sum(
          usage.filter((r: Obj) => now() - r.at < 60),
          "tokens",
        ),
      ) + " tokens/min",
      "#43dac4",
      series.map((x) => sum(x, "tokens")),
      "Usage & costs",
    ],
    [
      DollarSign,
      "Estimated cost",
      "$" + sum(usage, "cost").toFixed(2),
      experiments.filter((r: Obj) => r.state === "RUNNING").length +
        " active experiments",
      "#f2b863",
      series.map((x) => sum(x, "cost")),
      "Usage & costs",
    ],
  ];
  return (
    <>
      <section className="pad research-banner">
        <div className="row">
          <div>
            <h2>
              <FlaskConical />
              Research Center
            </h2>
            <p style={{ marginBottom: 0 }}>
              {tasks.find((t: Obj) => t.research && !t.research.study)
                ?.objective ||
                "Run a complete paired experiment locally, from hypothesis to verified report."}
            </p>
          </div>
          <button onClick={() => go("Research Center")}>
            Open research <ArrowRight size={14} />
          </button>
        </div>
      </section>
      <div className="stats">
        {cards.map(([Icon, label, value, desc, color, data, p]: any) => (
          <button className="card" key={label} onClick={() => go(p)}>
            <div>
              <b style={{ color, background: color + "18" }}>
                <Icon size={17} />
              </b>
              {label}
            </div>
            <strong>{value}</strong>
            <em>{desc}</em>
            <Spark data={data} color={color} />
          </button>
        ))}
      </div>
      <div className="columns">
        <NetworkPanel />
        <Feed />
        <Trend rows={usage} />
        <section>
          <div className="head row">
            <h2>
              <Cpu />
              System resources
            </h2>
            <time>Local host</time>
          </div>
          {[
            [Cpu, "CPU", h.cpu, "#aa8afc"],
            [MemoryStick, "RAM", h.ram, "#60adff"],
            [Gpu, "GPU", h.gpu?.[0], "#4edcc4"],
          ].map(([Icon, title, n, c]: any) => (
            <div className="resource" key={title}>
              <div className="row">
                <span>
                  <Icon size={16} />
                  {title}
                </span>
                {n == null ? "Unavailable" : n + "%"}
              </div>
              <div className="track">
                <div style={{ width: (n || 0) + "%", background: c }} />
              </div>
            </div>
          ))}
        </section>
      </div>
      {experiments.length > 0 && (
        <section>
          <div className="head row">
            <h2>
              <FlaskConical /> Latest experiment · {experiments[0].config.name}
            </h2>
            <button className="plain" onClick={() => go("Experiments")}>
              Inspect run <ArrowUpRight size={14} />
            </button>
          </div>
          <div className="legend">
            <i />
            Reward
            <i />
            Evaluation<time>{experiments[0].state}</time>
          </div>
          <Chart
            data={experiments[0].metrics}
            axis="step"
            keys={["reward", "evaluation"]}
            height={150}
          />
        </section>
      )}
      <section>
        <div className="head row">
          <h2>
            <Layers3 />
            Recent tasks
          </h2>
          <button className="plain" onClick={() => go("Tasks")}>
            All tasks <ArrowRight size={14} />
          </button>
        </div>
        {tasks.slice(0, 6).map((t: Obj) => (
          <button key={t.id} className="full row" onClick={() => open(t.id)}>
            <span>{t.objective}</span>
            <Status s={t.state} />
          </button>
        ))}
        {!tasks.length && <Empty>Create a task to start the first run.</Empty>}
      </section>
    </>
  );
}
export function Agents() {
  const { tasks, usage, events, config, id, open, health } = useApp();
  const [role, set] = useState(id || "supervisor");
  const a = config[role],
    t = focus(tasks, role),
    rows = usage.filter((r: Obj) => r.agent === role),
    list = events.filter((r: Obj) => r.agent === role),
    last = list.at(-1);
  return (
    <>
      <div className="columns">
        <NetworkPanel choose={set} />
        <section className="pad">
          <h2>
            {name(role)} <Status s={t ? "RUNNING" : "IDLE"} />
          </h2>
          <p>
            {a.role} · {a.provider} / {a.model}
          </p>
          {t && (
            <button onClick={() => open(t.id)}>
              {t.objective} · {Math.floor(now() - t.created)}s
            </button>
          )}
          <p>
            {t?.state === "WAITING_FOR_TOOL" ? t.pending.tool : t?.state}{" "}
            {list.findLast((x: Obj) => x.type === "response")?.message}
          </p>
          <p>
            {fmt(sum(rows, "tokens"))} tokens · ${sum(rows, "cost").toFixed(5)}{" "}
            · {Math.round(((rows[0]?.input || 0) * 100) / a.context)}% context
          </p>
          <p>
            Last event {last ? ago(last.at) : "—"} ·{" "}
            {t && t.heartbeat_role === role && t.heartbeat
              ? "Agent heartbeat " + ago(t.heartbeat) + " · "
              : ""}
            Host heartbeat {health.at ? ago(health.at) : "—"}
          </p>
        </section>
      </div>
      <section className="pad">
        <h2>Observable activity</h2>
        {list
          .slice(-60)
          .reverse()
          .map((r: Obj) => (
            <details key={r.id}>
              <summary>
                {clock(r.at)} · {r.type} · {r.message.slice(0, 120)}
              </summary>
              <Code text={json(r)} />
            </details>
          ))}
      </section>
    </>
  );
}
function ComputeLedger({ compute, tasks }: { compute: Obj; tasks: Obj[] }) {
  const [selected, select] = useState("");
  const data = compute.tasks[selected] ?? compute;
  const measured = tasks.filter((t) => compute.tasks[t.id]).reverse();
  const duration = (n: number) =>
    n < 60
      ? n.toFixed(2) + " s"
      : n < 3600
        ? (n / 60).toFixed(2) + " min"
        : (n / 3600).toFixed(3) + " h";
  return (
    <section className="pad">
      <div className="row">
        <h2>Compute usage</h2>
        <select
          aria-label="Compute task"
          value={selected}
          style={{ maxWidth: "100%", minWidth: 0 }}
          onChange={(e) => select(e.target.value)}
        >
          <option value="">All measured tasks</option>
          {measured.map((t) => (
            <option key={t.id} value={t.id}>
              {t.id} · {t.objective.slice(0, 44)}
            </option>
          ))}
        </select>
      </div>
      <div className="grid">
        <div>
          <small>Active wall time</small>
          <h2>{duration(data.wall_seconds)}</h2>
        </div>
        <div>
          <small>GPU 0 slot time</small>
          <h2>{duration(data.gpu_seconds)}</h2>
        </div>
      </div>
      {data.device_samples > 0 && (
        <p>
          GPU 0 device readings · {data.device_mean_percent.toFixed(1)}% average
          utilization · {data.device_peak_mib} MiB peak memory ·{" "}
          {data.device_samples} samples across all device processes
        </p>
      )}
      <p>
        {data.spans} execution intervals {data.active ? "· active" : ""} ·{" "}
        {data.interrupted} interrupted. Interrupted intervals stop at the last
        saved reading.
      </p>
      <small>
        Wall time adds up active work across tasks, including concurrent runs.
        GPU time covers the reserved LIBERO slot, including setup and cleanup.
        External inference and custom process GPU use are unmetered.
      </small>
    </section>
  );
}
export function Usage() {
  const { usage, config, tasks, experiments, balances, compute } = useApp();
  const [group, set] = useState("agent");
  const groups: Record<string, Obj[]> = Object.create(null);
  for (let r of usage) {
    let date = new Date(r.at * 1000);
    if (group === "week")
      date.setUTCDate(date.getUTCDate() - ((date.getUTCDay() + 6) % 7));
    const k =
      r[group] || date.toISOString().slice(0, group === "month" ? 7 : 10);
    (groups[k] ??= []).push(r);
  }
  const cost = sum(usage, "cost"),
    left =
      balances?.scopes.project.dollars.remaining ??
      config.project_dollars - cost,
    rate = sum(
      usage.filter((r: Obj) => now() - r.at < 3600),
      "cost",
    );
  const successful = experiments.filter(
    (r: Obj) => r.state === "COMPLETED" && r.metrics.at(-1)?.success === true,
  ).length;
  return (
    <>
      <div className="columns">
        <Trend rows={usage} />
        <section className="pad">
          <h2>Project budget</h2>
          <h1>${left.toFixed(4)} remaining</h1>
          <p>
            {fmt(
              balances?.scopes.project.tokens.remaining ??
                config.project_tokens - sum(usage, "tokens"),
            )}{" "}
            tokens left ·{" "}
            {rate
              ? (left / rate).toFixed(1) + " hours at trailing hourly spend"
              : "No hourly spend"}
          </p>
          <p>
            $
            {(
              cost /
              Math.max(
                1,
                tasks.filter((t: Obj) => t.state === "COMPLETED").length,
              )
            ).toFixed(5)}{" "}
            per completion ·{" "}
            {successful ? "$" + (cost / successful).toFixed(5) : "—"} per
            successful run
          </p>
        </section>
      </div>
      {compute && <ComputeLedger compute={compute} tasks={tasks} />}
      {balances && (
        <section className="pad">
          <h2>Spending limits</h2>
          <p>
            Remaining amounts include pending reservations. The daily limit
            resets at midnight UTC. Each agent shares the project and daily
            limits.
          </p>
          <div style={{ overflowX: "auto" }}>
            <table className="measure">
              <thead>
                <tr>
                  <th>Scope</th>
                  <th>Unit</th>
                  <th>Used</th>
                  <th>Reserved</th>
                  <th>Limit</th>
                  <th>Remaining</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries({
                  project: "Project",
                  daily: "Today (UTC)",
                  worker: "Engineer",
                  supervisor: "Supervisor",
                }).flatMap(([key, label]) =>
                  ["dollars", "tokens"].map((unit) => {
                    const item = balances.scopes[key][unit];
                    const show = (v: number | null) =>
                      v == null
                        ? "—"
                        : unit === "tokens"
                          ? fmt(v)
                          : "$" + v.toFixed(5);
                    return (
                      <tr key={key + unit}>
                        <td>{label}</td>
                        <td>{unit === "tokens" ? "Tokens" : "USD"}</td>
                        <td>{show(item.used)}</td>
                        <td>{show(item.reserved)}</td>
                        <td>
                          {item.limit == null
                            ? "No separate cap"
                            : show(item.limit)}
                        </td>
                        <td
                          className={
                            item.remaining != null && item.remaining <= 0
                              ? "bad"
                              : ""
                          }
                        >
                          {show(item.remaining)}
                        </td>
                      </tr>
                    );
                  }),
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}
      <section className="pad">
        <div className="row">
          <h2>Request ledger</h2>
          <select value={group} onChange={(e) => set(e.target.value)}>
            {[
              "agent",
              "model",
              "provider",
              "task",
              "project",
              "session",
              "day",
              "week",
              "month",
              "id",
            ].map((x) => (
              <option key={x} value={x}>
                {x === "id" ? "Request" : name(x)}
              </option>
            ))}
          </select>
        </div>
        <p>
          USD estimates · UTC periods · cached and reasoning tokens are subsets.
          Expand a group for request timing, rates and retries.
        </p>
        {Object.entries(groups).map(([key, rows]) => (
          <details key={key}>
            <summary>
              {key} · {rows.length} calls ·{" "}
              {sum(rows, "tokens").toLocaleString()} tokens · $
              {sum(rows, "cost").toFixed(6)}{" "}
              {rows.some((r) => r.estimated) && " · estimated usage"}
            </summary>
            <Code text={json(rows)} />
          </details>
        ))}
      </section>
    </>
  );
}
