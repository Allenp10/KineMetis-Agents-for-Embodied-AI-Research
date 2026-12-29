import { createContext, useContext, useId } from "react";
import {
  AreaChart,
  Area,
  CartesianGrid,
  XAxis,
  YAxis,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import hljs from "highlight.js/lib/common";
import Markdown from "react-markdown";
import "highlight.js/styles/github-dark.css";
export type Obj = Record<string, any>;
export const C = createContext<Obj>({});
export const useApp = () => useContext(C);
export const json = (a: any) => JSON.stringify(a, null, 2);
export const now = () => Date.now() / 1000;
export const fmt = (x: number) =>
  x >= 1000 ? (x / 1000).toFixed(1) + "k" : String(x);
export const clock = (t: number) =>
  new Date(t * 1000).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
export const ago = (t: number) => {
  let s = Math.round(now() - t);
  return s < 5
    ? "now"
    : s < 60
      ? s + "s ago"
      : s < 3600
        ? Math.floor(s / 60) + "m ago"
        : s < 86400
          ? Math.floor(s / 3600) + "h ago"
          : Math.floor(s / 86400) + "d ago";
};
export const name = (a: string) => a.charAt(0).toUpperCase() + a.slice(1);
export const sum = (list: Obj[], k: string) =>
  list.reduce((v, r) => v + (r[k] || 0), 0);
export const stopped = [
  "COMPLETED",
  "FAILED",
  "CANCELLED",
  "WAITING_FOR_HUMAN",
  "PAUSED",
  "BUDGET_EXCEEDED",
];
export const running = (t: Obj) => !stopped.includes(t.state);
export function artifactEndpoint(id: string) {
  if (!/^[0-9a-f]{12}$/.test(id)) throw Error("Invalid task ID");
  return "files/" + encodeURIComponent(id);
}
export const link = (id: string, f: string) =>
  "/api/" + artifactEndpoint(id) + "?name=" + encodeURIComponent(f);
export function Code({ text, lang = "json" }: { text: string; lang?: string }) {
  return (
    <pre
      dangerouslySetInnerHTML={{
        __html: hljs.highlight(text, {
          language: hljs.getLanguage(lang) ? lang : "plaintext",
        }).value,
      }}
    />
  );
}
export function MD({ text }: { text: string }) {
  return (
    <Markdown
      components={{
        img: () => null,
        a: ({ children, href }) =>
          href?.startsWith("https://") ? (
            <a href={href} target="_blank" rel="noopener noreferrer">
              {children}
            </a>
          ) : (
            <span>{children}</span>
          ),
        code: ({ children, className }) =>
          className ? (
            <Code text={String(children)} lang={className.slice(9)} />
          ) : (
            <code>{children}</code>
          ),
        pre: ({ children }) => <>{children}</>,
      }}
    >
      {text}
    </Markdown>
  );
}
export function Status({ s }: { s: string }) {
  return (
    <span className={"status " + s}>
      <i />
      {name(s.toLowerCase().replaceAll("_", " "))}
    </span>
  );
}
export function Empty({ children }: { children: any }) {
  return <div className="empty">{children}</div>;
}
export function Chart({
  data,
  keys,
  axis = "time",
  height = 190,
}: {
  data: Obj[];
  keys: string[];
  axis?: string;
  height?: number;
}) {
  const k = useId();
  if (!data.length) return <Empty>No samples in this range</Empty>;
  return (
    <div style={{ height, width: "100%" }}>
      <ResponsiveContainer>
        <AreaChart
          data={data}
          margin={{ top: 10, right: 14, bottom: 0, left: -12 }}
        >
          <CartesianGrid
            vertical={false}
            stroke="#282b39"
            strokeDasharray="4 5"
          />
          <XAxis
            dataKey={axis}
            tickLine={false}
            axisLine={false}
            tickMargin={9}
            minTickGap={32}
            tick={{ fontSize: 11, fill: "#8c92a8" }}
          />
          <YAxis
            tickLine={false}
            axisLine={false}
            width={60}
            tickFormatter={fmt}
            tick={{ fontSize: 11, fill: "#8c92a8" }}
          />
          <Tooltip
            contentStyle={{
              background: "#171b28",
              border: "1px solid #343748",
              borderRadius: 9,
            }}
          />
          {keys.map((key, i) => {
            const color = ["#a486ff", "#41d6ea", "#5ed2a7"][i % 3];
            return (
              <defs key={key}>
                <linearGradient id={k + key} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0" stopColor={color} stopOpacity=".33" />
                  <stop offset="1" stopColor={color} stopOpacity=".01" />
                </linearGradient>
              </defs>
            );
          })}
          {keys.map((key, i) => (
            <Area
              key={key}
              dataKey={key}
              stroke={["#a486ff", "#41d6ea", "#5ed2a7"][i % 3]}
              strokeWidth={2}
              fill={"url(#" + k + key + ")"}
              type="monotone"
              isAnimationActive={false}
              dot={data.length < 3}
            />
          ))}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
export function SelectTask({
  id,
  change,
  all = false,
}: {
  id: string;
  change: (v: string) => void;
  all?: boolean;
}) {
  const { tasks } = useApp();
  return (
    <select
      aria-label="Task"
      value={id}
      onChange={(e) => change(e.target.value)}
    >
      {all && <option value="">All tasks</option>}
      {tasks.map((t: Obj) => (
        <option key={t.id} value={t.id}>
          {t.objective.slice(0, 55)} · {t.id.slice(0, 4)}
        </option>
      ))}
    </select>
  );
}
export async function api(
  path: string,
  body?: any,
  method = body ? "POST" : "GET",
) {
  const r = await fetch("/api/" + path, {
    method,
    headers: { "X-Control": "1", "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw Error((await r.json()).detail || r.statusText);
  return r.json();
}
