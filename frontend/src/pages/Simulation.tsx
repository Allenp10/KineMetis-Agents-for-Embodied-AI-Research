import { useEffect, useState } from "react";
import {
  Activity,
  Box,
  Cpu,
  ShieldCheck,
  Play,
  ArrowRight,
} from "lucide-react";
import { api, useApp, Obj, Status, link, running, ago } from "../lib";
import { Numeric, DownloadText } from "./controls";
import { StudySetup, StudyResult } from "./ReachStudy";

type Frame = [number, number, number, number];
type Trial = { goal: number[]; baseline: Frame[]; candidate: Frame[] };
function ArmReplay({ task }: { task: Obj }) {
  const [trials, set] = useState<Trial[]>([]),
    [i, choose] = useState(0),
    [frame, seek] = useState(100),
    [play, toggle] = useState(false),
    [failed, fail] = useState(false);
  const b = task.benchmark;
  useEffect(() => {
    let current = true;
    async function load() {
      const response = await fetch(link(task.id, "trajectories.json"));
      if (!response.ok) throw Error();
      const bytes = await response.arrayBuffer();
      const sha = Array.from(
        new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
      )
        .map((x) => x.toString(16).padStart(2, "0"))
        .join("");
      if (sha !== b.result.sha256) throw Error();
      if (current) set(JSON.parse(new TextDecoder().decode(bytes)).trials);
    }
    load().catch(() => {
      if (current) fail(true);
    });
    return () => {
      current = false;
    };
  }, [task.id, b.result.sha256]);
  useEffect(() => {
    if (!play) return;
    if (frame === 100) {
      toggle(false);
      return;
    }
    const h = setTimeout(() => seek(frame + 1), 20);
    return () => clearTimeout(h);
  }, [play, frame]);
  const trial = trials[i];
  if (failed)
    return (
      <p className="bad">Trajectory missing or changed. Replay blocked.</p>
    );
  if (!trial) return <p>Checking trajectory…</p>;
  const px = (n: number) => 190 + n * 220,
    py = (n: number) => 170 - n * 220;
  return (
    <section className="pad">
      <div className="row">
        <h2>
          <Activity />
          Trajectory replay
        </h2>
        <select
          aria-label="Target"
          value={i}
          onChange={(e) => {
            choose(Number(e.target.value));
            toggle(false);
            seek(100);
          }}
        >
          {trials.map((_, j) => (
            <option key={j} value={j}>
              Target {j + 1}
            </option>
          ))}
        </select>
      </div>
      <svg
        role="img"
        aria-label="Two simulated arms reaching for the same goal"
        className="arm"
        viewBox="0 0 380 340"
      >
        <defs>
          <pattern
            id="dots"
            x="0"
            y="0"
            width="16"
            height="16"
            patternUnits="userSpaceOnUse"
          >
            <circle cx="2" cy="2" r="1" fill="#2a3145" />
          </pattern>
        </defs>
        <rect width="380" height="340" fill="url(#dots)" />
        {[88, 154].map((r) => (
          <circle
            key={r}
            cx="190"
            cy="170"
            r={r}
            fill="none"
            stroke="#363951"
            strokeDasharray="3 5"
          />
        ))}
        {(["baseline", "candidate"] as const).map((k, j) => {
          const [angle, , x, y] = trial[k][frame],
            ex = px(0.4 * Math.cos(angle)),
            ey = py(0.4 * Math.sin(angle));
          const color = j ? "#51deff" : "#b49bff";
          return (
            <g key={k} opacity={j ? 1 : 0.72}>
              <polyline
                points={trial[k]
                  .slice(0, frame + 1)
                  .map((p) => px(p[2]) + "," + py(p[3]))
                  .join(" ")}
                fill="none"
                stroke={color}
                strokeWidth={1.6}
              />
              <polyline
                points={"190,170 " + ex + "," + ey + " " + px(x) + "," + py(y)}
                fill="none"
                stroke={color}
                strokeWidth={j ? 6 : 10}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <circle
                cx={ex}
                cy={ey}
                r="6"
                fill="#121827"
                stroke={color}
                strokeWidth="3"
              />
              <circle cx={px(x)} cy={py(y)} r="4" fill={color} />
            </g>
          );
        })}
        <circle
          cx="190"
          cy="170"
          r="9"
          fill="#242738"
          stroke="#e2e6f6"
          strokeWidth="3"
        />
        <circle
          cx={px(trial.goal[0])}
          cy={py(trial.goal[1])}
          r="10"
          fill="none"
          stroke="#6df7ac"
          strokeWidth="2"
        />
      </svg>
      <div className="actions">
        <button
          onClick={() => {
            if (frame === 100) seek(0);
            toggle(!play);
          }}
        >
          {play ? "Pause replay" : "Play replay"}
        </button>
        <input
          aria-label="Simulation time"
          className="grow"
          type="range"
          min="0"
          max="100"
          value={frame}
          onChange={(e) => {
            toggle(false);
            seek(+e.target.value);
          }}
        />
        <time>{(frame * 0.02).toFixed(2)} s</time>
      </div>
      <div className="row">
        <span style={{ color: "var(--purple)" }}>● Baseline</span>
        <span style={{ color: "var(--cyan)" }}>● Candidate</span>
        <span style={{ color: "var(--green)" }}>○ Goal</span>
      </div>
    </section>
  );
}

const labels: Record<string, string> = {
  environment: "Isolated Ubuntu environment",
  policy: "Local SmolVLA weights",
  revision: "Pinned model revision",
  python312: "Python 3.12",
  lerobot071: "LeRobot 0.7.1",
  libero: "LIBERO",
  mujoco: "MuJoCo",
  cuda: "CUDA",
  egl: "Headless EGL",
  assets: "Model assets",
  scenes: "LIBERO scenes",
};
function InspectRun({ id }: { id: string }) {
  const [result, set] = useState("");
  return (
    <div>
      <button
        onClick={async () => {
          try {
            set(
              (
                await api(
                  "benchmarks/" + encodeURIComponent(id) + "/inspection",
                )
              ).summary,
            );
          } catch {
            set("Could not inspect the saved files.");
          }
        }}
      >
        Inspect saved evidence
      </button>
      {result && (
        <p role="status">
          {result} Inspection leaves the task stopped. Check that the Linux
          process has exited before any new launch.
        </p>
      )}
    </div>
  );
}

export function Simulation() {
  const {
    tasks,
    act,
    id,
    open,
    health,
    simulation: caps,
    go,
    error,
  } = useApp();
  const history: Obj[] = tasks.filter((t: Obj) => t.benchmark);
  const [key, select] = useState(id),
    [busy, wait] = useState(false);
  const task = history.find((x) => x.id === key) || history[0],
    b = task?.benchmark,
    result = b?.result;
  const probe = history.find((x) => x.benchmark.config.mode === "probe");
  const gpu = health.gpu;
  async function study(body: Obj) {
    wait(true);
    try {
      const task = await act("reach-studies", body);
      if (task) select(task.id);
    } finally {
      wait(false);
    }
  }
  async function launch(mode: string, form?: HTMLFormElement) {
    if (
      mode === "libero" &&
      !confirm(
        "Launch one local GPU evaluation on Ubuntu with offline model files? This may wait for GPU capacity. No physical device is used.",
      )
    )
      return;
    wait(true);
    try {
      const r = await act("benchmarks", {
        mode,
        ...(form ? Object.fromEntries(new FormData(form)) : {}),
        confirm: mode === "libero",
      });
      if (r) select(r.id);
    } finally {
      wait(false);
    }
  }
  if (!caps)
    return <p>Restart the upgraded controller to load simulation support.</p>;
  return (
    <>
      {caps.reach_study && <StudySetup busy={busy} launch={study} />}
      <div className="grid">
        <section className="pad research-banner">
          <div className="row">
            <h2>
              <Box />
              MuJoCo · Planar reach
            </h2>
            <span className="status">CPU</span>
          </div>
          <p>
            Compare two controllers on identical targets. Keep stiffness fixed
            and change damping. Lower mean tip error wins.
          </p>
          <form
            onSubmit={(ev) => {
              ev.preventDefault();
              launch("reach", ev.currentTarget);
            }}
          >
            <div className="grid">
              <Numeric k="seed" label="Seed" v={42} max={2147483647} />
              <Numeric k="trials" label="Targets" min={1} max={10} v={4} />
            </div>
            <Numeric
              k="damping"
              label="Candidate damping · baseline 0.45"
              min={0.05}
              step={0.05}
              max={8}
              v={2.5}
            />
            {!caps.reach && (
              <p>
                Run scripts/setup-sim.ps1 to install the optional CPU
                environment.
              </p>
            )}
            <button className="primary" disabled={!caps.reach || busy}>
              <Play size={14} />
              Run reach benchmark
            </button>
          </form>
        </section>
        <section className="pad">
          <div className="row">
            <h2>
              <Cpu />
              SmolVLA · LIBERO Spatial
            </h2>
            <span className="status">GPU 0</span>
          </div>
          <p>
            One task, one episode, batch size one. Uses Ubuntu and cached
            weights. Checks run only when requested.
          </p>
          <p>
            {gpu
              ? gpu[2] - gpu[1] + " MiB free of " + gpu[2] + " MiB"
              : "GPU status unavailable"}{" "}
            · {caps.min_free} MiB minimum to launch
          </p>
          <button
            disabled={!caps.probe || busy}
            onClick={() => launch("probe")}
          >
            Check environment
          </button>
          {probe && (
            <button className="plain" onClick={() => select(probe.id)}>
              Last check · {ago(probe.created)}
            </button>
          )}
          <form
            onSubmit={(ev) => {
              ev.preventDefault();
              launch("libero", ev.currentTarget);
            }}
          >
            <div className="grid">
              <Numeric k="task_id" label="Task index" v={0} max={9} />
              <Numeric
                k="seed"
                label="Evaluation seed"
                v={42}
                max={2147483647}
              />
            </div>
            <button
              disabled={busy || !caps.libero || !probe?.benchmark.result?.ready}
            >
              Review GPU launch
            </button>
          </form>
          {!caps.libero && (
            <small>
              Disabled by default. See docs/SIMULATION.md for setup and server
              opt-in.
            </small>
          )}
        </section>
      </div>
      {task && (
        <section className="pad">
          <div className="row">
            <select
              aria-label="Benchmark history"
              value={task.id}
              onChange={(e) => select(e.target.value)}
            >
              {history.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.objective} · {t.id}
                </option>
              ))}
            </select>
            <Status s={task.state} />
          </div>
          <p aria-live="polite">
            {task.error || task.gate || result?.summary || b.phase}
          </p>
          {b.config.mode === "reach_study" && (
            <StudyResult key={task.id} study={b} busy={busy} launch={study} />
          )}
          {task.state === "RUNNING" &&
            b.milestones?.at(-1)?.key === "imports" && (
              <p>
                Loading Python packages from a Windows drive can take several
                minutes. The next milestone is LIBERO environment preparation.
              </p>
            )}
          {b.config.mode === "libero" &&
            ["WAITING_FOR_HUMAN", "FAILED", "CANCELLED"].includes(
              task.state,
            ) && <InspectRun id={task.id} key={task.id} />}
          {b.started && (
            <p>
              {b.seconds != null
                ? Math.round(b.seconds) + " s elapsed"
                : running(task)
                  ? "Started " + ago(b.started)
                  : "Last recorded progress"}
              {b.config.mode === "libero" &&
                running(task) &&
                " · Linux timeout 30 min"}
            </p>
          )}
          {b.milestones?.length > 0 && (
            <details open={running(task)}>
              <summary>Runner milestones</summary>
              <ol>
                {b.milestones.map((event: Obj) => (
                  <li key={event.key}>
                    {event.label} · +
                    {Math.max(0, Math.round(event.at - b.started))} s
                  </li>
                ))}
              </ol>
            </details>
          )}
          {result?.video_sha256 && (
            <>
              <video
                controls
                playsInline
                preload="metadata"
                style={{ width: "100%", maxHeight: 460 }}
                src={"/api/benchmarks/" + task.id + "/video"}
              />
              <p>
                <a
                  download="episode.mp4"
                  href={"/api/benchmarks/" + task.id + "/video"}
                >
                  Download episode video
                </a>
              </p>
            </>
          )}
          {b.checks && (
            <div className="grid">
              {Object.entries(b.checks).map(([name, ok]) => (
                <div className="row" key={name}>
                  <span>{labels[name] || name}</span>
                  <strong className={ok ? "online" : "bad"}>
                    {ok ? "Ready" : "Check setup"}
                  </strong>
                </div>
              ))}
            </div>
          )}
          <div className="actions">
            <button onClick={() => open(task.id)}>Task details</button>
            <button onClick={() => go("Code & artifacts", task.id)}>
              Files <ArrowRight size={14} />
            </button>
            {running(task) && (
              <button onClick={() => act("tasks/" + task.id + "/cancel")}>
                Cancel benchmark
              </button>
            )}
            {task.state === "COMPLETED" &&
              (b.model_sha256 ||
                b.readiness_sha256 ||
                b.config.mode === "reach_study") && (
                <button
                  onClick={async () => {
                    try {
                      const res = await fetch(
                        "/api/benchmarks/" +
                          encodeURIComponent(task.id) +
                          "/bundle",
                      );
                      if (!res.ok) throw Error();
                      const a = document.createElement("a");
                      a.href = URL.createObjectURL(await res.blob());
                      a.download = "simulation-" + task.id + ".zip";
                      a.click();
                      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
                    } catch {
                      error(
                        "Export blocked. Check the connection and recorded simulation files.",
                      );
                    }
                  }}
                >
                  Verify & export simulation
                </button>
              )}
            {task.report && (
              <DownloadText
                text={task.report}
                filename={"benchmark-" + task.id + ".md"}
              />
            )}
          </div>
        </section>
      )}
      {result?.rows && (
        <div className="columns">
          <ArmReplay key={task.id} task={task} />
          <section className="pad">
            <h2>
              <ShieldCheck />
              Kinematics checked
            </h2>
            <p>
              Mean distance from the target over two seconds, in millimeters.
              Each final hold lasts 200 ms within a 20 mm radius.
            </p>
            <div className="scores">
              <div>
                Baseline<strong>{result.baseline.toFixed(2)}</strong>
              </div>
              <div>
                Candidate<strong>{result.candidate.toFixed(2)}</strong>
              </div>
            </div>
            <table className="measure">
              <thead>
                <tr>
                  <th>Target</th>
                  <th>Base</th>
                  <th>Test</th>
                  <th>Test held</th>
                </tr>
              </thead>
              <tbody>
                {result.rows.map((row: Obj, i: number) => (
                  <tr key={i}>
                    <td>{i + 1}</td>
                    <td>{row.baseline.mean.toFixed(1)}</td>
                    <td>{row.candidate.mean.toFixed(1)}</td>
                    <td>{row.candidate.settled ? "Yes" : "No"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p>
              MuJoCo {result.mujoco} · Python {result.python} · Damping{" "}
              {b.config.damping}
            </p>
            <a href={link(task.id, "trajectories.json") + "&download=true"}>
              Download trajectories
            </a>
          </section>
        </div>
      )}
    </>
  );
}

export function Registry() {
  const { open, experiments, error, go } = useApp();
  const [mode, pick] = useState(""),
    [offset, move] = useState(0),
    [data, set] = useState<Obj>({ items: [] }),
    [refresh, reload] = useState(0);
  const count = experiments.filter((r: Obj) => r.state === "COMPLETED").length;
  useEffect(() => {
    let current = true;
    api("policies?offset=" + offset + "&mode=" + mode)
      .then((d) => {
        if (current) set(d);
      })
      .catch(() => error("Unable to load policy registry"));
    return () => {
      current = false;
    };
  }, [mode, offset, refresh, count]);
  async function download(item: Obj) {
    try {
      const r = await fetch("/api/policies/" + encodeURIComponent(item.id));
      if (!r.ok) throw Error();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(await r.blob());
      a.download = item.path.split("/").at(-1);
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    } catch {
      error(
        "Download blocked. The checkpoint is missing, changed or unavailable.",
      );
    }
  }
  return (
    <section className="pad">
      <div className="row">
        <h2>
          <ShieldCheck />
          Policy registry
        </h2>
        <select
          aria-label="Environment filter"
          value={mode}
          onChange={(ev) => {
            move(0);
            pick(ev.target.value);
          }}
        >
          <option value="">All environments</option>
          <option value="grid">GridWorld</option>
          <option value="cartpole">CartPole</option>
        </select>
      </div>
      <p>
        Locally trained checkpoints indexed since the registry upgrade.
        Downloads verify the saved file's SHA-256. Scores use each environment’s
        own validation protocol.
      </p>
      {!data.items.length && (
        <button onClick={() => go("Research Center")}>
          Run a comparison <ArrowRight size={14} />
        </button>
      )}
      {data.items.map((p: Obj) => (
        <details key={p.id}>
          <summary>
            {p.mode === "grid" ? "GridWorld · α " + p.alpha : "CartPole · PPO"}{" "}
            · seed {p.seed} · step {p.step} · score {p.score ?? "—"} · {p.run}
          </summary>
          <p>
            Saved {new Date(p.created * 1000).toLocaleString()} ·{" "}
            {p.bytes.toLocaleString()} bytes
          </p>
          <p>Policy SHA-256 · {p.sha256}</p>
          {p.held_out != null && (
            <p>Held-out return · {p.held_out.toFixed(2)} over 25 resets</p>
          )}
          <p>Source SHA-256 · {p.source}</p>
          <div className="actions">
            <button className="primary" onClick={() => download(p)}>
              Verify & download
            </button>
            <button onClick={() => open(p.task)}>View task</button>
            {p.parent && (
              <button onClick={() => open(p.parent)}>Parent round</button>
            )}
          </div>
        </details>
      ))}
      <div className="actions">
        <button disabled={!offset} onClick={() => move(offset - 40)}>
          Previous
        </button>
        <button disabled={!data.more} onClick={() => move(offset + 40)}>
          Next
        </button>
        <button onClick={() => reload(refresh + 1)}>Refresh</button>
      </div>
    </section>
  );
}
