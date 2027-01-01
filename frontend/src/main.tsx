import { createRoot } from "react-dom/client";
import { useEffect, useState, useRef } from "react";
import {
  LayoutDashboard,
  Bot,
  Layers3,
  MessagesSquare,
  History,
  ChartNoAxesCombined,
  FlaskConical,
  FolderCode,
  BrainCircuit,
  Settings,
  ChevronRight,
  PanelLeft,
  Plus,
  Bell,
  X,
  Box,
  ShieldCheck,
  Radio,
  ChevronsUpDown,
  Microscope,
  Orbit,
  Archive,
  Waypoints,
} from "lucide-react";
import { api, C, Obj } from "./lib";
import { Overview, Agents, Usage } from "./Overview";
import {
  Tasks,
  TaskForm,
  Details,
  HistoryPage,
  Artifacts,
  SettingsPage,
  Memory,
  Experiments,
} from "./Pages";
import "./theme.css";
import { Research } from "./pages/Research";
import { Simulation, Registry } from "./pages/Simulation";
import { WorldModels } from "./pages/world/WorldModels";
const menu: Record<string, any> = {
  "World Models": Waypoints,
  Overview: LayoutDashboard,
  Agents: Bot,
  Tasks: Layers3,
  Conversations: MessagesSquare,
  History: History,
  "Research Center": Microscope,
  "Simulation Lab": Orbit,
  "Model Registry": Archive,
  "Usage & costs": ChartNoAxesCombined,
  Experiments: FlaskConical,
  "Code & artifacts": FolderCode,
  Memory: BrainCircuit,
  Settings: Settings,
};
function App() {
  const [data, set] = useState<Obj>(),
    [events, log] = useState<Obj[]>([]),
    [page, nav] = useState("World Models"),
    [panel, show] = useState(""),
    [id, select] = useState(""),
    [err, error] = useState(""),
    [live, status] = useState(false),
    [mini, collapse] = useState(false);
  const lock = useRef<Promise<void> | null>(null);
  async function refresh() {
    if (lock.current) await lock.current;
    const fetchState = async () => {
      try {
        const d = await api("state");
        d.tasks.sort((a: Obj, b: Obj) => b.created - a.created);
        d.experiments.sort((a: Obj, b: Obj) => b.start - a.start);
        set(d);
      } catch {
        status(false);
      }
    };
    const job = fetchState();
    lock.current = job;
    await job;
    if (lock.current === job) lock.current = null;
  }
  useEffect(() => {
    let stream: EventSource,
      dirty = true,
      step = 0;
    async function init() {
      let all: Obj[] = [],
        batch: Obj[];
      do {
        batch = await api("events?after=" + (all.at(-1)?.id || 0));
        all = all.concat(batch);
      } while (batch.length === 1000);
      log(all);
      stream = new EventSource("/api/live?after=" + (all.at(-1)?.id || 0));
      stream.onmessage = (e) => {
        const v = JSON.parse(e.data);
        log((prev) => (prev.at(-1)?.id >= v.id ? prev : [...prev, v]));
        dirty = true;
      };
      stream.onopen = () => status(true);
      stream.onerror = () => status(false);
    }
    init().catch(() => error("Cannot load journal. Refresh to retry."));
    refresh();
    const timer = setInterval(() => {
      if (dirty || ++step % 6 === 0) {
        refresh();
        dirty = false;
      }
    }, 400);
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") show("");
    };
    window.addEventListener("keydown", escape);
    return () => {
      stream?.close();
      clearInterval(timer);
      window.removeEventListener("keydown", escape);
    };
  }, []);
  if (!data)
    return (
      <div className="empty">{err || "Connecting to local controller…"}</div>
    );
  const { tasks, config } = data;
  const waiting = tasks.filter(
    (t: Obj) =>
      t.state === "WAITING_FOR_HUMAN" || t.state === "BUDGET_EXCEEDED",
  );
  const mock =
    config.worker.provider === "mock" && config.supervisor.provider === "mock";
  const task = tasks.find((t: Obj) => t.id === id);
  function go(name: string, key = "") {
    nav(name);
    show("");
    select(key);
    window.scrollTo(0, 0);
  }
  function open(key: string) {
    select(key);
    show("Task details");
  }
  async function act(path: string, body: any = {}, method = "POST") {
    try {
      const result = await api(path, body, method);
      await refresh();
      return result;
    } catch (e: any) {
      error(e.message);
      return null;
    }
  }
  const button = (n: string) => {
    const Icon = menu[n];
    return (
      <button
        className={page === n ? "selected" : ""}
        onClick={() => go(n)}
        title={n}
        key={n}
      >
        <Icon size={18} />
        <span>{n}</span>
        {n === "Tasks" && !!waiting.length && <b>{waiting.length}</b>}
      </button>
    );
  };
  return (
    <C.Provider
      value={{
        ...data,
        events,
        id,
        select,
        task,
        open,
        go,
        show,
        act,
        waiting,
        mock,
        error,
        page,
      }}
    >
      <div className={"app " + (mini ? "compact" : "")}>
        <aside>
          <div className="brand">
            <svg width="34" height="35" viewBox="0 0 36 36">
              <path
                fill="#8360ff"
                d="M1 23L18 33L35 23V28L18 38L1 28Z"
                transform="translate(0 -3)"
              />
              <path fill="#b79bff" d="M1 12L18 22L35 12V17L18 27L1 17Z" />
              <path fill="#9470ff" d="M1 9L18 0L35 9L18 19Z" />
              <path fill="#cebfff" d="M18 0V19L1 9Z" />
            </svg>
            <strong>KineMetis</strong>
          </div>
          <button
            className="workspace"
            title="Project settings"
            onClick={() => go("Settings")}
          >
            <Box size={18} />
            <span>Robotics Lab</span>
            <ChevronsUpDown size={15} />
          </button>
          <nav>
            <small>Workspace</small>
            {Object.keys(menu).slice(0, 6).map(button)}
            <small>Research</small>
            {Object.keys(menu).slice(6, -1).map(button)}
          </nav>
          <div className="bottom">
            {button("Settings")}
            <div className="person">
              <b>KM</b>
              <span>
                Local operator<em>Robotics Lab</em>
              </span>
            </div>
          </div>
        </aside>
        <div className="view">
          <header>
            <button
              className="icon"
              aria-label="Toggle sidebar"
              onClick={() => collapse(!mini)}
            >
              <PanelLeft size={17} />
            </button>
            <i className="divider" />
            <span>Workspace</span>
            <ChevronRight size={14} />
            <strong>{page}</strong>
            <div className="grow" />
            <button className="plain mode" onClick={() => go("Settings")}>
              <FlaskConical size={15} />
              {mock ? "Mock mode" : "Provider settings"}
            </button>
            <span className={"online " + (live ? "" : "bad")}>
              <i />
              {live ? "Connected" : "Reconnecting"}
            </span>
            <i className="divider" />
            <button
              aria-label="Approvals"
              className="icon bell"
              onClick={() => show("Approvals")}
            >
              <Bell size={18} />
              {waiting.length > 0 && config.notifications && <i />}
            </button>
          </header>
          <main>
            {data.research_version !== 2 && (
              <section className="pad">
                <h2>Controller restart needed</h2>
                <p>
                  This dashboard is newer than the running controller. Finish or
                  pause active work, stop the old process, then relaunch
                  KineMetis and refresh to use research rounds and API
                  connections.
                </p>
              </section>
            )}
            <div className="row title">
              <h1>{page === "Overview" ? "Mission control" : page}</h1>
              <div className="grow" />
              <button className="primary" onClick={() => show("New task")}>
                <Plus size={17} />
                New task
              </button>
            </div>
            {page === "World Models" ? (
              <WorldModels />
            ) : page === "Overview" ? (
              <Overview />
            ) : page === "Agents" ? (
              <Agents />
            ) : page === "Tasks" ? (
              <Tasks />
            ) : page === "Research Center" ? (
              <Research />
            ) : page === "Simulation Lab" ? (
              <Simulation />
            ) : page === "Model Registry" ? (
              <Registry />
            ) : page === "Usage & costs" ? (
              <Usage />
            ) : page === "Experiments" ? (
              <Experiments />
            ) : page === "Memory" ? (
              <Memory />
            ) : page === "Code & artifacts" ? (
              <Artifacts />
            ) : page === "Settings" ? (
              <SettingsPage />
            ) : (
              <HistoryPage key={page} />
            )}
          </main>
        </div>
      </div>
      {panel && (
        <div
          className="shade"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) show("");
          }}
        >
          <section className="modal">
            <div className="row">
              <h2>{panel}</h2>
              <button
                className="icon"
                aria-label="Close"
                onClick={() => show("")}
              >
                <X size={20} />
              </button>
            </div>
            {panel === "Approvals" ? (
              <>
                {waiting.length === 0 && <p>No pending approvals.</p>}
                {waiting.map((t: Obj) => (
                  <button
                    key={t.id}
                    className="full"
                    onClick={() => open(t.id)}
                  >
                    <ShieldCheck size={16} />
                    {t.objective}
                  </button>
                ))}
              </>
            ) : panel === "Task details" ? (
              task ? (
                <Details />
              ) : (
                <p>Loading task…</p>
              )
            ) : (
              <TaskForm
                editing={panel === "Edit task"}
                experiment={panel === "New experiment"}
              />
            )}
          </section>
        </div>
      )}
      {err && (
        <button className="error" onClick={() => error("")}>
          {err} <X size={15} />
        </button>
      )}
    </C.Provider>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
