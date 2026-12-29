import { useState, useEffect } from "react";

import { api, useApp, Obj, name, Code, json } from "../lib";
export function SettingsPage() {
  const { config, act, error, capabilities, tools } = useApp(),
    [draft, set] = useState(json(config)),
    [saved, done] = useState(false);
  const [runtime, update] = useState<Obj>();
  const inspect = () =>
    api("runtime")
      .then(update)
      .catch(() => error("Local runtime check failed"));
  useEffect(() => {
    inspect();
  }, []);
  function localPreset() {
    if (!runtime?.models.length) return;
    const c = JSON.parse(json(config));
    const worker = runtime.models.includes("qwen3.5:4b")
      ? "qwen3.5:4b"
      : runtime.models[0];
    const supervisor = runtime.models.includes("qwen3.5:9b")
      ? "qwen3.5:9b"
      : worker;
    for (const role of ["worker", "supervisor"]) {
      Object.assign(c[role], {
        provider: "ollama",
        model: role === "worker" ? worker : supervisor,
        url: "http://127.0.0.1:11434/v1",
        timeout: 300,
        temperature: 0.1,
        effort: null,
        json_mode: true,
        retries: 1,
        context: 24576,
        output: 3072,
      });
    }
    c.concurrency = 1;
    set(json(c));
    done(false);
  }
  let parsed: Obj | null = null;
  try {
    parsed = JSON.parse(draft);
  } catch {}
  function patch(role: string, key: string, value: string) {
    if (!parsed) return;
    parsed[role][key] = value;
    if (key === "provider") parsed[role].url = "";
    set(json(parsed));
    done(false);
  }
  function preset(live: boolean) {
    const c = JSON.parse(json(config));
    Object.assign(c.worker, {
      provider: live ? "openai" : "mock",
      model: live ? "gpt-6.3-astra" : "offline",
      url: "",
    });
    Object.assign(c.supervisor, {
      provider: live ? "deepseek" : "mock",
      model: live ? "deepseek-v4-pro" : "offline",
      url: "",
    });
    set(json(c));
    done(false);
  }
  return (
    <div className="columns">
      <section className="pad">
        <h2>Controller configuration</h2>
        <p>
          Pause all active tasks before changing settings. API keys belong in
          the server environment only.
        </p>
        <div className="actions">
          <button onClick={() => preset(false)}>Mock pair</button>
          <button onClick={localPreset} disabled={!runtime?.models?.length}>
            Ollama pair
          </button>
          <button onClick={() => preset(true)}>Astra + DeepSeek preset</button>
        </div>
        {["worker", "supervisor"].map(
          (r) =>
            parsed?.[r] && (
              <details key={r} open>
                <summary>{name(r)}</summary>
                <div className="grid">
                  <label>
                    Provider
                    <select
                      value={parsed[r].provider}
                      onChange={(e) => patch(r, "provider", e.target.value)}
                    >
                      {[
                        "mock",
                        "openai",
                        "deepseek",
                        "ollama",
                        "vllm",
                        "compatible",
                      ].map((p) => (
                        <option key={p}>{p}</option>
                      ))}
                    </select>
                  </label>
                  <label>
                    Model
                    <input
                      value={parsed[r].model || ""}
                      onChange={(e) => patch(r, "model", e.target.value)}
                    />
                  </label>
                </div>
                {["compatible", "ollama", "vllm"].includes(
                  parsed[r].provider,
                ) && (
                  <label>
                    Base URL
                    <input
                      value={parsed[r].url || ""}
                      onChange={(e) => patch(r, "url", e.target.value)}
                    />
                  </label>
                )}
                <label>
                  System prompt
                  <textarea
                    value={parsed[r].prompt || ""}
                    onChange={(e) => patch(r, "prompt", e.target.value)}
                  />
                </label>
              </details>
            ),
        )}
        <details>
          <summary>Advanced JSON · budgets, limits, pricing and tools</summary>
          <textarea
            className="editor"
            spellCheck={false}
            value={draft}
            onChange={(e) => {
              set(e.target.value);
              done(false);
            }}
          />
        </details>
        <button
          className="primary"
          onClick={async () => {
            try {
              const cfg = JSON.parse(draft);
              if (
                [cfg.worker, cfg.supervisor].some(
                  (a) => a.provider !== "mock",
                ) &&
                !confirm(
                  "Enable live model requests? Resumed or new tasks may incur charges.",
                )
              )
                return;
              if (await act("settings", cfg, "PUT")) done(true);
            } catch {
              error("Check the JSON syntax");
            }
          }}
        >
          {saved ? "Saved" : "Save configuration"}
        </button>
      </section>
      <section className="pad">
        <div className="row">
          <h2>Local setup</h2>
          <button onClick={inspect}>Refresh</button>
        </div>
        {runtime ? (
          <>
            <p>
              CartPole PPO ·{" "}
              {runtime.cartpole ? "Ready on CPU" : "Optional packages missing"}
            </p>
            <p>
              Ollama ·{" "}
              {runtime.ollama
                ? runtime.models.join(", ") || "No local models"
                : "Offline"}
            </p>
            <p>OpenAI · {runtime.openai ? "Key configured" : "No key"}</p>
            <p>DeepSeek · {runtime.deepseek ? "Key configured" : "No key"}</p>
          </>
        ) : (
          <p>Checking local services…</p>
        )}
        <h2>Execution policy</h2>
        <p>Simulation only · {config.execution} execution</p>
        <p>
          Use DATA_DIR on the server to select the project directory. Pricing
          arrays are USD per million input, cached input and output tokens.
        </p>
        <h3>Provider capabilities</h3>
        <Code text={json(capabilities)} />
        <details>
          <summary>Registered tools</summary>
          <Code text={json(tools)} />
        </details>
      </section>
    </div>
  );
}
