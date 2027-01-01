import { useState, useEffect } from "react";

import { api, useApp, Obj, name, Code, json } from "../lib";
export function SettingsPage() {
  const { config, act, error, capabilities, tools, research_version } =
      useApp(),
    [draft, set] = useState(json(config)),
    [saved, done] = useState(false);
  const [runtime, update] = useState<Obj>();
  const [catalogs, setCatalogs] = useState<Record<string, string[]>>({});
  const [loading, setLoading] = useState("");
  const [picker, setPicker] = useState("");
  const [query, search] = useState("");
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
        retries: role === "worker" ? 3 : 2,
        context: 8192,
        max_context: null,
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
    if (key === "provider")
      Object.assign(parsed[role], {
        url: "",
        model: value === "mock" ? "offline" : "",
        max_context: null,
        effort: null,
      });
    set(json(parsed));
    done(false);
  }
  async function discover(provider: string, input: HTMLInputElement) {
    if (!research_version) return error("Restart the controller first.");
    const key = input.value.trim();
    input.value = "";
    setLoading(provider);
    try {
      const data = await api(
        "providers/" + provider + "/models",
        key ? { key } : {},
      );
      setCatalogs((prev) => ({ ...prev, [provider]: data.models }));
      update((prev) => ({
        ...prev,
        [provider]: true,
        session_keys: data.session
          ? [...new Set([...(prev?.session_keys || []), provider])]
          : prev?.session_keys,
      }));
      if (parsed) {
        const role = provider === "openai" ? "worker" : "supervisor";
        const existing = ["worker", "supervisor"].find(
          (k) => parsed?.[k]?.provider === provider,
        );
        showModels(existing || role, provider);
      }
    } catch {
      error(
        "Could not load models. Check hosted access, the provider key and your connection.",
      );
    } finally {
      setLoading("");
    }
  }
  function showModels(role: string, provider: string) {
    search("");
    setPicker(role + " " + provider);
  }
  const [pickRole, pickProvider] = picker.split(" ");
  const choices =
    pickProvider === "ollama" ? runtime?.models : catalogs[pickProvider];
  function selectModel(model: string) {
    if (!parsed) return;
    if (parsed[pickRole].provider !== pickProvider)
      resetProfile(parsed[pickRole], pickProvider, model);
    else parsed[pickRole].model = model;
    set(json(parsed));
    done(false);
    setPicker("");
  }
  function resetProfile(agent: Obj, provider: string, model: string) {
    Object.assign(agent, {
      provider,
      model,
      url: "",
      temperature: null,
      effort: null,
      context: 32000,
      max_context: null,
      output: 4096,
      timeout: 180,
      retries: 1,
      json_mode: true,
      stream_usage: true,
    });
  }
  function preset(live: boolean) {
    const c = JSON.parse(json(parsed || config));
    resetProfile(
      c.worker,
      live ? "openai" : "mock",
      live ? "gpt-6.3-astra" : "offline",
    );
    resetProfile(
      c.supervisor,
      live ? "deepseek" : "mock",
      live ? "deepseek-v4-pro" : "offline",
    );
    set(json(c));
    done(false);
  }
  return (
    <div className="columns">
      <section className="pad">
        <h2>Controller configuration</h2>
        <p>
          Pause active tasks before changing settings. Load a provider's model
          list on the right or use a preset. Choose a text model compatible with
          the role's API.
        </p>
        <div className="actions">
          <button onClick={() => preset(false)}>Mock pair</button>
          <button onClick={localPreset} disabled={!runtime?.models?.length}>
            Ollama pair
          </button>
          <button
            disabled={!runtime?.hosted_enabled}
            onClick={() => preset(true)}
          >
            Astra + DeepSeek preset
          </button>
        </div>
        {!runtime?.hosted_enabled && (
          <p>
            Hosted models are off. Restart with{" "}
            <code>.\scripts\start.ps1 -AllowHosted</code> on Windows or set
            KINEMETIS_ALLOW_HOSTED=1 on the server.
          </p>
        )}
        {parsed && (
          <label>
            Custom commands
            <select
              value={parsed.execution}
              onChange={(e) => {
                set(json({ ...parsed, execution: e.target.value }));
                done(false);
              }}
            >
              <option value="disabled">
                Disabled · built-in simulations only
              </option>
              <option value="docker">Docker · isolated runner required</option>
              <option value="host" disabled={!runtime?.host_enabled}>
                Host · full operator privileges
              </option>
            </select>
          </label>
        )}
        {parsed?.execution === "host" && (
          <p>
            Approved commands can access your files, network, credentials and
            devices. Only use trusted code.
          </p>
        )}
        {["worker", "supervisor"].map(
          (r) =>
            parsed?.[r] && (
              <details key={r} open>
                <summary>
                  {r === "worker" ? "Engineer · Worker" : "Supervisor"}
                </summary>
                <div className="grid">
                  <label>
                    Provider
                    <select
                      aria-label={r + " provider"}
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
                      aria-label={r + " model"}
                      value={parsed[r].model || ""}
                      onChange={(e) => patch(r, "model", e.target.value)}
                    />
                  </label>
                </div>
                {!!(
                  parsed[r].provider === "ollama"
                    ? runtime?.models
                    : catalogs[parsed[r].provider]
                )?.length && (
                  <button
                    type="button"
                    onClick={() => showModels(r, parsed![r].provider)}
                  >
                    Choose {r === "worker" ? "engineer" : "supervisor"} model
                  </button>
                )}
                {["openai", "deepseek", "compatible"].includes(
                  parsed[r].provider,
                ) &&
                  parsed[r].model && (
                    <div>
                      <p>
                        Estimated USD per million tokens · verify before use
                      </p>
                      <div className="actions">
                        {["Input", "Cached input", "Output"].map((label, i) => (
                          <label key={label}>
                            {label}
                            <input
                              style={{ width: 104 }}
                              type="number"
                              step="any"
                              min={0}
                              required
                              value={
                                parsed!.prices?.[parsed![r].model]?.[i] ?? ""
                              }
                              onChange={(ev) => {
                                const cfg = JSON.parse(draft),
                                  id = cfg[r].model;
                                const prices = Array.isArray(cfg.prices[id])
                                  ? [...cfg.prices[id]]
                                  : [null, null, null];
                                prices[i] =
                                  ev.target.value === ""
                                    ? null
                                    : ev.target.valueAsNumber;
                                cfg.prices = { ...cfg.prices, [id]: prices };
                                set(json(cfg));
                                done(false);
                              }}
                            />
                          </label>
                        ))}
                      </div>
                    </div>
                  )}
                {["compatible", "ollama", "vllm"].includes(
                  parsed[r].provider,
                ) && (
                  <label>
                    Base URL
                    {parsed[r].provider === "compatible" && (
                      <small>
                        Must match KINEMETIS_COMPATIBLE_URL on the controller.
                      </small>
                    )}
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
              for (const a of [cfg.worker, cfg.supervisor]) {
                if (
                  ["openai", "deepseek"].includes(a.provider) &&
                  !runtime?.[a.provider]
                )
                  return error("Connect the provider key first.");
                if (["openai", "deepseek", "compatible"].includes(a.provider)) {
                  const rates = cfg.prices[a.model];
                  if (
                    !Array.isArray(rates) ||
                    rates.length !== 3 ||
                    rates.some((x) => !Number.isFinite(x) || x < 0) ||
                    !Math.max(...rates)
                  )
                    return error(
                      "Enter input, cached input and output rates for " +
                        a.model,
                    );
                }
              }
              if (
                cfg.execution === "host" &&
                config.execution !== "host" &&
                !confirm(
                  "Allow approved custom commands to run with your OS privileges?",
                )
              )
                return;
              if (
                [cfg.worker, cfg.supervisor].some(
                  (a) => a.provider !== "mock",
                ) &&
                !confirm(
                  "Send objectives, instructions, memory, workspace excerpts and tool results to the selected models? New and resumed tasks may incur charges.",
                )
              )
                return;
              const savedConfig = await act("settings", cfg, "PUT");
              if (savedConfig) {
                set(json(savedConfig));
                done(true);
              }
            } catch {
              error("Check the JSON syntax");
            }
          }}
        >
          {saved ? "Saved" : "Save configuration"}
        </button>
      </section>
      <section className="pad">
        <h2>API connections</h2>
        <p>
          Keys entered here stay in controller memory until removed or
          restarted. Load models contacts only the selected provider's catalog.
          No generation is requested.
        </p>
        {["openai", "deepseek"].map((p) => {
          const label = p === "openai" ? "OpenAI" : "DeepSeek";
          const session = runtime?.session_keys?.includes(p);
          return (
            <form
              key={p}
              onSubmit={(ev) => {
                ev.preventDefault();
                discover(
                  p,
                  ev.currentTarget.elements.namedItem(
                    "key",
                  ) as HTMLInputElement,
                );
              }}
            >
              <label>
                {label} API key
                <input
                  type="password"
                  name="key"
                  autoComplete="off"
                  disabled={!runtime?.hosted_enabled || !!loading}
                  placeholder={
                    session
                      ? "Session key connected"
                      : runtime?.[p]
                        ? "Server key configured"
                        : "Paste a key"
                  }
                  required={!runtime?.[p]}
                />
              </label>
              <div className="actions">
                <button
                  className="primary"
                  disabled={!runtime?.hosted_enabled || !!loading}
                >
                  {loading === p ? "Loading…" : "Load " + label + " models"}
                </button>
                {catalogs[p] && <time>{catalogs[p].length} models</time>}
                {session && (
                  <button
                    type="button"
                    onClick={async () => {
                      if (await act("providers/" + p + "/key", {}, "DELETE")) {
                        setCatalogs((prev) => ({ ...prev, [p]: [] }));
                        inspect();
                      }
                    }}
                  >
                    Forget session key
                  </button>
                )}
              </div>
            </form>
          );
        })}
        {picker && (
          <div
            className="shade"
            onKeyDown={(e) => {
              if (e.key === "Escape") setPicker("");
            }}
          >
            <section
              role="dialog"
              aria-modal="true"
              aria-label="Choose model"
              className="modal"
            >
              <div className="row">
                <h2>
                  Choose {pickRole === "worker" ? "engineer" : "supervisor"}{" "}
                  model
                </h2>
                <button onClick={() => setPicker("")}>Close</button>
              </div>
              <p>
                {pickProvider} ·{" "}
                {pickProvider === "openai"
                  ? "Responses"
                  : pickProvider === "deepseek"
                    ? "Chat completions"
                    : "Local chat"}{" "}
                · Check model compatibility before saving.
              </p>
              <label>
                Filter by model ID
                <input
                  autoFocus
                  value={query}
                  onChange={(ev) => search(ev.target.value)}
                />
              </label>
              {choices
                ?.filter((m: string) =>
                  m.toLowerCase().includes(query.toLowerCase()),
                )
                .map((m: string) => (
                  <button
                    key={m}
                    className="full row"
                    onClick={() => selectModel(m)}
                  >
                    {m}
                    <time>
                      {parsed?.prices?.[m]
                        ? "Rates available"
                        : pickProvider === "ollama"
                          ? "Local"
                          : "Enter rates"}
                    </time>
                  </button>
                ))}
            </section>
          </div>
        )}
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
            {["worker", "supervisor"].map((role) => {
              const agent = parsed?.[role];
              if (agent?.provider !== "ollama") return null;
              const loaded = runtime.contexts?.[agent.model];
              return (
                <p key={role}>
                  {name(role)} · {agent.context} context tokens requested
                  {loaded
                    ? ` · ${loaded} loaded`
                    : " · no active context reported"}
                  <br />
                  {agent.output} output tokens · {agent.retries} retries
                </p>
              );
            })}
            {parsed &&
              [parsed.worker, parsed.supervisor].some(
                (agent) => agent?.provider === "ollama",
              ) && (
                <p>
                  The Ollama preset runs one request at a time. Recovery keeps
                  the full objective and instructions. Set max_context in
                  Advanced JSON only after testing a larger window.
                </p>
              )}
            <p>OpenAI · {runtime.openai ? "Key configured" : "No key"}</p>
            <p>DeepSeek · {runtime.deepseek ? "Key configured" : "No key"}</p>
          </>
        ) : (
          <p>Checking local services…</p>
        )}
        <h2>Execution policy</h2>
        <p>Custom commands · {config.execution}</p>
        <p>
          Built-in navigation and training run locally. Custom commands always
          need approval. Host execution also requires KINEMETIS_ALLOW_HOST=1 and
          a server restart.
        </p>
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
