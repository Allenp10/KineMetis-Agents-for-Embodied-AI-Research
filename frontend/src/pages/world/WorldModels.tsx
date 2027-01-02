import { useEffect, useMemo, useState } from "react";
import {
  ChartSpline,
  FlaskConical,
  Grid3x3,
  Pause,
  Pin,
  Play,
  Route,
  ShieldCheck,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { Empty } from "../../lib";
import {
  axisError,
  distance,
  Export,
  forecast,
  isRecorded,
  mean,
  Model,
  point,
  Point,
  predictedMap,
  reading,
  Recording,
  seenMap,
  Setup,
  Track,
  useExport,
  useForecasts,
} from "./data";
import { AgentReview, covers, useReviews } from "./AgentReview";
import { Campaigns } from "./Campaigns";
import { useSetup } from "./ideas";
import { Studies, useStudies } from "./Studies";
import { Key, Series, StepChart } from "./StepChart";
import { PatchMap, Path, Viewer } from "./Viewer";

const COLORS = { real: "#eef1fb", now: "#8f6fff", pinned: "#d98a1f" };
const GREY = "#969eb3";
const mm = (v: number) => v.toFixed(1) + " mm";
const name = (r: Recording) => "Recording " + r.name.slice(5);

function Slider({
  label,
  value,
  text,
  min,
  max,
  change,
}: {
  label: string;
  value: number;
  text: string;
  min: number;
  max: number;
  change: (v: number) => void;
}) {
  return (
    <label className="world-slider">
      <span>
        {label}
        <strong>{text}</strong>
      </span>
      <input
        type="range"
        aria-label={label}
        aria-valuetext={text}
        min={min}
        max={max}
        value={value}
        onChange={(e) => change(Number(e.target.value))}
      />
    </label>
  );
}

function Choice<T extends string | number>({
  label,
  value,
  options,
  change,
}: {
  label: string;
  value: T;
  options: { id: T; label: string }[];
  change: (v: T) => void;
}) {
  return (
    <fieldset className="world-choice">
      <legend>{label}</legend>
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          aria-pressed={o.id === value}
          className={o.id === value ? "selected" : ""}
          onClick={() => change(o.id)}
        >
          {o.label}
        </button>
      ))}
    </fieldset>
  );
}

/** Whether the winner's position reader alone could account for the lead of an encoder. */
function readers(data: Export) {
  const { reader_mm: error, mean_lead_mm: lead } = data.results[data.main];
  const won = data.models.find((m) => m.id === data.better);
  if (data.compare !== "encoder" || !won) return "";
  const other = won.id === "candidate" ? "baseline" : "candidate";
  const gap = error[other] - error[won.id];
  const start = ` The position reader for ${won.label} is`;
  if (gap <= 0)
    return `${start} no better on true frames, so it does not explain the lead.`;
  const much = gap >= Math.abs(lead) ? "enough" : "too little";
  return `${start} also ${mm(gap)} better on true frames, ${much} to explain the whole lead.`;
}

/** What the result says, in a few sentences. */
function verdict(data: Export) {
  const main = data.results[data.main];
  const [first, second] = data.models;
  if (!data.better)
    return data.compare === "actions"
      ? "The model trained on real actions was not clearly better, so this does not show that it uses the robot's actions."
      : `There is no clear winner between the model ${first.words} and the one ${second.words}.`;
  const [won, lost] =
    data.better === first.id ? [first, second] : [second, first];
  const uses =
    data.compare === "actions" && won === first
      ? ", so it does use the robot's actions"
      : "";
  return `The model ${won.words} predicted the moving bowl ${mm(Math.abs(main.mean_lead_mm))} more accurately than the one ${lost.words}, ${data.main} steps ahead. It won in all ${data.seeds.length} training runs${uses}.${readers(data)}`;
}

function Results({ data }: { data: Export }) {
  const rows = Object.entries(data.results).sort(
    (a, b) => Number(a[0]) - Number(b[0]),
  );
  const [first, second] = data.models;
  const two = data.compare === "encoder";
  // Here the reader hides most of what the models do, so their errors say little.
  const limited = rows
    .filter(
      ([, r]) =>
        Math.max(mean(r.candidate_mm), mean(r.baseline_mm)) <
        1.15 * Math.max(r.reader_mm.candidate, r.reader_mm.baseline),
    )
    .map(([h]) => h);
  return (
    <section className="pad">
      <h2>
        <ShieldCheck />
        Result across all recordings
      </h2>
      <p>{verdict(data)}</p>
      <div className="world-scroll">
        <table className="measure world-table">
          <thead>
            <tr>
              <th>Bowl error while it moves</th>
              <th>{first.label}</th>
              <th>{second.label}</th>
              <th>Lead (95% range)</th>
              <th>Bowl stays still</th>
              <th>
                {two ? "Position readers alone" : "Position reader alone"}
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([h, r]) => (
              <tr key={h} className={Number(h) === data.main ? "main" : ""}>
                <td>
                  {h} {h === "1" ? "step" : "steps"}
                  {Number(h) === data.main && " (main)"}
                </td>
                <td>{mm(mean(r.candidate_mm))}</td>
                <td>{mm(mean(r.baseline_mm))}</td>
                <td>
                  {mm(r.mean_lead_mm)}{" "}
                  <em>
                    {r.interval_over_recordings
                      .map((v) => v.toFixed(1))
                      .join(" to ")}
                  </em>
                </td>
                <td>{mm(r.stays_still_mm)}</td>
                <td>
                  {two && `${r.reader_mm.candidate.toFixed(1)} and `}
                  {mm(r.reader_mm.baseline)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        <em>
          Averages of {data.seeds.length} training runs on{" "}
          {data.recordings.length} validation recordings. Errors are per axis.
          Straight-line distances are about 1.7 times larger.
          {rows.some(([, r]) => r.mean_lead_mm < 0) &&
            ` A lead below zero means that ${second.label} did better.`}
          {!data.synthetic &&
            limited.length > 0 &&
            ` At ${limited.join(" and ")} ${limited.join() === "1" ? "step" : "steps"}, every error is about the size of the position reader's own, so it says little.`}
        </em>
      </p>
    </section>
  );
}

/** "34" or "12 and 34", for a setting that may differ between the two models. */
const both = (models: Model[], get: (m: Model) => number | undefined) =>
  [...new Set(models.map(get))]
    .map((v) => v?.toLocaleString() ?? "not recorded")
    .join(" and ");

function Evidence({
  data,
  sha,
  study,
}: {
  data: Export;
  sha: string;
  study: string;
}) {
  // A study is always reviewed before it is published.
  const reviewed = covers(useReviews()[0], sha) || !!study;
  return (
    <section className="pad">
      <h2>
        <FlaskConical />
        What this does and doesn't show
      </h2>
      <ul className="world-list">
        <li>
          One task, one camera and {data.recordings.length} recordings. The test
          recordings are sealed and never appear here.
        </li>
        <li>
          Forecasts for edited actions have not been checked in the simulator.
        </li>
        <li>Camera, lighting and object changes are not available yet.</li>
        {data.compare === "encoder" && (
          <li>
            Each encoder has its own position reader, so the errors cover
            predicting and reading positions together.
          </li>
        )}
        <li>
          {reviewed
            ? "The agent review used scripted agents. No independent AI model or person has judged this result."
            : "The engineer and supervisor agents have not reviewed this yet."}
        </li>
      </ul>
      <details>
        <summary>Evidence and file hashes</summary>
        <dl className="world-facts">
          <dt>Benchmark</dt>
          <dd>{data.benchmark}</dd>
          <dt>Task</dt>
          <dd>{data.task}</dd>
          <dt>{data.compare === "encoder" ? "Encoders" : "Encoder"}</dt>
          <dd>
            {Object.values(data.encoders).join(" and ")}, used as released
          </dd>
          <dt>World model training</dt>
          <dd>
            {both(data.models, (m) => m.recordings)} training recordings,{" "}
            {both(data.models, (m) => m.history)} past frames
            {data.models[0].updates &&
              `, ${both(data.models, (m) => m.updates)} updates`}
          </dd>
          <dt>Errors recomputed by a separate script</dt>
          <dd>
            {data.recomputed
              ? data.results[data.main].arm
                ? "Yes, for the bowl, the arm and the decision above"
                : "Yes, for the moving bowl and the decision above"
              : "No"}
          </dd>
          {Object.entries(data.hashes).map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>
                <code>{v}</code>
              </dd>
            </div>
          ))}
        </dl>
      </details>
    </section>
  );
}

function Lab({ data, study }: { data: Export; study: string }) {
  const [index, choose] = useState(0),
    [setup, set] = useState<Setup>({
      model: "candidate",
      action: "recorded",
      seed: data.seeds[0],
    }),
    [pinned, pin] = useState<Setup | null>({
      model: "baseline",
      action: "recorded",
      seed: data.seeds[0],
    }),
    [track, follow] = useState<Track>("bowl"),
    [close, zoom] = useState(true),
    [playing, play] = useState(false);
  const wanted = data.recordings[index];
  const { loaded, problem } = useForecasts(wanted, study);
  // While another recording loads, the last one stays on screen.
  const r = data.recordings.find((x) => x.name === loaded?.name) || wanted;
  const last = (x: Recording) => x.first_start + x.starts - 1;
  const before = (x: Recording) =>
    Math.min(last(x), Math.max(x.first_start, x.pickup - 5));
  // Opens where the bowl is being carried, because little moves before that.
  const carrying = (x: Recording) => Math.min(last(x), x.pickup + 15);
  const [moment, move] = useState(carrying(wanted)),
    [length, extend] = useState(Math.min(15, data.horizon)),
    [at, seek] = useState(Math.min(15, data.horizon));
  const start = Math.min(last(r), Math.max(r.first_start, moment));
  const room = Math.min(data.horizon, r.steps - 1 - start),
    steps = Math.min(length, room),
    step = Math.min(at, steps);

  useEffect(() => {
    if (!playing) return;
    if (step >= steps) {
      play(false);
      return;
    }
    const timer = setTimeout(() => seek(step + 1), 110);
    return () => clearTimeout(timer);
  }, [playing, step, steps]);

  const made = useMemo(() => {
    if (!loaded || loaded.name !== r.name) return null;
    const run = (s: Setup) =>
      forecast(data, r, loaded.paths, s, start, track).slice(0, room);
    return { now: run(setup), pinned: pinned ? run(pinned) : null };
  }, [data, loaded, r, setup, pinned, start, track, room]);

  function jump(to: number) {
    play(false);
    move(Math.min(last(r), Math.max(r.first_start, to)));
    seek(length);
  }
  const actions = data.compare === "actions";
  const model = (s: Setup) => data.models.find((m) => m.id === s.model)!;
  const label = (s: Setup) =>
    [
      actions ? "Trained on " + model(s).label.toLowerCase() : model(s).label,
      !isRecorded(s) &&
        (
          data.actions.find((a) => a.id === s.action)?.label || ""
        ).toLowerCase(),
      (s.seed !== setup.seed || s === setup) &&
        pinned?.seed !== undefined &&
        pinned.seed !== setup.seed &&
        "run " + (data.seeds.indexOf(s.seed) + 1),
    ]
      .filter(Boolean)
      .join(", ");
  const same =
    pinned &&
    pinned.model === setup.model &&
    pinned.action === setup.action &&
    pinned.seed === setup.seed;

  if (problem)
    return (
      <section className="pad">
        <p className="bad" role="alert">
          {problem}
        </p>
      </section>
    );
  if (!made || !loaded) return <Empty>Loading saved forecasts…</Empty>;

  const recorded = isRecorded(setup);
  const from = point(reading(data, r, setup, start), track);
  const real: Point[] = Array.from({ length: steps + 1 }, (_, i) =>
    point(r.positions[start + i], track),
  );
  const paths: Path[] = [];
  if (recorded)
    paths.push({ label: "Real path", color: COLORS.real, points: real });
  if (made.pinned && !same)
    paths.push({
      label: "Pinned prediction",
      color: COLORS.pinned,
      dash: "1.6 1.6",
      points: [
        point(reading(data, r, pinned!, start), track),
        ...made.pinned.slice(0, steps),
      ],
    });
  paths.push({
    label: "Prediction",
    color: COLORS.now,
    dash: "1.6 1.6",
    points: [from, ...made.now.slice(0, steps)],
  });

  const thing = track === "bowl" ? "bowl" : "gripper";
  const errors = (p: Point[]) =>
    p.map((q, i) => axisError(q, point(r.positions[start + i + 1], track)));
  const travel = (p: Point[], s: Setup) => {
    const first = point(reading(data, r, s, start), track);
    return p.map((q) => distance(q, first));
  };
  const series: Series[] = [
    {
      label: label(setup),
      color: COLORS.now,
      values: recorded ? errors(made.now) : travel(made.now, setup),
    },
  ];
  if (made.pinned && pinned && !same && (!recorded || isRecorded(pinned)))
    series.push({
      label: "Pinned: " + label(pinned),
      color: COLORS.pinned,
      values: recorded ? errors(made.pinned) : travel(made.pinned, pinned),
    });
  if (recorded) {
    const ahead = Array.from({ length: room }, (_, i) => start + i + 1);
    series.push({
      label: `If the ${thing} stayed still`,
      color: GREY,
      values: ahead.map((t) =>
        axisError(
          point(r.positions[start], track),
          point(r.positions[t], track),
        ),
      ),
    });
    series.push({
      label: "Position reader alone",
      color: GREY,
      dash: "3 4",
      values: ahead.map((t) =>
        axisError(
          point(reading(data, r, setup, t), track),
          point(r.positions[t], track),
        ),
      ),
    });
  }
  const guess = step ? made.now[step - 1] : from;
  const seconds = (n: number) => (n / data.rate_hz).toFixed(2) + " s";
  const shownFrame = recorded ? start + step : start;
  const closing = r.gripper[start] > 0 ? "close" : "open";

  return (
    <>
      <div className="columns world">
        <section className="pad">
          <div className="row">
            <h2>
              <Route />
              Where will the {thing} go?
            </h2>
            <label className="world-check">
              <input
                type="checkbox"
                checked={close}
                onChange={(e) => zoom(e.target.checked)}
              />
              Close-up
            </label>
          </div>
          <Viewer
            data={data}
            study={study}
            recording={r}
            frame={shownFrame}
            step={step}
            paths={paths}
            close={close}
          />
          <div className="world-legend">
            {paths.map((p) => (
              <span key={p.label}>
                <Key color={p.color} dash={p.dash && "4 4"} />
                {p.label}
              </span>
            ))}
            <span className="world-frame">
              Frame {shownFrame + 1} of {r.steps}
            </span>
          </div>
          <div className="world-play">
            <button
              onClick={() => {
                if (!playing && step >= steps) seek(0);
                play(!playing);
              }}
            >
              {playing ? <Pause size={15} /> : <Play size={15} />}
              {playing ? "Pause" : "Play"}
            </button>
            <Slider
              label="Time into the forecast"
              value={step}
              text={`${step} of ${steps} steps, ${seconds(step)}`}
              min={0}
              max={steps}
              change={(v) => {
                play(false);
                seek(v);
              }}
            />
          </div>
          <Slider
            label="Starting moment"
            value={start}
            text={`frame ${start + 1}, gripper set to ${closing}`}
            min={r.first_start}
            max={last(r)}
            change={jump}
          />
          <div className="world-jumps">
            <button onClick={() => jump(before(r))}>Before pickup</button>
            <button onClick={() => jump(carrying(r))}>Carrying</button>
            <button onClick={() => jump(last(r) - 10)}>Near the end</button>
          </div>
          <Slider
            label="Forecast length"
            value={steps}
            text={`${steps} ${steps === 1 ? "step" : "steps"}, ${seconds(steps)}`}
            min={1}
            max={room}
            change={(v) => {
              play(false);
              extend(v);
              seek(v);
            }}
          />
        </section>
        <div className="world-side">
          <section className="pad">
            <h2>
              <SlidersHorizontal />
              Change the forecast
            </h2>
            <label>
              Recording
              <select
                aria-label="Recording"
                value={index}
                onChange={(e) => {
                  const next = Number(e.target.value);
                  choose(next);
                  play(false);
                  move(carrying(data.recordings[next]));
                  seek(length);
                }}
              >
                {data.recordings.map((x, i) => (
                  <option key={x.name} value={i}>
                    {name(x)}
                  </option>
                ))}
              </select>
            </label>
            <Choice
              label={actions ? "World model trained on" : "World model"}
              value={setup.model}
              options={data.models}
              change={(model) => set({ ...setup, model })}
            />
            <label>
              Actions given to the model
              <select
                aria-label="Actions given to the model"
                value={setup.action}
                onChange={(e) => set({ ...setup, action: e.target.value })}
              >
                {data.actions.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.label}
                  </option>
                ))}
              </select>
            </label>
            <Choice
              label="Training run"
              value={setup.seed}
              options={data.seeds.map((s, i) => ({
                id: s,
                label: String(i + 1),
              }))}
              change={(seed) => set({ ...setup, seed })}
            />
            <Choice
              label="Follow"
              value={track}
              options={[
                { id: "bowl" as Track, label: "Bowl" },
                { id: "arm" as Track, label: "Gripper" },
              ]}
              change={follow}
            />
            <div className="actions">
              <button onClick={() => pin(setup)} disabled={!!same}>
                <Pin size={14} />
                Pin this setup
              </button>
              {pinned && (
                <button onClick={() => pin(null)}>
                  <X size={14} />
                  Clear pin
                </button>
              )}
            </div>
            <p>
              <em>
                {pinned
                  ? same
                    ? "This setup is pinned. Change one thing to compare."
                    : "Pinned: " + label(pinned) + "."
                  : "Pin a setup, then change one thing to compare the two."}
              </em>
            </p>
          </section>
          <section className="pad" aria-live="polite">
            <h2>After {seconds(step)}</h2>
            <dl className="world-facts numbers">
              <dt>Predicted movement</dt>
              <dd>{mm(distance(guess, from))}</dd>
              {recorded ? (
                <>
                  <dt>Real movement</dt>
                  <dd>{mm(distance(real[step], real[0]))}</dd>
                  <dt>Prediction error, per axis</dt>
                  <dd>{mm(axisError(guess, real[step]))}</dd>
                </>
              ) : null}
            </dl>
            {recorded ? (
              <p>
                <em>
                  Includes the position reader's own error of{" "}
                  {mm(
                    axisError(
                      point(reading(data, r, setup, start + step), track),
                      real[step],
                    ),
                  )}{" "}
                  here. A single moment can favour either model. The averages
                  are further down.
                </em>
              </p>
            ) : (
              <p className="world-note">
                These actions were never carried out from this moment, so there
                is no real path or error to compare with. This is only what the
                model predicts.
              </p>
            )}
          </section>
        </div>
      </div>
      <div className="columns world">
        <section className="pad">
          <h2>
            <ChartSpline />
            {recorded
              ? "How far off is the prediction?"
              : `How far does the model move the ${thing}?`}
          </h2>
          <StepChart
            series={series}
            step={step}
            name={
              recorded
                ? `Error of the predicted ${thing} position by steps ahead`
                : `Predicted movement of the ${thing} by steps ahead`
            }
          />
        </section>
        <section className="pad">
          <h2>
            <Grid3x3 />
            What the world model works with
          </h2>
          <div className="world-maps">
            <PatchMap
              label="Features now"
              colours={seenMap(data, r, loaded.maps, setup, start)}
            />
            <PatchMap
              label={`Predicted, ${step} ${step === 1 ? "step" : "steps"} on`}
              colours={
                !recorded
                  ? undefined
                  : step
                    ? predictedMap(data, r, loaded.maps, setup, start, step)
                    : seenMap(data, r, loaded.maps, setup, start)
              }
            />
            {recorded && (
              <PatchMap
                label={`Real, ${step} ${step === 1 ? "step" : "steps"} on`}
                colours={seenMap(data, r, loaded.maps, setup, start + step)}
              />
            )}
          </div>
          <p>
            <em>
              {data.synthetic
                ? "This data has"
                : data.encoders[model(setup).encoder] + " makes"}{" "}
              an 8×8 grid of features for each image. The world model predicts
              those features, not pictures. Similar colours mean similar
              features.
            </em>
          </p>
        </section>
      </div>
    </>
  );
}

/** The forecasts of one result, and what they show. */
function Forecasts({ study, back }: { study: string; back: () => void }) {
  const { loading, data, sha = "", problem } = useExport(study);
  const made = useStudies().find((t) => t.id === study)?.created;
  if (loading) return <Empty>Looking for saved forecasts…</Empty>;
  if (problem)
    return (
      <section className="pad">
        <p className="bad" role="alert">
          {problem}
        </p>
        {study && <button onClick={back}>Back to the saved result</button>}
      </section>
    );
  if (!data)
    return (
      <section className="pad">
        <h2>No saved forecasts yet</h2>
        <p>
          Start a study above. When it finishes, choose “Show its forecasts”.
        </p>
      </section>
    );
  return (
    <>
      {study && (
        <div className="row world-shown">
          <p>
            Showing the forecasts of the study from{" "}
            {made && new Date(made * 1000).toLocaleString()}.
          </p>
          <button onClick={back}>Back to the saved result</button>
        </div>
      )}
      {data.synthetic && (
        <p className="world-note" role="note">
          Synthetic test data. Every number below is made up.
        </p>
      )}
      <p>
        {data.synthetic
          ? "An arm carries a bowl. A small world model predicts what happens next from the arm's actions."
          : `${Object.values(data.encoders).join(" or ")} sees a robot arm pick up a bowl. A small world model then predicts what happens next from the robot's actions.`}{" "}
        Pick a moment and compare its prediction with what really happened.
      </p>
      <Lab key={sha} data={data} study={study} />
      <Results data={data} />
      {!study && <AgentReview sha={sha} />}
      <Evidence data={data} sha={sha} study={study} />
    </>
  );
}

export function WorldModels() {
  const [study, show] = useState("");
  const setup = useSetup();
  return (
    <div className="world-page">
      <Studies setup={setup} shown={study} show={show} />
      <Campaigns setup={setup} shown={study} show={show} />
      <Forecasts study={study} back={() => show("")} />
    </div>
  );
}
