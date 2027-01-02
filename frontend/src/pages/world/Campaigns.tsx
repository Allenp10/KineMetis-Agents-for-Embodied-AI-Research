import { FormEvent, useState } from "react";
import { Pause, Play, Plus, Target, X } from "lucide-react";
import { Obj, running, useApp } from "../../lib";
import { ExportStudy } from "../controls";
import {
  against,
  begin,
  Compared,
  Fold,
  Idea,
  Limit,
  number,
  Option,
  Permission,
  Recordings,
  Setup,
  Shared,
  told,
  usePreview,
} from "./ideas";
import { day, open, paused, phase, Progress, time } from "./Progress";

/** What the controller says a campaign would do. */
type Plan = {
  question: string;
  tries: number;
  seeds: number[][];
  repeat_seeds: number[];
  repeat_data: string;
  /** Campaigns that already repeated something on the same kept recordings. */
  earlier: number;
  minutes: number;
  least: number;
  suggested: number;
};
/** One measured result, as the controller lists it. */
type Measured = {
  lead: number;
  interval: [number, number];
  wins: number;
  better: boolean;
};
const LONGEST = 2880;

/** Searches with a fixed number of tries, newest first. */
export function useCampaigns(): Obj[] {
  const { tasks } = useApp();
  return tasks
    .filter((t: Obj) => t.research?.study === "world_campaign")
    .sort((a: Obj, b: Obj) => b.created - a.created);
}

function outcome(t: Obj) {
  const r = t.research;
  if (t.state === "COMPLETED") {
    if (r.conclusion === "confirmed") return "Confirmed";
    return r.conclusion === "no result" ? "No result" : "Not confirmed";
  }
  if (paused(t)) return "Paused";
  if (t.state === "CANCELLED") return "Cancelled";
  if (!running(t)) return "Stopped, nothing confirmed";
  if (r.repeat) return "Repeating the best try";
  return `Try ${Math.max(1, r.tries.length)} of ${r.config.tries}`;
}

/** The studies of a campaign as rows: every try, the repeat, and the test recordings. */
function rows(r: Obj, opened: boolean) {
  const several = r.about.length > 1;
  const made = r.tries.map((x: Obj) => ({
    name: `Try ${x.number}${several ? `: ${against(x.models.models)}` : ""}`,
    found: x.result as Measured | undefined,
    said: x.status.charAt(0).toUpperCase() + x.status.slice(1),
    task: x.status.startsWith("no") && !x.result ? "" : x.task,
    number: x.number,
  }));
  const again = r.repeat;
  if (!again) return made;
  const held = (m?: Measured) =>
    m ? (m.better ? "Holds" : "Does not hold") : "No result";
  made.push({
    name: `Repeat of try ${again.number}`,
    found: again.result,
    said:
      again.status === "open" && !again.result ? "Running" : held(again.result),
  });
  if (again.test || opened)
    made.push({
      name: "Test recordings",
      found: again.test,
      said: again.status === "open" ? "Running" : held(again.test),
    });
  return made;
}

function Tries({
  r,
  opened,
  shown,
  show,
}: {
  r: Obj;
  opened: boolean;
  shown: string;
  show: (id: string) => void;
}) {
  const listed = rows(r, opened);
  const notes = [...r.tries, ...(r.repeat ? [r.repeat] : [])].filter(
    (x: Obj) => x.note,
  );
  return (
    <>
      <div className="world-scroll">
        <table className="measure world-table world-jobs">
          <thead>
            <tr>
              <th>Study</th>
              <th>Lead</th>
              <th>95% range</th>
              <th>Lower error in</th>
              <th>Result</th>
              <th>Forecasts</th>
            </tr>
          </thead>
          <tbody>
            {listed.map((x: Obj) => (
              <tr key={x.name}>
                <td>{x.name}</td>
                <td>{x.found ? `${x.found.lead.toFixed(1)} mm` : "–"}</td>
                <td>
                  {x.found
                    ? `${x.found.interval.map((v: number) => v.toFixed(1)).join(" to ")} mm`
                    : "–"}
                </td>
                <td>{x.found ? `${x.found.wins} of 3 runs` : "–"}</td>
                <td>{x.said === "Open" ? "Running" : x.said}</td>
                <td>
                  {x.task && x.found ? (
                    <button
                      aria-label={`Show the forecasts of try ${x.number}`}
                      disabled={shown === x.task}
                      onClick={() => show(x.task)}
                    >
                      {shown === x.task ? "Shown below" : "Show"}
                    </button>
                  ) : x.number ? (
                    "–"
                  ) : (
                    "Hidden"
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {notes.length > 0 && (
        <ul className="world-list">
          {notes.map((x: Obj) => (
            <li key={x.task}>
              {x === r.repeat ? "Repeat" : `Try ${x.number}`}: {x.note}
            </li>
          ))}
        </ul>
      )}
      {r.repeat && (
        <p>
          <em>
            Forecasts on kept recordings stay hidden, so that no later idea can
            be tuned to them.
          </em>
        </p>
      )}
    </>
  );
}

function Campaign({
  t,
  shown,
  show,
}: {
  t: Obj;
  shown: string;
  show: (id: string) => void;
}) {
  const { act, tasks } = useApp();
  const r = t.research,
    active = running(t);
  const command = (k: string) => act("tasks/" + t.id + "/" + k);
  const studies = tasks.filter((c: Obj) => c.research?.campaign?.id === t.id);
  const current = studies.find(open);
  const again = studies.find((c: Obj) => c.research.campaign.role === "repeat");
  const opened = !!again?.research.jobs.some((j: Obj) => j.stage === "unseal");
  return (
    <>
      {t.state === "COMPLETED" && <p>{r.finding}</p>}
      {t.state === "COMPLETED" &&
        studies.some((c: Obj) => c.research.verified?.synthetic) && (
          <p>
            <em>
              This data is made up, so the finding only shows that the app
              works.
            </em>
          </p>
        )}
      {["WAITING_FOR_HUMAN", "FAILED"].includes(t.state) && (
        <p className="bad" role="alert">
          {t.gate || "The campaign failed. Start a new one."}
        </p>
      )}
      {paused(t) && <p role="status">{t.gate || "Paused."}</p>}
      {current &&
        (current.research.jobs.length > 0 ? (
          <Progress r={current.research} />
        ) : (
          <p>{phase(current)}</p>
        ))}
      {r.tries.length > 0 && (
        <Tries r={r} opened={opened} shown={shown} show={show} />
      )}
      {r.ended && <p>{r.ended}</p>}
      <div className="actions">
        {t.state === "COMPLETED" && <ExportStudy id={t.id} />}
        {active && (
          <button onClick={() => command("pause")}>
            <Pause size={15} />
            Pause
          </button>
        )}
        {paused(t) && (
          <button className="primary" onClick={() => command("resume")}>
            <Play size={15} />
            Resume
          </button>
        )}
        {open(t) && (
          <button
            onClick={() => {
              if (
                confirm(
                  "Cancel this campaign? The running study stops too, and neither can be continued.",
                )
              )
                command("cancel");
            }}
          >
            <X size={15} />
            Cancel
          </button>
        )}
      </div>
      <details>
        <summary>Rules, fixed before the first try</summary>
        <Rules list={r.method.split("\n")} />
      </details>
    </>
  );
}

const Rules = ({ list }: { list: string[] }) => (
  <ol className="world-list">
    {list.map((rule) => (
      <li key={rule}>{rule}</li>
    ))}
  </ol>
);

const ALSO_USED = (n: number) =>
  n > 0
    ? ` ${n} earlier ${n === 1 ? "campaign" : "campaigns"} already used those. The more often recordings are used, the less they prove.`
    : "";
const needs = (p: Plan, gpu: boolean) =>
  gpu
    ? ` This needs about ${time(p.minutes * 60)} of GPU time, cooling included.`
    : ` This is made-up data that only tests the app. It takes about ${time(p.minutes * 60)} and doesn't use the GPU.`;

function NewCampaign({ options }: { options: Option[] }) {
  const { act } = useApp();
  const [id, choose] = useState(options[0].id),
    [ideas, set] = useState<Idea[]>([begin("actions", options[0])]),
    [tries, count] = useState("3"),
    [first, seed] = useState(""),
    [limit, allow] = useState<number>(),
    [agreed, agree] = useState(false),
    [busy, setBusy] = useState(false);
  const option = options.find((o) => o.id === id) || options[0];
  const change = (next: Idea[]) => {
    set(next);
    agree(false);
  };
  const wanted = {
    data: id,
    ideas: ideas.map(told),
    tries: number(tries),
    seed: number(first),
  };
  const [plan, problem] = usePreview<Plan>(
    "world-model/campaigns/preview",
    wanted,
  );
  const minutes = limit ?? plan?.suggested ?? 0;

  async function start(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    await act("world-model/campaigns", {
      ...wanted,
      gpu_minutes: option.gpu ? minutes : 0,
      allow_gpu: option.gpu && agreed,
    });
    setBusy(false);
    agree(false);
  }

  return (
    <form className="world-form" onSubmit={start}>
      <Recordings
        options={options}
        value={id}
        choose={(next) => {
          choose(next.id);
          allow(undefined);
          change(ideas.map((idea) => begin(idea.compare, next)));
        }}
      />
      <label>
        Number of tries
        <input
          type="number"
          min={1}
          max={20}
          required
          value={tries}
          onChange={(e) => {
            count(e.target.value);
            agree(false);
          }}
        />
      </label>
      {option.gpu && (
        <Limit
          minutes={minutes}
          least={plan?.least ?? 0}
          most={LONGEST}
          allow={(m) => {
            allow(m);
            agree(false);
          }}
        />
      )}
      {ideas.map((idea, i) => {
        const fields = {
          option,
          idea,
          set: (next: Idea) =>
            change(ideas.map((old, k) => (k === i ? next : old))),
          free: "Usual:",
        };
        return (
          <fieldset key={i} className="world-idea wide">
            <legend>{ideas.length > 1 ? `Idea ${i + 1}` : "Idea"}</legend>
            <div className="world-form">
              <Compared {...fields} />
            </div>
            <details>
              <summary>Shared settings</summary>
              <div className="world-form">
                <Shared {...fields} />
              </div>
            </details>
            {ideas.length > 1 && (
              <button
                type="button"
                onClick={() => change(ideas.filter((_, k) => k !== i))}
              >
                <X size={15} />
                Remove idea {i + 1}
              </button>
            )}
          </fieldset>
        );
      })}
      {ideas.length < 6 && (
        <div className="wide">
          <button
            type="button"
            onClick={() => change([...ideas, begin("history", option)])}
          >
            <Plus size={15} />
            Add another idea
          </button>
        </div>
      )}
      <details className="wide">
        <summary>More settings</summary>
        <div className="world-form">
          <label>
            First seed
            <input
              type="number"
              min={0}
              max={9999}
              placeholder="Next unused"
              value={first}
              onChange={(e) => seed(e.target.value)}
            />
          </label>
        </div>
      </details>
      {plan && (
        <p className="wide">
          <strong>{plan.question}</strong> {plan.tries}{" "}
          {plan.tries === 1 ? "try" : "tries"} with seeds {plan.seeds[0][0]} to{" "}
          {plan.seeds.at(-1)!.at(-1)}
          {ideas.length > 1 && ", with the ideas taking turns"}. The best one is
          then repeated with seeds {plan.repeat_seeds.join(", ")} on “
          {plan.repeat_data}”.{ALSO_USED(plan.earlier)}
          {needs(plan, option.gpu)}
          {option.gpu &&
            " If time runs short it makes fewer tries, because the repeat's share is kept free."}
        </p>
      )}
      {problem && (
        <p className="wide" role="status">
          {problem}
        </p>
      )}
      {option.gpu && (
        <Permission minutes={minutes} agreed={agreed} agree={agree} />
      )}
      <div className="actions wide">
        <button
          className="primary"
          disabled={busy || !plan || (option.gpu && !agreed)}
          type="submit"
        >
          <Play size={15} />
          Start campaign
        </button>
      </div>
    </form>
  );
}

/** Under a finished study that looks better: repeat it once, or the reason why not. */
export function RepeatStudy({ t, gpu }: { t: Obj; gpu: boolean }) {
  const campaigns = useCampaigns();
  const since = campaigns.find(
    (c) => c.research.config.study === t.id && c.research.repeat,
  );
  if (since)
    return (
      <p>
        {since.state === "COMPLETED"
          ? `A campaign has since repeated this study. ${since.research.conclusion === "confirmed" ? "The result was confirmed." : "The result was not confirmed."}`
          : "A campaign has used this study's one repeat."}{" "}
        See Campaigns below.
      </p>
    );
  return <OfferRepeat id={t.id} gpu={gpu} />;
}

function OfferRepeat({ id, gpu }: { id: string; gpu: boolean }) {
  const { act, tasks } = useApp();
  const [plan, problem] = usePreview<Plan>("world-model/campaigns/preview", {
    study: id,
  });
  const [limit, allow] = useState<number>(),
    [agreed, agree] = useState(false),
    [busy, setBusy] = useState(false);
  if (problem) return <p>{problem}</p>;
  if (!plan) return null;
  const minutes = limit ?? plan.suggested;
  const waits = tasks.some(
    (t: Obj) =>
      ["world_study", "world_campaign"].includes(t.research?.study) && open(t),
  );
  return (
    <details>
      <summary>Repeat it on new recordings</summary>
      <form
        className="world-form"
        onSubmit={async (event) => {
          event.preventDefault();
          setBusy(true);
          await act("world-model/campaigns", {
            study: id,
            gpu_minutes: gpu ? minutes : 0,
            allow_gpu: gpu && agreed,
          });
          setBusy(false);
        }}
      >
        <p className="wide">
          This shows whether the result holds. The same settings run once more
          with seeds {plan.repeat_seeds.join(", ")} on “{plan.repeat_data}”,
          which no search used.{ALSO_USED(plan.earlier)} A study gets only one
          repeat.{needs(plan, gpu)}
        </p>
        {gpu && (
          <Limit
            minutes={minutes}
            least={plan.least}
            most={LONGEST}
            allow={(m) => {
              allow(m);
              agree(false);
            }}
          />
        )}
        {gpu && <Permission minutes={minutes} agreed={agreed} agree={agree} />}
        <div className="actions wide">
          <button
            className="primary"
            disabled={busy || waits || (gpu && !agreed)}
            type="submit"
          >
            <Play size={15} />
            Repeat once
          </button>
        </div>
      </form>
    </details>
  );
}

export function Campaigns({
  setup,
  shown,
  show,
}: {
  setup?: Setup;
  shown: string;
  show: (id: string) => void;
}) {
  const { tasks } = useApp();
  const campaigns = useCampaigns();
  const [latest, ...earlier] = campaigns;
  const busy = tasks.some(
    (t: Obj) =>
      ["world_study", "world_campaign"].includes(t.research?.study) && open(t),
  );
  const options = setup?.options.filter((o) => o.repeat) || [];
  const real = setup?.options.filter((o) => !o.synthetic && !o.repeat) || [];
  const title = (t: Obj) => {
    const { config, about } = t.research;
    const data = setup?.options.find((o) => o.id === config.data)?.label;
    const what =
      about.length > 1 ? `${about.length} ideas` : against(about[0].models);
    return `${data || "Campaign"}: ${what}`;
  };
  return (
    <section className="pad world-campaigns">
      <div className="row">
        <h2>
          <Target />
          Campaigns
        </h2>
        {latest && (
          <span className="status" role="status">
            {outcome(latest)}
          </span>
        )}
      </div>
      {latest ? (
        <>
          <p>
            <strong>{title(latest)}</strong>{" "}
            <em>
              {day(latest.created)} ·{" "}
              {latest.research.config.study
                ? "one repeat of a finished study"
                : `${latest.research.config.tries} ${latest.research.config.tries === 1 ? "try" : "tries"}, then one repeat`}
            </em>
          </p>
          <Campaign key={latest.id} t={latest} shown={shown} show={show} />
        </>
      ) : (
        <p>
          One good result can be luck, and the more you try, the more likely
          that is. A campaign counts every try, then repeats only the best one
          on recordings that no search used. It says “confirmed” only if the
          result holds there.
        </p>
      )}
      {earlier.length > 0 && (
        <details>
          <summary>Earlier campaigns ({earlier.length})</summary>
          <ul className="world-list">
            {earlier.map((t) => (
              <li key={t.id}>
                {title(t)}, {day(t.created)}. {outcome(t)}.{" "}
                {t.state === "COMPLETED" && t.research.finding}
              </li>
            ))}
          </ul>
        </details>
      )}
      {!busy && setup?.available && options.length > 0 && (
        <Fold title="New campaign">
          {real.length > 0 && (
            <p>
              <em>
                {real.map((o) => o.label).join(", ")} can't be chosen yet. There
                is no second set of those recordings to repeat on.
              </em>
            </p>
          )}
          <NewCampaign options={options} />
          <details>
            <summary>The rules</summary>
            <Rules list={setup.rules} />
          </details>
        </Fold>
      )}
    </section>
  );
}
