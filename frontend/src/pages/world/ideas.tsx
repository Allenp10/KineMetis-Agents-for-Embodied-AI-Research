import { ReactNode, useEffect, useState } from "react";
import { api, Obj } from "../../lib";

export type Key = "encoder" | "history" | "updates" | "recordings";
export type Option = {
  id: string;
  label: string;
  synthetic: boolean;
  gpu: boolean;
  /** True if there is a second set that a campaign can repeat on. */
  repeat: boolean;
  encoders: { id: string; label: string }[];
  usual: Record<Key, string | number>;
  limits: Record<Exclude<Key, "encoder">, [number, number]>;
};
/** What the controller offers. */
export type Setup = { available: boolean; options: Option[]; rules: string[] };
/** One change to test. Empty settings keep their usual value or are left to the agents. */
export type Idea = {
  compare: "actions" | Key;
  chosen: Partial<Record<Key | "candidate", string>>;
};

export const SETTINGS: { id: Key; label: string; compare: string }[] = [
  { id: "encoder", label: "Encoder", compare: "Two encoders" },
  {
    id: "history",
    label: "Past frames the model sees",
    compare: "Two numbers of past frames",
  },
  {
    id: "updates",
    label: "Training updates",
    compare: "Two training lengths",
  },
  {
    id: "recordings",
    label: "Training recordings",
    compare: "Two amounts of training data",
  },
];
/** Both versions in one phrase, such as "Real actions against shuffled actions". */
export const against = ([first, second]: string[]) =>
  `${first} against ${second.replace("Shuffled", "shuffled")}`;
/** A whole number, or nothing if the field is empty. */
export const number = (value = "") =>
  value.trim() ? Number(value) : undefined;
export function useSetup() {
  const [setup, load] = useState<Setup>();
  useEffect(() => {
    Promise.all([api("world-model/studies"), api("world-model/campaigns")])
      .then(([studies, campaigns]) => load({ ...studies, ...campaigns }))
      .catch(() => {});
  }, []);
  return setup;
}

/** What the controller says a request would do, shortly after the request stops changing. */
export function usePreview<T>(path: string, body: Obj): [T?, string?] {
  const [answer, set] = useState<[T?, string?]>([]);
  const key = JSON.stringify(body);
  useEffect(() => {
    let current = true;
    const timer = setTimeout(() => {
      api(path, body)
        .then((p) => current && set([p]))
        .catch((e: Error) => current && set([undefined, e.message]));
    }, 200);
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [path, key]);
  return answer;
}

/** Details that are made when they are first opened, so a closed form asks for nothing. */
export function Fold({
  title,
  children,
}: {
  title: string;
  children: ReactNode;
}) {
  const [seen, see] = useState(false);
  return (
    <details onToggle={(e) => e.currentTarget.open && see(true)}>
      <summary>{title}</summary>
      {seen && children}
    </details>
  );
}

/** The first values of a comparison: the usual setting against another one. */
export function begin(compare: Idea["compare"], option: Option): Idea {
  if (compare === "actions") return { compare, chosen: {} };
  const usual = String(option.usual[compare]);
  const other =
    compare === "encoder"
      ? option.encoders.find((e) => e.id !== usual)?.id || usual
      : "";
  return { compare, chosen: { [compare]: usual, candidate: other } };
}

/** An idea as the controller wants it. */
export function told({ compare, chosen }: Idea) {
  return {
    compare,
    candidate:
      compare === "actions"
        ? undefined
        : compare === "encoder"
          ? chosen.candidate
          : number(chosen.candidate),
    encoder: chosen.encoder || undefined,
    history: number(chosen.history),
    updates: number(chosen.updates),
    recordings: number(chosen.recordings),
  };
}

type Fields = {
  option: Option;
  idea: Idea;
  set: (idea: Idea) => void;
  /** What an empty setting means, before its usual value. */
  free: string;
};

/** One setting. It may only be left empty if it is not the compared one. */
function Field({
  option,
  idea,
  set,
  free,
  setting,
  name,
  value,
}: Fields & { setting: Key; name: string; value: Key | "candidate" }) {
  const optional = value !== "candidate" && setting !== idea.compare;
  const usual = option.usual[setting];
  const empty = `${free} ${
    option.encoders.find((e) => e.id === usual)?.label || usual.toLocaleString()
  }`;
  const change = (next: string) =>
    set({ ...idea, chosen: { ...idea.chosen, [value]: next } });
  if (setting === "encoder")
    return (
      <label>
        {name}
        <select
          aria-label={name}
          value={idea.chosen[value] || ""}
          onChange={(e) => change(e.target.value)}
        >
          {optional && <option value="">{empty}</option>}
          {option.encoders.map((e) => (
            <option key={e.id} value={e.id}>
              {e.label}
            </option>
          ))}
        </select>
      </label>
    );
  const [least, most] = option.limits[setting];
  return (
    <label>
      {name}
      <input
        type="number"
        min={least}
        max={most}
        required={!optional}
        placeholder={optional ? empty : `${least} to ${most}`}
        value={idea.chosen[value] || ""}
        onChange={(e) => change(e.target.value)}
      />
    </label>
  );
}

/** What is compared, and the two values. */
export function Compared(fields: Fields) {
  const { option, idea, set } = fields;
  const about = SETTINGS.find((s) => s.id === idea.compare);
  return (
    <>
      <label>
        Compare
        <select
          aria-label="Compare"
          value={idea.compare}
          onChange={(e) =>
            set(begin(e.target.value as Idea["compare"], option))
          }
        >
          <option value="actions">Real and shuffled actions</option>
          {SETTINGS.map((s) => (
            <option key={s.id} value={s.id}>
              {s.compare}
            </option>
          ))}
        </select>
      </label>
      {about && (
        <>
          <Field
            {...fields}
            setting={about.id}
            name="New version"
            value="candidate"
          />
          <Field
            {...fields}
            setting={about.id}
            name="Compared with"
            value={about.id}
          />
        </>
      )}
    </>
  );
}

/** The settings that both versions share. */
export function Shared(fields: Fields) {
  return (
    <>
      {SETTINGS.filter((s) => s.id !== fields.idea.compare).map((s) => (
        <Field
          key={s.id}
          {...fields}
          setting={s.id}
          name={s.label}
          value={s.id}
        />
      ))}
    </>
  );
}

export function Recordings({
  options,
  value,
  choose,
}: {
  options: Option[];
  value: string;
  choose: (option: Option) => void;
}) {
  return (
    <label>
      Recordings
      <select
        aria-label="Recordings"
        value={value}
        onChange={(e) => choose(options.find((o) => o.id === e.target.value)!)}
      >
        {options.map((o) => (
          <option key={o.id} value={o.id}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

/** The operator's permission. Changing the limit takes it back. */
export function Limit({
  minutes,
  least,
  most,
  allow,
}: {
  minutes: number;
  least: number;
  most: number;
  allow: (minutes: number) => void;
}) {
  return (
    <label>
      GPU limit in minutes
      <input
        type="number"
        min={least}
        max={most}
        required
        value={minutes}
        onChange={(e) => allow(Number(e.target.value))}
      />
    </label>
  );
}

export function Permission({
  minutes,
  agreed,
  agree,
}: {
  minutes: number;
  agreed: boolean;
  agree: (yes: boolean) => void;
}) {
  return (
    <label className="world-check wide">
      <input
        type="checkbox"
        checked={agreed}
        onChange={(e) => agree(e.target.checked)}
      />
      Allow up to {minutes} minutes of GPU time
    </label>
  );
}
