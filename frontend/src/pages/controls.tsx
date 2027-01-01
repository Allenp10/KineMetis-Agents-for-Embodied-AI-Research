import { Download } from "lucide-react";
import { useApp } from "../lib";
export const fields = (f: FormData) => Object.fromEntries(f.entries());
export function Numeric({
  label,
  k,
  v,
  min = 0,
  max,
  step = 1,
}: {
  label: string;
  k: string;
  v: number;
  min?: number;
  max?: number;
  step?: number;
}) {
  return (
    <label>
      {label}
      <input
        name={k}
        type="number"
        min={min}
        max={max}
        step={step}
        defaultValue={v}
        required
      />
    </label>
  );
}
export function DownloadText({
  text,
  filename,
}: {
  text: string;
  filename: string;
}) {
  return (
    <button
      onClick={() => {
        let a = document.createElement("a");
        a.href = URL.createObjectURL(new Blob([text]));
        a.download = filename;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 500);
      }}
    >
      <Download size={15} />
      Export
    </button>
  );
}
/** Repeats every check on the server, then saves the evidence. */
export function ExportStudy({ id }: { id: string }) {
  const { error } = useApp();
  return (
    <button
      onClick={async () => {
        try {
          const response = await fetch(
            "/api/research/" + encodeURIComponent(id) + "/bundle",
          );
          if (!response.ok) throw Error();
          const a = document.createElement("a");
          a.href = URL.createObjectURL(await response.blob());
          a.download = "research-" + id + ".zip";
          a.click();
          setTimeout(() => URL.revokeObjectURL(a.href), 2000);
        } catch {
          error(
            "Could not export the study. Check the connection and the original evidence files.",
          );
        }
      }}
    >
      <Download size={15} />
      Verify & export ZIP
    </button>
  );
}
