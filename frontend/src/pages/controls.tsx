import { Download } from "lucide-react";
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
