import { useId } from "react";
export function Bot({ worker = false }: { worker?: boolean }) {
  const k = useId().replaceAll(":", "");
  const [a, b, c, d, f] = worker
    ? ["#bcfbff", "#5de5ff", "#259ecb", "#125689", "#83efff"]
    : ["#f0eaff", "#c2aaff", "#8c64f9", "#422a9e", "#d1aaff"];
  const url = (s: string) => "url(#" + k + s + ")";
  return (
    <svg viewBox="0 0 210 175" className="bot" aria-hidden>
      <defs>
        {[
          [a, b, c],
          [c, d, "#14162f"],
          [d, b, a],
          ["#283352", "#10152c", "#050818"],
          [b, c, d],
        ].map((stops, i) => (
          <linearGradient
            key={i}
            id={k + i}
            x1="20%"
            y1="0%"
            x2="80%"
            y2="100%"
          >
            {stops.map((v, j) => (
              <stop key={j} offset={j * 0.5} stopColor={v} />
            ))}
          </linearGradient>
        ))}
        <radialGradient id={k + "light"}>
          <stop stopColor={c} stopOpacity=".7" />
          <stop offset="1" stopColor={c} stopOpacity="0" />
        </radialGradient>
        <filter id={k + "blur"} x="-100%" y="-100%" width="300%" height="300%">
          <feGaussianBlur stdDeviation="3" />
        </filter>
      </defs>
      <ellipse cx="105" cy="136" rx="105" ry="38" fill={url("light")} />
      {[0, 1, 2].map((i) => (
        <g key={i} transform={"translate(0 " + i * -5 + ")"}>
          <path
            d="M41 130 Q34 134 42 138 L94 161 Q105 166 116 161 L168 138 Q176 134 169 130 L115 108 Q105 104 95 108Z"
            fill={i === 1 ? c : "#11152a"}
            stroke={i === 1 ? b : c}
            strokeWidth={i === 1 ? 2 : 1}
          />
        </g>
      ))}
      <path
        d="M49 124L104 147L161 124L104 102Z"
        fill={url("light")}
        stroke={b}
        strokeOpacity=".5"
      />
      <ellipse
        cx="105"
        cy="122"
        rx="43"
        ry="11"
        fill={c}
        filter={url("blur")}
      />
      <g transform={worker ? "translate(210) scale(-1 1)" : ""}>
        <g stroke={d}>
          <path d="M88 91V111Q104 125 124 110V88" fill={url("1")} />
          <path
            d="M88 105Q101 117 125 105"
            fill="none"
            stroke={b}
            strokeWidth="3"
          />
        </g>
        {worker ? (
          <g transform="translate(12 2)">
            <path d="M73 44L62 19" stroke={a} strokeWidth="3" />
            <circle cx="62" cy="19" r="5" fill={b} />
          </g>
        ) : (
          <g>
            <path d="M100 39V17" stroke={c} strokeWidth="5" />
            <circle cx="100" cy="14" r="7" fill={url("0")} />
            <circle cx="98" cy="12" r="2" fill="white" />
          </g>
        )}
        <rect
          x="148"
          y="53"
          width="16"
          height="35"
          rx="8"
          fill={url("1")}
          stroke={b}
        />
        <path
          d="M48 56 Q48 35 71 31 L102 25 Q110 24 124 28 L145 35 Q158 40 158 58 V82 Q158 96 145 102 L116 113 Q107 116 91 112 L61 101 Q48 96 48 82Z"
          fill={url("1")}
          stroke={b}
          strokeWidth="1.4"
        />
        <path
          d="M51 49 Q54 35 74 32 L103 26 Q114 24 128 30L146 36Q158 41 157 58L154 70L88 76Q85 54 72 50Z"
          fill={url("0")}
        />
        <path
          d="M51 49L73 52Q88 55 88 71V108L63 100Q49 96 49 81Z"
          fill={url("4")}
        />
        <path
          d="M76 62Q77 47 93 44L135 37Q155 35 159 52V82Q159 98 144 103L108 114Q80 116 77 92Z"
          fill={url("0")}
          stroke={a}
          strokeWidth="1"
        />
        <path
          d="M84 66Q85 53 97 51L138 44Q153 43 154 56V79Q154 92 141 96L106 106Q85 109 84 90Z"
          fill={url("3")}
          stroke={d}
          strokeWidth="2.5"
        />
        <path
          d="M89 73Q87 55 99 54L137 47Q143 46 147 49L93 86Z"
          fill={a}
          opacity=".09"
        />
        {[107, 138].map((x) => (
          <g
            key={x}
            transform={"translate(" + x + " " + (x === 107 ? 78 : 71) + ")"}
          >
            <rect
              x="-5"
              y="-10"
              width="10"
              height="20"
              rx="5"
              fill={b}
              filter={url("blur")}
            />
            <rect x="-4" y="-9" width="8" height="18" rx="4" fill={f} />
            <rect x="-2" y="-7" width="4" height="13" rx="2" fill="white" />
          </g>
        ))}
        <path
          d="M119 89Q124 93 129 86"
          fill="none"
          stroke={b}
          strokeWidth="2"
          strokeLinecap="round"
        />
        <g transform="rotate(-9 54 73)">
          <rect
            x="40"
            y="55"
            width="25"
            height="39"
            rx="10"
            fill={url("1")}
            stroke={a}
          />
          <rect x="43" y="57" width="16" height="33" rx="8" fill={url("0")} />
          <rect x="48" y="65" width="6" height="18" rx="3" fill={d} />
          <rect x="50" y="67" width="2" height="12" rx="1" fill={a} />
        </g>
        <path
          d="M67 40L99 32M71 46L103 39"
          stroke="white"
          opacity=".45"
          strokeWidth="2"
          strokeLinecap="round"
        />
      </g>
    </svg>
  );
}
