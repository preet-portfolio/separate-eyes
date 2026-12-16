"use client";

import { type KeyboardEvent, type PointerEvent, useEffect, useLayoutEffect, useRef, useState } from "react";
import type { Design, Finished } from "@/lib/results";

const SHAPE: Record<Design, (x: number, y: number) => string> = {
  encoder: (x, y) => `M${x - 5} ${y}a5 5 0 1 0 10 0a5 5 0 1 0 -10 0z`,
  encoder_free: (x, y) => `M${x - 5} ${y - 5}h10v10h-10z`,
  in_fusion: (x, y) => `M${x - 6} ${y - 5}h12l-6 11z`,
};
const colour = (d: Design) => `var(--color-${d})`;

const move = (d: string) => ({ d, style: { d: `path("${d}")` } }); // the attribute draws it, the style lets it move

export function Mark({ design, x, y, ring = false }: { design: Design; x: number; y: number; ring?: boolean }) {
  return <path d={SHAPE[design](0, 0)} style={{ transform: `translate(${x}px, ${y}px)` }} fill={colour(design)} {...(ring && { stroke: "var(--color-page)", strokeWidth: 2, paintOrder: "stroke" })} />;
}

const H = 340;
const TOP = 14;
const BOTTOM = 46;
const LEFT = 44;

/** Score against training compute, one line per design, with values on hover or with the arrow keys. */
export function Chart({ t, measure, names, label, fluid }: { fluid: boolean; t: Finished; measure: string; names: Record<Design, string>; label: string }) {
  const box = useRef<HTMLDivElement>(null);
  const tip = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState<number>(); // until it is measured, draw at desktop width and let the browser scale it
  const [picked, setPicked] = useState(-1);

  useLayoutEffect(() => {
    const measure = () => setWidth(box.current!.clientWidth || undefined);
    measure();
    const watch = new ResizeObserver(measure);
    watch.observe(box.current!);
    return () => watch.disconnect();
  }, []);

  // A new width is drawn at once. Only a new choice moves.
  const before = useRef(width);
  const moves = fluid && before.current === width;
  useEffect(() => { before.current = width; }, [width]);

  const W = width ?? 1024;
  const wide = W > 620;
  const right = wide ? 136 : 14;
  const loss = measure.endsWith("loss");
  const designs = Object.keys(names) as Design[];
  const points = (d: Design) => t.designs[d][measure]!;
  const top = loss ? Math.max(...designs.flatMap((d) => points(d).map((p) => p.high))) * 1.08 : 100;
  const first = t.budgets[0]!;
  const last = t.budgets.at(-1)!;
  const X = (b: number) => LEFT + 14 + ((W - LEFT - right - 28) * Math.log(b / first)) / Math.log(last / first);
  const Y = (v: number) => TOP + (H - TOP - BOTTOM) * (1 - v / top);
  const at = (n: number) => Math.round(n * 100) / 100;

  const step = loss ? ([0.05, 0.1, 0.2].find((s) => top / s <= 6) ?? 0.2) : 25;
  const lines = Array.from({ length: Math.floor(top / step + 1e-9) + 1 }, (_, i) => i * step);
  const drawn = designs.map((d, i) => ({ d, at: points(d).map((p, k) => ({ ...p, x: at(X(t.budgets[k]!) + 7 * (i - 1)) })) }));

  // Names at the line ends, moved apart where the lines meet
  let previous = -99;
  const ends = drawn
    .map(({ d, at: ps }) => ({ d, y: Y(ps.at(-1)!.mean) }))
    .sort((a, b) => a.y - b.y)
    .map((e) => ({ ...e, text: (previous = Math.max(e.y, previous + 19)) }));
  const middle = (ys: number[]) => ys.reduce((a, b) => a + b) / ys.length;
  const shift = Math.min(H - BOTTOM - ends.at(-1)!.text, Math.max(TOP - ends[0]!.text, middle(ends.map((e) => e.y)) - middle(ends.map((e) => e.text))));

  const shown = picked < t.budgets.length ? picked : -1;
  const all = shown < 0 ? [] : designs.map((d) => points(d)[shown]!);
  const above = top - Math.max(...all.map((p) => p.high)) > Math.min(...all.map((p) => p.low)); // put the values where there is more room
  useLayoutEffect(() => {
    if (shown < 0 || !tip.current) return;
    const x = X(t.budgets[shown]!);
    const w = tip.current.offsetWidth;
    const left = x + 16 + w > W ? x - 16 - w : x + 16;
    tip.current.style.left = `${Math.max(0, Math.min(left, W - w))}px`;
  });

  const point = (e: PointerEvent<SVGSVGElement>) => {
    const x = e.clientX - e.currentTarget.getBoundingClientRect().left;
    setPicked(t.budgets.reduce((best, b, i) => (Math.abs(X(b) - x) < Math.abs(X(t.budgets[best]!) - x) ? i : best), 0));
  };
  const key = (e: KeyboardEvent) => {
    const go = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (go) {
      e.preventDefault();
      setPicked(Math.max(0, Math.min(t.budgets.length - 1, shown + go)));
    } else if (e.key === "Escape") setPicked(-1);
  };

  return (
    <div ref={box} className="relative touch-pan-y">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        tabIndex={0}
        role="img"
        aria-label={`${t.title}: ${label}, against training compute. Use the left and right arrow keys to read values, or use the table below.`}
        className="block h-[340px] w-full overflow-visible noscript:h-auto text-[13px]"
        onPointerMove={point}
        onPointerDown={point}
        onPointerLeave={(e) => e.pointerType === "mouse" && setPicked(-1)} // after a tap the values stay, until a tap elsewhere
        onBlur={() => setPicked(-1)}
        onFocus={(e) => shown < 0 && e.currentTarget.matches(":focus-visible") && setPicked(0)}
        onKeyDown={key}
      >
        {lines.map((v) => (
          <g key={v}>
            <path d={`M${LEFT} ${at(Y(v))}H${W - right}`} className="stroke-line" />
            <text x={LEFT - 8} y={at(Y(v) + 4)} textAnchor="end" className="fill-soft">{loss ? v.toFixed(step < 0.1 ? 2 : 1) : v}</text>
          </g>
        ))}
        {t.budgets.map((b) => <text key={b} x={at(X(b))} y={H - BOTTOM + 20} textAnchor="middle" className="fill-soft">{b}</text>)}
        <text x={LEFT} y={H - 6} className="fill-soft">Training compute (trillion operations)</text>
        {shown >= 0 && <path d={`M${at(X(t.budgets[shown]!))} ${TOP}V${H - BOTTOM}`} className="stroke-ink" />}
        {drawn.map(({ d, at: ps }) => (
          <g key={d} className={moves ? "fluid" : ""}>
            {ps.map((p, k) => <path key={k} {...move(`M${p.x} ${at(Y(p.low))}L${p.x} ${at(Y(p.high))}`)} stroke={colour(d)} strokeWidth={2} opacity={0.5} />)}
            <path {...move("M" + ps.map((p) => `${p.x} ${at(Y(p.mean))}`).join("L"))} stroke={colour(d)} strokeWidth={2.5} fill="none" />
            {ps.map((p, k) => <Mark key={k} design={d} x={p.x} y={at(Y(p.mean))} ring />)}
          </g>
        ))}
        {wide && ends.map((e) => (
          <g key={e.d}>
            <path d={`M${W - right + 2} ${at(e.y)}L${W - right + 16} ${at(e.text + shift)}`} className="fill-none stroke-soft" />
            <text x={W - right + 21} y={at(e.text + shift + 4)} className="fill-ink font-semibold">{names[e.d]}</text>
          </g>
        ))}
      </svg>
      {shown >= 0 && (
        <div
          ref={tip}
          className="pointer-events-none absolute border border-line bg-page px-4 py-3 text-small/[1.5] whitespace-nowrap"
          style={above ? { top: TOP } : { bottom: BOTTOM + 8 }}
        >
          <div>{`Compute ${t.budgets[shown]}`}</div>
          {designs
            .map((d) => ({ d, p: points(d)[shown]! }))
            .sort((a, b) => (loss ? a.p.mean - b.p.mean : b.p.mean - a.p.mean))
            .map(({ d, p }) => (
              <div key={d} className="grid grid-cols-[14px_3.6em_8.2em_auto] items-center gap-2">
                <svg width={14} height={4} aria-hidden="true"><path d="M0 2H14" stroke={colour(d)} strokeWidth={3} /></svg>
                <b className="text-right">{p.shown}</b>
                {names[d]}
                {wide && <span className="text-soft">{p.range}</span>}
              </div>
            ))}
        </div>
      )}
    </div>
  );
}
