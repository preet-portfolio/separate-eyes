"use client";

import { type ReactNode, useState } from "react";
import { Chart, Mark } from "./Chart";
import { Waiting } from "./Rich";
import { type Design, type Finished, type results, type Test, waiting } from "@/lib/results";

type Key = keyof (typeof results)["tests"];
type Props = Pick<typeof results, "tests" | "names" | "labels"> & { findings: Record<Key, ReactNode> };

function ScoreTable({ t, measure, names, label, hidden }: { t: Finished; measure: string; names: Props["names"]; label: string; hidden: boolean }) {
  const line = "border-b border-line py-[.45rem] pr-[1.1rem] text-left whitespace-nowrap";
  return (
    <table
      data-of={t.name}
      data-metric={measure}
      className={`mt-2 border-collapse tabular-nums ${hidden ? "hidden noscript:table" : ""}`}
    >
      <caption className="pt-2 pb-[.2rem] text-left font-semibold">{`${t.title}. ${label}`}</caption>
      <thead>
        <tr>
          <th scope="col" className={line}>Training compute</th>
          {t.budgets.map((b) => <th key={b} scope="col" className={line}>{b}</th>)}
        </tr>
      </thead>
      <tbody>
        {(Object.keys(names) as Design[]).map((d) => (
          <tr key={d}>
            <th scope="row" className={line}>{names[d]}</th>
            {t.designs[d][measure]!.map((p, i) => <td key={i} className={line}>{p.cell}</td>)}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** Pick a test and a measure. Without JavaScript the pickers go, and every table and finding shows instead. */
export function Results({ tests, names, labels, findings }: Props) {
  const [current, setCurrent] = useState<Key>("main");
  const [measure, setMeasure] = useState("avg_vqa");
  const [moved, setMoved] = useState(false); // nothing moves until the reader picks something
  const all = Object.entries(tests) as [Key, Test][];
  const t = tests[current];

  const choose = (key: Key) => {
    const next = tests[key];
    setMoved(true);
    setCurrent(key);
    if (next.status === "done" && !next.metrics.includes(measure)) setMeasure(next.metrics[0]!);
  };

  return (
    <>
      <div className="mt-[clamp(1.5rem,4vw,3rem)]">
        <div className="mb-4 flex flex-wrap gap-x-[clamp(1rem,2.5vw,2rem)] text-title font-medium noscript:hidden">
          {all.map(([key, x]) => (
            <button key={key} type="button" className="choice" aria-pressed={key === current} onClick={() => choose(key)}>
              {x.title + (x.status === "done" ? "" : " (running)")}
            </button>
          ))}
        </div>

        {t.status === "done" ? (
          <>
            <div className="mb-6 flex flex-wrap items-center justify-between gap-x-6 gap-y-4">
              <label className="flex max-w-full items-center gap-x-3 noscript:hidden">
                Show
                <span className="relative min-w-0">
                  <select
                    className="field-sizing-content min-h-11 w-full cursor-pointer appearance-none truncate rounded-none border-b border-ink bg-page pr-8 font-medium"
                    value={measure}
                    onChange={(e) => { setMoved(true); setMeasure(e.target.value); }}
                  >
                    {t.metrics.map((m) => <option key={m} value={m}>{labels[m]}</option>)}
                  </select>
                  <svg viewBox="0 0 12 8" aria-hidden="true" className="pointer-events-none absolute top-1/2 right-1 w-3 -translate-y-1/2 fill-none stroke-ink stroke-[1.5]">
                    <path d="M1 1l5 5 5-5" />
                  </svg>
                </span>
              </label>
              <ul role="list" className="flex flex-wrap gap-x-6 gap-y-1 text-small">
                {(Object.keys(names) as Design[]).map((d) => (
                  <li key={d} className="flex items-center gap-[.45rem]">
                    <svg width={26} height={14} aria-hidden="true">
                      <path d="M0 7H26" strokeWidth={2} stroke={`var(--color-${d})`} />
                      <Mark design={d} x={13} y={7} />
                    </svg>
                    {names[d]}
                  </li>
                ))}
              </ul>
            </div>
            <Chart fluid={moved} t={t} measure={measure} names={names} label={labels[measure]!} />
          </>
        ) : (
          <div className="noscript:hidden">
            <p>{`Still running: ${t.done} of ${t.total} results were in when this page was last updated.`}</p>
            <div className="mt-3 mb-2 h-[3px] max-w-120 bg-line">
              <div className="h-full bg-ink" style={{ width: `${(100 * t.done) / t.total}%` }} />
            </div>
            <p className="small">Scores appear once every run is finished, so that no half-finished result looks like a finding.</p>
          </div>
        )}

        <details className={`mt-6 text-small ${t.status === "done" ? "" : "hidden noscript:block"}`}>
          <summary className="flex min-h-11 w-fit cursor-pointer items-center gap-4 font-medium">
            The numbers as a table
            <span className="sign" aria-hidden="true" />
          </summary>
          <div className="overflow-x-auto">
            <p className="small">Average of three runs, with the lowest and highest in brackets.</p>
            {all.map(([key, x]) =>
              x.status === "done" ? (
                x.metrics.map((m) => (
                  <ScoreTable key={key + m} t={x} measure={m} names={names} label={labels[m]!} hidden={key !== current || m !== measure} />
                ))
              ) : (
                <Waiting key={key} text={waiting(x)} className="hidden noscript:block" />
              ),
            )}
          </div>
        </details>
      </div>

      {all.map(([key, x]) => (
        <div key={key} className={`split mt-[clamp(2rem,5vw,4rem)] gap-y-2 ${key === current && x.status === "done" ? "" : "hidden noscript:grid"}`}>
          <h3>{`What the ${x.title} test shows`}</h3>
          <div>{findings[key]}</div>
        </div>
      ))}
    </>
  );
}
