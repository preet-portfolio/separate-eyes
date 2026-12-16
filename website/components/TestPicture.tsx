"use client";

import { useState } from "react";
import type { results } from "@/lib/results";

type Questions = (typeof results)["questions"];

const place = (p: string) => "in the " + p.replace("-", " ").replace("center", "centre");
const same = (a: string) => a;

const ASK: { type: keyof Questions; name: string; ask: (about: string) => string; say: (answer: string) => string }[] = [
  { type: "color", name: "Colour", ask: (a) => `What colour is the ${a}?`, say: same },
  { type: "what", name: "Shape", ask: (a) => `What shape is ${place(a)}?`, say: same },
  { type: "where", name: "Position", ask: (a) => `Where is the ${a}?`, say: place },
  { type: "count", name: "How many", ask: (a) => `How many ${a} shapes are there?`, say: same },
  { type: "digits", name: "Number", ask: () => "What number is written there?", say: (a) => a.replace(/ /g, "") },
];

/** A test picture that can be cut into patches and asked about. It needs JavaScript, so it is left out without it. */
export function TestPicture({ questions }: { questions: Questions }) {
  const [cut, setCut] = useState(false);
  const [asked, setAsked] = useState<keyof Questions>("digits");
  const { ask, say } = ASK.find((q) => q.type === asked)!;
  const [question, answer] = questions[asked];
  const said = say(answer);
  return (
    <figure className="max-w-120 md:max-w-none noscript:hidden">
      <div
        role="img"
        aria-label="A test picture: a blue diamond, a green triangle, the number 993, a yellow circle and a light blue square on a dark background"
        data-cut={cut || undefined}
        className={`assemble relative grid aspect-square grid-cols-8 transition-[gap] duration-700 ease-fluid motion-reduce:transition-none ${cut ? "gap-[2%]" : "gap-0"}`}
      >
        {Array.from({ length: 64 }, (_, i) => (
          <i
            key={i}
            className="bg-[url(/pictures/shapes.png)] bg-size-[800%_800%] [image-rendering:pixelated]"
            style={{ backgroundPosition: `${((i % 8) / 7) * 100}% ${(Math.floor(i / 8) / 7) * 100}%` }}
          />
        ))}
      </div>
      <div className="mt-6 mb-4">
        <button type="button" className="pill" aria-pressed={cut} onClick={() => setCut(!cut)}>Show what the model gets</button>
      </div>
      <figcaption className="small">
        {(cut ? "The model gets 64 separate patches, not a whole picture." : "One of the test pictures.") + " Pick a question the models had to answer:"}
      </figcaption>
      <div className="mt-1 mb-2 flex flex-wrap gap-x-3.5 text-small lg:gap-x-6">
        {ASK.map((q) => (
          <button key={q.type} type="button" className="choice" aria-pressed={q.type === asked} onClick={() => setAsked(q.type)}>{q.name}</button>
        ))}
      </div>
      <p className="mb-0 min-h-[3.4em]" aria-live="polite">
        {ask(question.split(" ").slice(1).join(" "))}
        <br />
        <b className="text-title">{said.charAt(0).toUpperCase() + said.slice(1)}</b>
      </p>
    </figure>
  );
}
