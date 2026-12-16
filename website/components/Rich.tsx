import type { Block } from "@/lib/findings";

/** Text with **bold** and [links](https://example.com). */
export function Rich({ text }: { text: string }) {
  return text.split(/(\*\*.+?\*\*|\[.+?\]\(.+?\))/).map((part, i) => {
    const link = part.match(/^\[(.+?)\]\((.+?)\)$/);
    if (link) return <a key={i} href={link[2]}>{link[1]}</a>;
    return part.startsWith("**") ? <b key={i}>{part.slice(2, -2)}</b> : part;
  });
}

export function Waiting({ text, className = "" }: { text: string; className?: string }) {
  return (
    <p data-waiting className={`text-soft ${className}`}>
      <Rich text={text} />
    </p>
  );
}

/** Paragraphs, lists and waiting notes. */
export function Blocks({ of }: { of: Block[] }) {
  const items = of.filter((b) => b.kind === "item");
  return (
    <>
      {of.map((b, i) => {
        if (b.kind === "waiting") return <Waiting key={i} text={b.text} />;
        if (b.kind === "paragraph") return <p key={i}><Rich text={b.text} /></p>;
        return b === items[0] && (
          <ul key={i} role="list" className="bullets">
            {items.map((item) => <li key={item.text}><Rich text={item.text} /></li>)}
          </ul>
        );
      })}
    </>
  );
}
