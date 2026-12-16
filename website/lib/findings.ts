import { readFileSync } from "node:fs";
import { join } from "node:path";

export type Block = { kind: "paragraph" | "item" | "waiting"; text: string };

const KIND = { "- ": "item", "> ": "waiting" } as const;

function blocks(text: string): Block[] {
  const out: Block[] = [];
  let open = false;
  for (const line of text.split("\n")) {
    const kind = KIND[line.slice(0, 2) as keyof typeof KIND];
    if (!line.trim()) open = false;
    else if (kind) out.push({ kind, text: line.slice(2).trim() });
    else if (open) out[out.length - 1]!.text += " " + line.trim();
    else out.push({ kind: "paragraph", text: line.trim() });
    if (line.trim()) open = true;
  }
  return out;
}

const file = readFileSync(join(process.cwd(), "content/findings.md"), "utf8").replace(/<!--[\s\S]*?-->/g, "");
const sections = new Map(
  file.split(/^## /m).slice(1).map((part) => {
    const end = part.indexOf("\n");
    return [part.slice(0, end).trim(), blocks(part.slice(end))] as const;
  }),
);

/** One "## heading" of content/findings.md. */
export function finding(heading: string): Block[] {
  const found = sections.get(heading);
  if (!found?.length) throw new Error(`content/findings.md has nothing under "## ${heading}"`);
  return found;
}

/** The words alone, without markup or notes about unfinished runs. */
export const plain = (of: Block[]) =>
  of.filter((b) => b.kind !== "waiting")
    .map((b) => b.text.replace(/\*\*(.+?)\*\*/g, "$1").replace(/\[(.+?)\]\(.+?\)/g, "$1"))
    .join(" ");
