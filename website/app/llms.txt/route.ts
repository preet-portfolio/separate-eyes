import { plain } from "@/lib/findings";
import { type Design, results, type Test, waiting } from "@/lib/results";
import { description, disclosure, headline, page, paper, questions, report } from "@/lib/text";

export const dynamic = "force-static";

function scores(t: Test) {
  if (t.status === "running") return `### ${t.title}\n\n${waiting(t)}`;
  const measure = t.metrics[0]!;
  const rows = [
    ["Training compute (trillion operations)", ...t.budgets],
    ["---", ...t.budgets.map(() => "---")],
    ...(Object.keys(results.names) as Design[]).map((d) => [results.names[d], ...t.designs[d][measure]!.map((p) => p.cell)]),
  ];
  return `### ${t.title}: ${results.labels[measure]}\n\n${rows.map((r) => `| ${r.join(" | ")} |`).join("\n")}`;
}

/** A plain-text version of the page, for AI tools that look for one. Search engines do not need it. */
export function GET() {
  const parts = [
    `# ${headline}`,
    `> ${description}`,
    plain(disclosure),
    "## Questions and answers",
    ...questions.flatMap((q) => [`### ${q.question}`, plain(q.answer)]),
    "## Scores",
    "Average of three runs per design, with the lowest and highest in brackets.",
    ...Object.values(results.tests).map(scores),
    "## Links",
    `- [This page](${page})\n- [Full report](${report})\n- [Code and every score](${results.site.repo})\n` +
      `- [The original paper, which should be cited first](${paper.url})`,
  ];
  return new Response(parts.join("\n\n") + "\n", { headers: { "Content-Type": "text/plain; charset=utf-8" } });
}
