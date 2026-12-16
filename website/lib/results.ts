import given from "@/content/results.json";

export type Design = "encoder" | "encoder_free" | "in_fusion";
export type Point = { mean: number; low: number; high: number; cell: string; shown: string; range: string };
export type Running = { name: string; title: string; done: number; total: number; status: "running" };
export type Finished = Omit<Running, "status"> & {
  status: "done";
  budgets: number[];
  metrics: string[];
  designs: Record<Design, Record<string, Point[]>>;
};
export type Test = Running | Finished;

type Results = {
  site: { url: string; repo: string; published: string };
  names: Record<Design, string>;
  labels: Record<string, string>;
  sizes: Record<Design, string>;
  tests: Record<"main" | "hard" | "houses", Test>;
  questions: Record<"color" | "what" | "where" | "count" | "digits", [string, string]>;
  houses: string[];
};

/** Written by publish/build.py. A test has scores only when all of its runs are in. */
export const results = given as unknown as Results;

export const waiting = (t: Running) =>
  `**Still running:** ${t.done} of ${t.total} results are in. Scores appear here when all of them are.`;
