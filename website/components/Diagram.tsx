import type { Design } from "@/lib/results";

const ALT: Record<Design, string> = {
  encoder: "Patches pass through a 7-layer encoder, then the 8 layers of the language model",
  encoder_free: "Patches go straight into the 8 layers of the language model",
  in_fusion: "Patches go into the language model, whose first two layers have extra parts used only for pictures",
};
const FILL: Record<Design, string> = { encoder: "fill-encoder", encoder_free: "fill-encoder_free", in_fusion: "fill-in_fusion" };

const row = (n: number) => Array.from({ length: n }, (_, i) => i);

function Arrow({ from, to }: { from: number; to: number }) {
  return (
    <>
      <path className="fill-none stroke-soft stroke-[1.5]" d={`M${from} 46H${to}`} />
      <path className="fill-soft" d={`M${to} 41l8 5-8 5z`} />
    </>
  );
}

/** How the patches of a picture reach the language model in one design. */
export function Diagram({ design }: { design: Design }) {
  const label = "fill-soft text-[15px] lg:text-[13px]";
  return (
    <svg viewBox="0 0 440 118" role="img" aria-label={ALT[design]} className="block h-auto w-full max-w-120 overflow-visible md:max-w-none">
      {row(16).map((i) => <rect key={i} x={4 + 14 * (i % 4)} y={19 + 14 * Math.floor(i / 4)} width={12} height={12} rx={1.5} className="fill-shared" />)}
      {design === "encoder" ? (
        <>
          <Arrow from={62} to={88} />
          <Arrow from={184} to={210} />
          {row(7).map((i) => <rect key={i} x={100 + 12 * i} y={27} width={9} height={38} rx={1.5} className={FILL[design]} />)}
        </>
      ) : (
        <>
          <Arrow from={62} to={210} />
          <rect x={130} y={36} width={10} height={20} rx={1.5} className={FILL[design]} />
        </>
      )}
      {row(8).map((i) => <rect key={i} x={222 + 21 * i} y={21} width={16} height={50} rx={1.5} className="fill-shared" />)}
      {design === "in_fusion" && row(2).map((i) => <rect key={i} x={222 + 21 * i} y={2} width={16} height={17} rx={1.5} className={FILL[design]} />)}
      <Arrow from={388} to={404} />
      <text x={4} y={92} className={label}>patches</text>
      {design === "encoder" && <text x={100} y={92} className={label}>encoder</text>}
      {design === "encoder_free" && <text x={100} y={92} className={label}>one small step</text>}
      <text x={222} y={92} className={label}>{design === "in_fusion" ? "language model, with picture" : "language model"}</text>
      {design === "in_fusion" && <text x={222} y={110} className={label}>parts in its first 2 layers</text>}
    </svg>
  );
}
