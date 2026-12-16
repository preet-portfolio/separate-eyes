import type { Metadata } from "next";
import { Diagram } from "@/components/Diagram";
import { Results } from "@/components/Results";
import { Blocks } from "@/components/Rich";
import { TestPicture } from "@/components/TestPicture";
import { finding } from "@/lib/findings";
import { type Design, results } from "@/lib/results";
import { description, disclosure, headline, page, preview, questions, report, structured, title } from "@/lib/text";

export const metadata: Metadata = {
  metadataBase: new URL(page),
  title,
  description,
  alternates: { canonical: page },
  openGraph: { type: "article", url: page, title: headline, description, images: [preview] },
  twitter: { card: "summary_large_image", title: headline, description, images: [preview] },
};

const DESIGNS: { design: Design; name: string; text: string }[] = [
  {
    design: "encoder",
    name: "Scratch encoder: separate eyes",
    text: "A small 7-layer network looks at the patches first and passes on what it found. It learns from scratch, along with the language model.",
  },
  {
    design: "encoder_free",
    name: "Encoder-free: no separate eyes",
    text: "The patches go almost straight in. The language model has to learn to see by itself.",
  },
  {
    design: "in_fusion",
    name: "In-fusion: eyes built in",
    text: "Like encoder-free, but the first two layers get extra parts that only the patches go through.",
  },
];

const picture = "aspect-square w-full [image-rendering:pixelated]";

export default function Page() {
  return (
    <>
      <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(structured).replace(/</g, "\\u003c") }} />
      <main className="page-width">
        <h1 className="pt-[clamp(3rem,9vw,8rem)]">{headline}</h1>
        <div className="split gap-y-12 pt-[clamp(2rem,5vw,4.5rem)]">
          <div>
            <p className="mb-6 text-lede/[1.38] tracking-[-.01em]">
              A language model is the part of a chatbot that reads and writes. To understand pictures, most get help from a second network, called
              a <b>vision encoder</b>, that looks at the picture first. A 2026 paper argues that the looking can happen inside the language model
              instead.
            </p>
            <Blocks of={finding("introduction")} />
            <p className="small">
              By Preet Panchal, December 2026. <a href={report}>Read the full report</a> or <a href={results.site.repo}>see the code</a>.
            </p>
          </div>
          <TestPicture questions={results.questions} />
        </div>

        <section className="wide-room">
          <h2>Three ways to let a language model see</h2>
          <p>
            A picture is cut into 64 small squares, called patches. The grey bars are the 8 layers of the language model, the steps it works through
            in order. They are the same in all three designs. Coloured parts are used only for pictures. The question is where those parts should go,
            or whether they are needed at all.
          </p>
          {DESIGNS.map(({ design, name, text }) => (
            <div
              key={design}
              className="split items-center gap-y-4 pt-[clamp(2.5rem,5vw,4rem)]"
            >
              <Diagram design={design} />
              <div>
                <h3>{name}</h3>
                <p className="mb-[.4rem]">{text}</p>
                <p className="small mb-[.4rem]">{results.sizes[design]}</p>
              </div>
            </div>
          ))}
        </section>

        <section className="wide-room split gap-y-16">
          <div>
            <h2>What the paper found</h2>
            <p>
              <a href="https://arxiv.org/abs/2611.17334">Unbundling Multimodal Vision Encoding</a>, by researchers at Meta FAIR and New York
              University, trained much larger versions of these designs. It reports that:
            </p>
            <ul role="list" className="bullets">
              <li><b>In-fusion</b> does about as well as a separate encoder (Section 5).</li>
              <li><b>Encoder-free</b> falls behind on questions about pictures, most of all on reading text and charts (Section 4).</li>
              <li>
                An encoder that was <b>trained in advance</b> is no better than one trained from scratch (Section 3). This project did not test that.
              </li>
            </ul>
          </div>
          <div>
            <h2>How the test is kept fair</h2>
            <ul role="list" className="bullets">
              <li>
                <b>Same amount of work.</b> Every design gets the same number of calculations to learn with. A design that needs fewer per step gets
                more steps.
              </li>
              <li><b>Same pictures.</b> Every design sees them in the same order.</li>
              <li><b>Three runs each.</b> Each run starts from different random numbers, which shows how much is luck.</li>
              <li>
                <b>Wrong-picture check.</b> The same questions are also asked with a different picture. Scores drop sharply, so the models really are
                looking.
              </li>
            </ul>
          </div>
        </section>

        <section className="wide-room">
          <h2>Three tests, from easy to real</h2>
          <div className="mt-[clamp(1.5rem,4vw,3rem)] grid gap-x-[clamp(1.5rem,3vw,3rem)] gap-y-12 sm:grid-cols-3">
            <div>
              <img src="/pictures/shapes.png" width={64} height={64} alt="Four clear coloured shapes and the number 993" className={`${picture} mb-5`} />
              <h3>Shapes</h3>
              <p className="small">Two to four clear shapes and a 3-digit number, drawn by a computer.</p>
            </div>
            <div>
              <img
                src="/pictures/faint-shapes.png"
                width={64}
                height={64}
                alt="Faint coloured shapes and a 5-digit number, hard to see under heavy grain"
                className={`${picture} mb-5`}
              />
              <h3>Faint shapes</h3>
              <p className="small">
                Five to eight smaller shapes and a 5-digit number, also drawn by a computer. They range from clear to almost invisible.
              </p>
            </div>
            <div>
              <div id="house-photos" className="mb-5 grid aspect-square grid-cols-2 gap-1">
                {results.houses.map((number, i) => (
                  <img key={i} src={`/pictures/house-${i + 1}.png`} width={64} height={64} alt={`Photo of house number ${number}`} className={picture} />
                ))}
              </div>
              <h3>House numbers</h3>
              <p className="small">
                Real street photos, four of them picked at random. The model has to read the whole number, with every digit right. Photos:{" "}
                <a href="http://ufldl.stanford.edu/housenumbers">SVHN</a>, Netzer et al., 2011, for non-commercial use only.
              </p>
            </div>
          </div>
        </section>

        <section id="results" className="wide-room">
          <h2>Results</h2>
          <p>
            Further right means more training. Training is measured in trillions of calculations, called training compute. Each point is the average of
            three runs, and the bar through it goes from the lowest run to the highest.
          </p>
          <Results
            tests={results.tests}
            names={results.names}
            labels={results.labels}
            findings={{
              main: <Blocks of={finding("shapes")} />,
              hard: <Blocks of={finding("faint shapes")} />,
              houses: <Blocks of={finding("house numbers")} />,
            }}
          />
        </section>

        <section className="wide-room split">
          <h2>Putting it together</h2>
          <div><Blocks of={finding("putting it together")} /></div>
        </section>

        <section id="questions" className="wide-room split">
          <h2>Questions people ask</h2>
          <div className="md:-mt-4">
            {questions.map(({ question, answer }) => (
              <details key={question}>
                <summary className="flex cursor-pointer items-center justify-between gap-6 py-4">
                  <h3 className="mb-0">{question}</h3>
                  <span className="sign" aria-hidden="true" />
                </summary>
                <div className="pb-6"><Blocks of={answer} /></div>
              </details>
            ))}
          </div>
        </section>

        <section className="wide-room split">
          <h2>What this can’t tell you</h2>
          <div>
            <ul role="list" className="bullets">
              <li>
                <b>What happens in real products.</b> The paper’s smallest model has 0.6 billion parameters, about 300 times more than these. Being small
                may itself favour the encoder-free design.
              </li>
              <li><b>Whether the paper is right.</b> This neither proves nor disproves it.</li>
              <li>
                <b>Whether a small gap is real.</b> Partway through training, runs of the same design were as much as 22 points apart. With three runs
                each, small gaps may be luck.
              </li>
              <li><b>How an encoder trained in advance would do.</b> Most real systems use one. It was not tested here.</li>
              <li>
                <b>Whether the settings were ideal.</b> The scratch encoder did better when it learned in smaller steps. The Shapes test used one step size
                for all three designs. The later tests give the scratch encoder its own, chosen from a single run.
              </li>
            </ul>
          </div>
        </section>

        <section className="wide-room split">
          <h2>Sources</h2>
          <div>
            <ul role="list" className="bullets small wrap-anywhere">
              <li>
                Ellis Brown*, Chris Hoang*, Shengyi Qian, Shang-Wen Li, Mike Lewis, Marjan Ghazvininejad, Luke Zettlemoyer, Lucas Beyer, Mengye Ren†,
                Jakob Verbeek†, Saining Xie†, Hu Xu†. Unbundling Multimodal Vision Encoding. 2026.{" "}
                <a href="https://arxiv.org/abs/2611.17334">arXiv:2611.17334</a>. <a href="https://unbundling.github.io">Project page</a>. (* equal
                contribution, † equal advising)
              </li>
              <li>
                Yuval Netzer, Tao Wang, Adam Coates, Alessandro Bissacco, Bo Wu, Andrew Y. Ng. Reading Digits in Natural Images with Unsupervised Feature
                Learning. NIPS Workshop on Deep Learning and Unsupervised Feature Learning, 2011.{" "}
                <a href="http://ufldl.stanford.edu/housenumbers">SVHN dataset</a>, for non-commercial use only.
              </li>
              <li>
                Mustafa Shukor, Enrico Fini, Victor Guilherme Turrisi da Costa, Matthieu Cord, Joshua Susskind, Alaaeldin El-Nouby. Scaling Laws for Native
                Multimodal Models. ICCV 2025. <a href="https://arxiv.org/abs/2504.07951">arXiv:2504.07951</a>. Found that models without an encoder match
                or slightly beat those with one, mainly at smaller sizes.
              </li>
              <li>
                Keller Jordan and others.{" "}
                <a href="https://kellerjordan.github.io/posts/muon/">Muon: An optimizer for hidden layers in neural networks</a>. 2024.
              </li>
              <li>
                Ilya Loshchilov, Frank Hutter. Decoupled Weight Decay Regularization. ICLR 2019. <a href="https://arxiv.org/abs/1711.05101">arXiv:1711.05101</a>.
              </li>
              <li>
                Jason Ansel and others. PyTorch 2. ASPLOS 2024. <a href="https://doi.org/10.1145/3620665.3640366">doi:10.1145/3620665.3640366</a>.
              </li>
            </ul>
          </div>
        </section>
      </main>

      <footer className="small wide-room page-width pb-14">
        <Blocks of={disclosure} />
      </footer>
    </>
  );
}
