import { type Block, finding, plain } from "./findings";
import { results } from "./results";

export const title = "Does a language model need a vision encoder? A small test";
export const headline = "Does a language model need separate eyes?";
export const description =
  "Not when it is very small. In three tests on one laptop, models with no separate encoder did at least as well on average. An independent test of a 2026 paper.";

export const disclosure: Block[] = [
  {
    kind: "paragraph",
    text:
      "An independent project, not peer-reviewed and not affiliated with the paper's authors, Meta or New York University. The code, experiments and " +
      "text were made with [Claude Code](https://claude.com/claude-code), an AI coding tool. This page has no trackers and loads nothing from other sites.",
  },
];

const paragraph = (text: string): Block[] => [{ kind: "paragraph", text }];

/** Shown on the page, and repeated in the structured data and llms.txt. Two answers depend on the results, so they are in findings.md. */
export const questions: { question: string; answer: Block[] }[] = [
  {
    question: "What is a vision encoder?",
    answer: paragraph(
      "A vision encoder is a separate network that looks at a picture first and turns it into something a language model can use. The language model " +
        "is the part that reads and writes text, as in a chatbot. Most systems that can discuss pictures use an encoder that was trained in advance.",
    ),
  },
  {
    question: "What does “encoder-free” mean?",
    answer: paragraph(
      "An encoder-free model has no separate network for looking at pictures. The picture is cut into small squares, each square goes through one small " +
        "step, and the language model has to make sense of them itself. In this project, that made the model about a fifth smaller.",
    ),
  },
  {
    question: "What does “in-fusion” mean?",
    answer: paragraph(
      "In-fusion puts the picture-only parts inside the language model instead of in front of it. The name comes from the paper. In this project, the " +
        "first 2 of the language model’s 8 layers got extra parts that only pictures go through.",
    ),
  },
  {
    question: "Does a language model need a separate vision encoder?",
    answer: finding("does a language model need a separate vision encoder"),
  },
  { question: "Do these results agree with the paper?", answer: finding("do these results agree with the paper") },
  {
    question: "Can results from such small models be trusted?",
    answer: paragraph(
      "Trust them as a small experiment, not as advice for building a product. The models have about 2 million parameters, the numbers a model adjusts as " +
        "it learns. Each design was trained only three times, and two of the three tests use computer-drawn pictures. The work has not been peer-reviewed. " +
        "The code and every score are in the project’s repository, so anyone can check them.",
    ),
  },
];

const { url, repo, published } = results.site;
export const page = `${url}/`;
export const report = `${repo}/blob/main/REPORT.md`;
export const preview = {
  url: `${url}/preview.png`,
  width: 1200,
  height: 630,
  alt: "The question, next to two of the test pictures: coloured shapes and a number, one clear and one faint",
};

export const paper = {
  name: "Unbundling Multimodal Vision Encoding",
  url: "https://arxiv.org/abs/2611.17334",
  authors: [
    "Ellis Brown", "Chris Hoang", "Shengyi Qian", "Shang-Wen Li", "Mike Lewis", "Marjan Ghazvininejad",
    "Luke Zettlemoyer", "Lucas Beyer", "Mengye Ren", "Jakob Verbeek", "Saining Xie", "Hu Xu",
  ],
};

/** Google shows no special result for the questions, but other tools can read them. */
export const structured = {
  "@context": "https://schema.org",
  "@graph": [
    {
      "@type": "Article",
      headline,
      description,
      url: page,
      image: preview.url,
      inLanguage: "en-GB",
      author: { "@type": "Person", name: "Preet Panchal", url: repo.slice(0, repo.lastIndexOf("/")) },
      ...(published && { datePublished: published }),
      citation: {
        "@type": "ScholarlyArticle",
        name: paper.name,
        datePublished: "2026-11-12",
        url: paper.url,
        identifier: "arXiv:2611.17334",
        author: paper.authors.map((name) => ({ "@type": "Person", name })),
      },
    },
    {
      "@type": "FAQPage",
      mainEntity: questions.map((q) => ({
        "@type": "Question",
        name: q.question,
        acceptedAnswer: { "@type": "Answer", text: plain(q.answer) },
      })),
    },
  ],
};
