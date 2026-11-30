# Presentation pages

Two interactive pages built with three.js. Both are plain HTML and work offline; live
questions in the explorer need the local server. Back to the [README](../README.md).

## Start

```bash
uv run rag serve
```

Then open:

- http://127.0.0.1:8000/architecture.html
- http://127.0.0.1:8000/rag_explorer.html

`rag serve` listens on localhost only. Without it, open the two `.html` files in
`presentation/` directly: everything works except typing a new question.

```mermaid
flowchart LR
    R[results/ from the evaluation] --> X[presentation/export_data.py]
    X --> D[rag_data.js<br/>results.js<br/>projection.json]
    D --> A[architecture.html]
    D --> E[rag_explorer.html]
    S[rag serve] -->|POST /api/ask| E
    S --> P[same pipeline as rag ask]
```

## Architecture walkthrough

`architecture.html` is an 11-step tour of the pipeline. Each step highlights the boxes
it talks about and explains the choice, the alternative that was not taken, and the
measured numbers.

| Control | Effect |
|---|---|
| Right arrow, Space, **Next** | Next step |
| Left arrow, **Back** | Previous step |
| Dots under the text | Jump to a step |
| Drag, scroll | Rotate, zoom |

Box colours: teal is built once, amber runs for every question, violet is evaluation.
The numbers on the page are read from `results.js`, which is generated from the
evaluation outputs, so they cannot drift from the report.

## RAG explorer

`rag_explorer.html` shows what retrieval did for one question.

### Reading the picture

| Mark | Meaning |
|---|---|
| Pink dot labelled Q | The question |
| Orange dot | Chunk found by keyword search only (top 20) |
| Blue dot | Chunk found by vector search only (top 20) |
| Purple dot | Chunk found by both |
| Numbered dot, with a line to Q | One of the eight chunks sent to the model |
| Green cage | Chunk the dataset labels as relevant to this question |
| Grey dot in a green cage | A relevant chunk that neither search found |

### Two views

- **Results view** (default) lays out only this question's chunks, in axes fitted to
  those chunks. Use it to talk about a single question.
- **Corpus view** places the same chunks inside a 6,000-chunk sample of the corpus,
  tinted by source repository. It is a projection of 384 dimensions down to 3 that
  keeps about 15% of the variance, so treat distances as a rough guide.

### Controls

| Control | Effect |
|---|---|
| Question list (top right) | Eight saved test questions, best to worst by key facts covered; live questions are added at the top |
| Search box (top left) | Ask a new question; needs `rag serve`; about 10 seconds and $0.10 |
| **Fit**, **+**, **−**, **Rotate** | Frame all results, zoom, slow auto-rotation |
| Click a dot or a card | Select the chunk: shows its text, ranks and source link |
| Legend checkboxes | Show or hide keyword-only, vector-only and relevant chunks |

### Side panel

- **Status** (answered, partial, insufficient) and the question title.
- **Three numbers.** For saved questions: key facts covered, labelled-relevant chunks
  that reached the model, and chunks found by both searches. For live questions: time,
  cost, and chunks found by both searches. Live questions have no key-fact score
  because there is no reference answer to grade against.
- **Sent to the model:** the eight chunks, each with its keyword rank, vector rank, and
  whether the answer cited it.
- **Answer**, **Key facts, as judged** and **Full question** are folded; click to open.

## Regenerating the data

```bash
uv run python presentation/export_data.py
```

This rereads `results/test_opus/` and rewrites `rag_data.js`, `results.js` and
`projection.json`. The saved questions are picked automatically: the three best, two
middle and three worst answers by nugget recall.
