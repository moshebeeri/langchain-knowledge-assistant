# Technical Knowledge Assistant

A retrieval-augmented assistant that answers LangChain questions from the FreshStack
October 2024 corpus, cites the corpus chunks it used by document ID, and says so when
the corpus does not contain the answer.

The design is deliberately small: two search indexes, rank fusion, one LLM call, and a
code-side check of every citation. Most of the effort went into measuring it.

**Headline results on the 142 held-out questions** (details in [Results](#results)):

| Measure | Result |
|---|---|
| Key facts covered by the answer (nugget recall) | 62% |
| Cited claims fully supported by the cited chunk | 82% (partly: 17%, unsupported: 0.4%) |
| Out-of-scope questions refused | 12 of 12 |
| Median time and cost per question | 12.5 s, $0.10 |

## Contents

- [Quick start](#quick-start)
- [Architecture](#architecture)
- [Key decisions](#key-decisions)
- [Evaluation method](#evaluation-method)
- [Results](#results)
- [Example answers](#example-answers)
- [Limitations and trade-offs](#limitations-and-trade-offs)
- [Lessons learned](#lessons-learned)
- [Repository layout](#repository-layout)
- [Command-line reference](docs/cli.md)
- [Presentation pages](docs/presentation.md)

## Quick start

### Prerequisites

| Need | Detail |
|---|---|
| [uv](https://docs.astral.sh/uv/) | The only tool to install. It fetches Python 3.12 and every dependency from the lock file |
| Anthropic API key | For answering and for the answer evaluation. Not needed to build the index, run the tests or run the retrieval evaluation |
| Internet on first run | Downloads the corpus (about 135 MB) and the embedding model (about 275 MB) from Hugging Face. No Hugging Face account or token is needed |
| Disk | About 2 GB: 1.1 GB of Python packages, the downloads above, and a 150 MB index |
| Hardware | No GPU required. Tested on an Apple Silicon laptop (macOS), where the index builds in about 8 minutes. On a CPU-only machine the embedding step will take longer; I have not measured it |

### From a fresh clone

```bash
git clone https://github.com/moshebeeri/langchain-knowledge-assistant.git
cd langchain-knowledge-assistant

uv sync                  # installs Python 3.12 and dependencies into .venv
uv run pytest            # 8 unit tests, no network or key needed
uv run rag build         # downloads the corpus and builds both indexes into ./index
export ANTHROPIC_API_KEY=...
uv run rag ask           # interactive assistant
```

These steps were verified on a fresh clone in an empty directory: install, tests,
index build, and identical retrieval metrics to the ones reported below. The index is
not committed (it is rebuilt deterministically by `rag build`); everything else the
commands need is in the repository.

Inside `rag ask`, type a question. `/show 3` prints the full text of source chunk 3,
`/quit` exits. Each answer shows a status line, the answer with `[n]` markers, and the
document ID and URL behind each marker.

```text
question> How do I split a long document into chunks that fit the model context window?

Answered from the knowledge source
Use a LangChain text splitter. Text splitters work in three steps [1]: ...
Size chunks in tokens to match the context window. The extraction guide's "brute force"
approach splits documents so each chunk fits the LLM's context window, using
TokenTextSplitter [2]: ...

Sources
  [1] langchainjs/examples/src/indexes/markdown_text_splitter.ts_0_4027
      https://github.com/langchain-ai/langchainjs/blob/main/examples/src/indexes/markdown_text_splitter.ts
  [2] langchainjs/docs/core_docs/docs/how_to/extraction_long_text.ipynb_0_7441
      https://github.com/langchain-ai/langchainjs/blob/main/docs/core_docs/docs/how_to/extraction_long_text.ipynb
  ...
0.3s retrieval, 8.2s generation, $0.106, claude-opus-5-5
```

(Real output, shortened.)

Options: `--model claude-haiku-5-5`, `--k 8`, `--mode bm25|dense|hybrid`. Every command
and option is listed in the [command-line reference](docs/cli.md).

### Visual explorer

```bash
uv run rag serve        # then open http://127.0.0.1:8000/rag_explorer.html
                        #       and http://127.0.0.1:8000/architecture.html
```

The RAG explorer shows, in 3D, what each search found for a question, which eight
chunks reached the model, and which chunks the dataset labels as relevant. It ships
with eight saved test questions, from best to worst. With `rag serve` running you can
also type a new question into the page and it is answered by the same pipeline as the
CLI. The server listens on localhost only. How to read and drive both pages is in
[docs/presentation.md](docs/presentation.md).

### Reproduce the evaluation

```bash
uv run pytest                           # unit tests, no network
uv run rag eval-retrieval --split dev   # free: uses only the dataset's labels
./run_test_evals.sh                     # full held-out evaluation, about 20 min and $35
```

Each run writes `results/<name>/records.jsonl` (one record per question, with the
answer, citations and judge verdicts), `summary.json` and `settings.json`. The files
from my runs are committed (`results/test_opus/` and so on), so every number below can
be traced to a record. The script writes to new folders, `results/rerun_*`, and leaves
those untouched. LLM output varies between runs, so expect numbers within a few points
of mine, not identical ones.

A run that is interrupted resumes where it stopped. A run folder holds one
configuration: reusing a name with a different model or context size is an error.

## Architecture

```mermaid
flowchart LR
    subgraph Build["Build once"]
        C[(Corpus<br/>49,514 chunks)] --> B[BM25 index<br/>full chunk text]
        C --> E[Embedding model<br/>bge-small, local] --> M[Vector matrix<br/>49,514 x 384]
    end
    subgraph Answer["Answer a question"]
        Q[Question] --> KS[Keyword search<br/>top 100]
        Q --> VS[Vector search<br/>top 100]
        KS --> F[Rank fusion<br/>RRF]
        VS --> F
        F --> X[Top 8 chunks<br/>duplicates removed]
        X --> L[LLM<br/>one call, JSON out]
        L --> V[Citation check<br/>every n maps to a chunk]
        V --> A[Answer + status<br/>+ sources]
    end
    B -.-> KS
    M -.-> VS
```

```mermaid
sequenceDiagram
    participant U as User (CLI)
    participant R as Retriever
    participant G as Generator (Claude)
    participant V as Citation check
    U->>R: question
    R->>R: BM25 top 100 + vector top 100, fuse by rank
    R->>G: 8 numbered chunks + question
    G->>V: {status, answer with [n] markers}
    V->>U: answer, status, document ID and URL per marker
```

| Module | Role |
|---|---|
| `src/kpn_rag/config.py` | Every setting that affects results |
| `src/kpn_rag/data.py` | Dataset loading, deterministic dev/test split |
| `src/kpn_rag/index.py` | Builds the BM25 index and the embedding matrix |
| `src/kpn_rag/retrieve.py` | BM25, vector and hybrid search |
| `src/kpn_rag/generate.py` | Prompt, answer schema, citation parsing and validation |
| `src/kpn_rag/llm.py` | One function around the Anthropic Messages API |
| `src/kpn_rag/evaluation/` | Retrieval metrics, LLM judges, answer evaluation |
| `src/kpn_rag/explore.py` | Builds the data the RAG explorer page draws |
| `src/kpn_rag/server.py` | `rag serve`: local web server with a live question endpoint |
| `src/kpn_rag/cli.py` | `rag build`, `ask`, `serve`, `eval-retrieval`, `eval-answers`, `eval-abstention` |

## Key decisions

| Decision | Choice | Why | Alternative not taken |
|---|---|---|---|
| Chunking | Use the dataset's chunks unchanged | Citations must be dataset document IDs, and the relevance labels are per chunk | Re-chunking would break both |
| Retrieval | BM25 + dense embeddings, fused by reciprocal rank | Questions contain exact identifiers (keyword search) and paraphrase (embeddings). Measured on dev: hybrid has the best coverage | Dense only, BM25 only (both measured, see below) |
| Fusion | Reciprocal rank fusion, k=60 | BM25 and cosine scores are on different scales; ranks combine without a weight to tune | Weighted score sum |
| Embeddings | `BAAI/bge-small-en-v1.5`, local | Free, no key needed to reproduce, 7 minutes for the whole corpus | A longer-context model: measured afterwards, a few points better (see ablations) |
| Vector store | One NumPy matrix, exact search | 49,514 vectors: a full scan takes 14 ms and has no recall loss | A vector database solves scale, updates and concurrency, which this prototype does not have |
| Framework | Plain Python and the Anthropic SDK | Small enough that every step is visible and testable | LangChain or LlamaIndex |
| Context size | 8 chunks | On 12 dev questions, 20 chunks doubled the cost with no clear quality gain | 20 chunks |
| Generator | Claude Opus 5.5, set by `RAG_GENERATOR_MODEL` | Best answers; Haiku 5.5 measured as the cheap option | See the model comparison |
| Citations | Model writes `[n]`; code maps n to a document ID | The model never writes an ID, so it cannot invent one that looks valid | Free-text IDs, provider-specific citation APIs |
| Abstention | Model returns `answered`, `partial` or `insufficient` | A retrieval score says a chunk is on topic, not that it contains the answer | Similarity threshold |
| Split | Salted hash of the question ID, 30% dev / 70% test | Independent of row order and random-number libraries | Seeded shuffle |

The question data (answers, nuggets, relevance labels) is used only by the evaluation
code. The assistant sees the corpus and the question, nothing else.

## Evaluation method

**Split.** 203 questions: 61 for development, 142 held out. Retrieval mode, context
size and prompt wording were chosen on dev. The test split was run once, after those
were fixed.

**Retrieval** is scored against the dataset's relevance labels, with no LLM involved:

- *Coverage@k*: share of a question's nuggets with at least one supporting chunk in the top k.
- *Recall@k*: share of all labelled-relevant chunks in the top k.
- *nDCG@10* and *MRR*: ranking quality with binary relevance.

**Answer quality** uses the dataset's nuggets. An LLM judge reads the answer and marks
each nugget supported, partial or missing. Nugget recall gives 1 for supported and 0.5
for partial. The judge also flags answers that contradict the reference answer.

**Citation support.** A second judge call splits the answer into technical claims and,
for each, reads the text of the chunks cited for it: supported, partial, unsupported,
or uncited. This checks the claim against the chunk the user would actually open.

**Abstention** is tested two ways: 12 hand-written out-of-scope questions (six on
unrelated technology, six about LangChain features that do not exist), and a run where
every labelled-relevant chunk is hidden from retrieval.

**Cost and speed** are recorded per question from the API's token counts.

## Results

### Retrieval (test split, 142 questions)

| Search | MRR | nDCG@10 | Coverage@8 | Coverage@20 | Recall@50 |
|---|---|---|---|---|---|
| Keyword (BM25) | **0.407** | **0.205** | 0.404 | 0.495 | 0.295 |
| Vector | 0.296 | 0.143 | 0.344 | 0.462 | 0.234 |
| Hybrid | 0.399 | 0.201 | **0.419** | **0.582** | **0.349** |

Hybrid is clearly better at depth 20 and beyond. In the top 8 to 10 it is level with
keyword search alone. The dev split showed the same pattern (coverage@8: 0.438, 0.363,
0.499), which is why hybrid was chosen. Retrieval takes 14 ms per question.

These numbers are lower bounds: see the note on incomplete labels under Limitations.

### Answers and citations (test split, 142 questions, Claude Opus 5.5)

| Measure | Result |
|---|---|
| Nugget recall | 0.62 |
| Answers contradicting the reference | 1.4% (2 answers) |
| Cited claims: supported / partial / unsupported | 82.2% / 17.5% / 0.4% (1,345 claims) |
| Claims with no citation | 15.7% |
| Citation markers pointing at no chunk | 0 |
| Status: answered / partial / insufficient | 33% / 62% / 5% |
| Time per question: median / 95th percentile | 12.5 s / 19.1 s |
| Tokens per question: input / output | 18,600 / 1,280 |
| Cost per question | $0.10 |

The status the assistant reports tracks answer quality, so it is useful to the user:

| Reported status | Questions | Nugget recall |
|---|---|---|
| answered | 47 | 0.83 |
| partial | 88 | 0.54 |
| insufficient | 7 | 0.20 |

Retrieval sets the ceiling. When at least one labelled-relevant chunk reached the model
(89 questions), nugget recall was 0.71. When none did (53 questions), it was 0.48.

### Model comparison (first 60 test questions, same retrieved chunks)

| Generator | Nugget recall | Cited claims supported | Unsupported | Contradicts reference | Median time | Cost per question |
|---|---|---|---|---|---|---|
| Claude Opus 5.5 | 0.59 | 79.8% | 0.3% | 1.7% | 12.8 s | $0.100 |
| Claude Haiku 5.5 | 0.44 | 76.6% | 2.2% | 11.7% | 8.0 s | $0.0025 |

Haiku is 40 times cheaper and a third faster. It covers fewer key facts and gives
misleading advice far more often (7 of 60 answers against 1). Both were judged by
Claude Opus 5.5.

### Abstention

- **Out-of-scope questions: 12 of 12 refused**, including all six about invented
  LangChain features such as a `QuantumAnnealingRetriever`.
- **Hidden-evidence run (20 test questions):** with every labelled-relevant chunk
  removed, nugget recall fell only from 0.65 to 0.59, no question was refused, and
  cited claims stayed supported (83%). This did not work as an abstention test. It
  shows that the corpus contains many unlabelled chunks that carry the same facts,
  which is direct evidence that the relevance labels are incomplete.
- **False refusals:** 7 of 142 real questions were marked insufficient. Their nugget
  recall was 0.20, so most of these refusals were justified by what was retrieved.

### Retrieval ablations, run afterwards

Two checks made after the main evaluation, prompted by questions about the design.
They touch only retrieval, cost nothing to run, and did not change the shipped system.
Both looked at the test split after the fact, so they are evidence about what to try
next, not a basis for the choices above.

**Does a longer embedding window help?** The shipped model reads 512 tokens of chunks
that average about 1,000. I embedded the corpus with one long-context model,
`gte-modernbert-base`, twice: truncated at 512 tokens and at 1,024
(`experiments/embedding_window.py`, results in `results/ablations/`).

| Test split, hybrid search | nDCG@10 | Coverage@8 | Coverage@20 | Embedding time |
|---|---|---|---|---|
| Shipped: bge-small, 512 tokens | 0.201 | 0.419 | 0.582 | 7 min |
| gte-modernbert-base, 512 tokens | 0.209 | 0.407 | 0.589 | 17 min |
| gte-modernbert-base, 1,024 tokens | **0.230** | **0.462** | **0.610** | 33 min |

Within the same model, doubling the window improved every metric on both splits
(vector-only nDCG@10 on test: 0.138 to 0.157). A larger model at the same 512 tokens
was no better than the small one, so the window matters here and model size does not.
Against the shipped model the gain on test is three to four points. On dev it is mixed:
coverage@20 rose from 0.599 to 0.619 while coverage@8 fell from 0.499 to 0.455. A
longer window is worth adopting, at five times the indexing time, and the answer
evaluation would need rerunning to know what it does to answer quality.

**Is rank fusion better than normalising scores?** (`experiments/fusion_variants.py`)

| Test split | nDCG@10 | Coverage@8 | Coverage@20 |
|---|---|---|---|
| Reciprocal rank fusion (shipped) | 0.201 | 0.419 | **0.582** |
| Linear rank score | 0.199 | 0.439 | 0.573 |
| Min-max scores, BM25 weight 0.3 | 0.182 | 0.419 | 0.505 |
| Min-max scores, BM25 weight 0.5 | 0.216 | 0.442 | 0.564 |
| Min-max scores, BM25 weight 0.7 | **0.221** | **0.444** | 0.544 |

No method clearly wins: the differences are one to two points. A weighted sum is
slightly better at the top with a good weight and the worst option with a poor one.
Rank fusion has no weight to get wrong, which is why it stayed.

### Development findings

- **Context size** (12 dev questions): 8 chunks gave nugget recall 0.54 at $0.10; 20
  chunks gave 0.56 at $0.21. Too few questions to call the difference real.
- **Stricter citation wording** cut uncited claims from 20% to 14% on those questions.
  Nugget recall moved from 0.62 to 0.54, which at 12 questions may be noise or may be
  the price of dropping claims the sources do not back.
- **A parsing bug:** `response[0]` inside a code sample was read as a citation of chunk
  0. Markers inside code are now ignored, with a unit test.

## Example answers

All three are from the held-out test run (`results/test_opus/records.jsonl`).

### Good: complete and grounded (nugget recall 1.0)

Question 78352556, a `MilvusException: Field full_length is not in the hit entity`.

> The line in your installed `milvus.py` doesn't match the current source. In the
> `langchain_community` Milvus vector store in the knowledge source,
> `similarity_search_with_score_by_vector` builds each result pair from `result.score`,
> not `result.full_length` [5] ... Upgrade `langchain-community` to a version whose
> `milvus.py` uses `result.score` [5]. The sources don't say which release made this
> change, so check the installed file after upgrading.

Sources cited: `langchain/libs/community/langchain_community/vectorstores/milvus.py_29455_37668`
and two others. The assistant found the relevant source file, quoted the actual code,
and stated the limit of what the sources say about versions.

Worth noting: the dataset labels all three cited chunks as non-relevant for this
question, yet the judge found the claims supported and every nugget covered. The labels
mark which chunks support a specific nugget, not which chunks can ground a correct
answer.

### Poor: well cited, but misses the point (nugget recall 0.06)

Question 76293427, VRAM use when loading a GPTQ 4-bit model through a pipeline.

> The sources do not cover your exact setup. Nothing here explains how
> `HuggingFacePipeline` or a transformers `pipeline` loads a GPTQ 4-bit checkpoint ...
> What they do cover is a LangChain path where you choose how much of the model goes
> into VRAM: `LlamaCpp` (llama.cpp). `n_gpu_layers` sets how many model layers are
> offloaded to the GPU [6] ...

The reference answer is that transformers cannot load this model directly and AutoGPTQ
is needed. Retrieval returned llama.cpp material instead, with no labelled-relevant
chunk in the top 8. The answer is honest about the gap and every claim is backed, but
it steers the asker to a different solution. High citation support does not mean a
useful answer.

### Abstention: says so instead of guessing

Question 77759685, returning source documents from an LCEL chain.

> The provided sources don't explain how to return source documents from an LCEL RAG
> chain. The closest is a retrieval chain of the form `{"context": retriever,
> "question": RunnablePassthrough()} | prompt | model | StrOutputParser()`, used only
> to demonstrate inspection methods, not to output the retrieved documents [7].

A correct refusal given the chunks, and a retrieval failure: the corpus does contain
the answer, and two of the 22 labelled-relevant chunks were retrieved, but they did not
hold the part that mattered.

## Limitations and trade-offs

**Answer quality is capped by retrieval.** Only 42% of nuggets have a supporting chunk
in the top 8, and 58% in the top 20. The gap between those two is the best argument for
adding a re-ranking step, which I did not build.

**The embedding model reads only the first 512 tokens.** Chunks average about 1,000
tokens, so vector search does not see the second half of a typical chunk. BM25 indexes
the full text, which partly compensates. The ablation above shows a 1,024-token window
improves retrieval by a few points; the shipped system and its answer results still use
512.

**The relevance labels are incomplete,** so retrieval scores are lower bounds. 42% of
the chunks the assistant cited have no label at all, and the hidden-evidence run shows
unlabelled chunks often carry the needed facts.

**The judge is an LLM from the same model family as the generator.** It may favour
answers written in its own style, and there is no human-labelled calibration set. Nugget recall also depends on how the reference answer was written: a correct
answer that solves the problem differently scores low.

**16% of claims carry no citation.** These are mostly connecting statements and
inferences drawn from several chunks. The prompt forbids them and the model still
writes some.

**Speed and cost.** 12.5 s and $0.10 per question with Opus; almost all of both is the
LLM call, since retrieval takes 14 ms. Haiku costs $0.0025 and takes 8 s, with a real
quality drop. Startup takes about 6 s to load the index and the embedding model.

**Scope.** Single-turn only: no follow-up questions or conversation memory. The index
is in memory and rebuilt from scratch; there is no incremental update. English only.

**Small samples.** The dev experiments used 12 questions and the model comparison 60.
Differences of a few points on those are not reliable.

## Lessons learned

- **Measure retrieval before touching the prompt.** The free, label-based metrics
  showed within a minute that keyword search beats this embedding model on this corpus,
  which I would not have guessed.
- **Citation support and usefulness are different things.** The poor example above is
  fully grounded and still unhelpful. Both need measuring.
- **A status field makes abstention measurable.** Reported status lines up with nugget
  recall (0.83, 0.54, 0.20), so it carries real information for the user.
- **An evaluation that fails teaches something.** The hidden-evidence run did not test
  abstention, but it exposed how incomplete the labels are.
- **Look at records, not only averages.** The `response[0]` citation bug was visible
  only by reading individual answers.

What I would do next, in order: a cross-encoder re-ranker over the top 50; adopting
the longer embedding window and rerunning the answer evaluation; adding the neighbouring chunks of each hit from the
same file; and an agentic variant where the model issues its own follow-up searches.
Each would be measured against this baseline on the same held-out questions.

## Repository layout

```text
src/kpn_rag/          assistant and evaluation code
tests/                unit tests for the split, fusion, citation parsing and metrics
docs/cli.md           command-line reference
docs/presentation.md  guide to the two interactive pages
data/out_of_scope.jsonl   the 12 out-of-scope questions
results/              records and summaries of every evaluation run reported above
presentation/         two interactive three.js pages
run_test_evals.sh     reruns the held-out evaluation
experiments/          two retrieval ablations run after the main evaluation
```

The two pages open directly in a browser, with no server:

- `presentation/architecture.html` walks through the pipeline step by step (arrow keys).
- `presentation/rag_explorer.html` shows eight real test questions. "Results view" lays
  out one question's chunks in their own space; "Corpus view" places them in a sample of
  the whole corpus. Click any dot or card to read the chunk. Live questions need
  `uv run rag serve`.

`uv run python presentation/export_data.py` regenerates their data from `results/`.
The corpus view is a 3D projection that keeps about 15% of the variance of the
384-dimensional vectors, so distances in it are approximate.
