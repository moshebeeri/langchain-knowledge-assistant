# Command-line reference

All commands run from the repository root with `uv run rag <command>`. This page is the real `--help` output of each command, with a note on cost. Back to the [README](../README.md).

| Command | Purpose | API cost |
|---|---|---|
| `rag build` | Download the corpus and build both search indexes | None (about 8 minutes, local) |
| `rag ask` | Interactive assistant in the terminal | About $0.10 per question with the default model |
| `rag serve` | Local web server: the presentation pages, with live questions in the RAG explorer | About $0.10 per question asked |
| `rag eval-retrieval` | Retrieval metrics for keyword, vector and hybrid search | None |
| `rag eval-answers` | Generate answers and have the judge grade them | About $0.19 per question (answer plus judging) |
| `rag eval-abstention` | Run the out-of-scope questions | About $0.10 per question |

```mermaid
flowchart LR
    B[rag build] --> A[rag ask]
    B --> S[rag serve]
    B --> R[rag eval-retrieval]
    B --> E[rag eval-answers]
    B --> X[rag eval-abstention]
    E --> P[presentation/export_data.py]
    P --> S
```

The index must exist before any other command. `export_data.py` turns evaluation results into the saved examples the pages show.

## Top-level help

```text
$ uv run rag --help
usage: rag [-h]
           {build,ask,serve,eval-retrieval,eval-answers,eval-abstention} ...

LangChain knowledge assistant

positional arguments:
  {build,ask,serve,eval-retrieval,eval-answers,eval-abstention}
    build               embed the corpus and build both indexes
    ask                 interactive question answering
    serve               local web server: presentation pages with live
                        questions
    eval-retrieval      retrieval metrics for all three modes
    eval-answers        generate and judge answers
    eval-abstention     out-of-scope questions should be refused

options:
  -h, --help            show this help message and exit
```

## rag build

```text
$ uv run rag build --help
usage: rag build [-h]

options:
  -h, --help  show this help message and exit
```

## rag ask

```text
$ uv run rag ask --help
usage: rag ask [-h] [--model MODEL] [--k K] [--mode {bm25,dense,hybrid}]

options:
  -h, --help            show this help message and exit
  --model MODEL         generator model (default: claude-opus-5-5)
  --k K                 chunks sent to the model (default: 8)
  --mode {bm25,dense,hybrid}
                        search method (default: hybrid)
```

## rag serve

```text
$ uv run rag serve --help
usage: rag serve [-h] [--model MODEL] [--port PORT]

options:
  -h, --help     show this help message and exit
  --model MODEL  generator model (default: claude-opus-5-5)
  --port PORT    port on 127.0.0.1 (default: 8000)
```

## rag eval-retrieval

```text
$ uv run rag eval-retrieval --help
usage: rag eval-retrieval [-h] [--split {dev,test}]

options:
  -h, --help          show this help message and exit
  --split {dev,test}  question split (default: dev)
```

## rag eval-answers

```text
$ uv run rag eval-answers --help
usage: rag eval-answers [-h] [--split {dev,test}] [--limit LIMIT]
                        [--model MODEL] [--k K] --name NAME [--mask-relevant]

options:
  -h, --help          show this help message and exit
  --split {dev,test}  question split (default: dev)
  --limit LIMIT       first N questions of the split
  --model MODEL       generator model (default: claude-opus-5-5)
  --k K               chunks sent to the model (default: 8)
  --name NAME         results/<name>/ holds the run
  --mask-relevant     hide judged-relevant chunks
```

## rag eval-abstention

```text
$ uv run rag eval-abstention --help
usage: rag eval-abstention [-h] [--file FILE] [--model MODEL] [--name NAME]

options:
  -h, --help     show this help message and exit
  --file FILE    questions, one JSON object per line
  --model MODEL  generator model (default: claude-opus-5-5)
  --name NAME    results/<name>/ holds the run
```

## Inside `rag ask`

| Input | Effect |
|---|---|
| any text | Ask a question |
| `/show N` | Print the full text of source chunk N from the last answer |
| `/quit` or `/exit` | Leave (Ctrl+D also works) |

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | none | Required for `ask`, `serve`, `eval-answers`, `eval-abstention` |
| `RAG_GENERATOR_MODEL` | `claude-opus-5-5` | Model that writes answers |
| `RAG_JUDGE_MODEL` | `claude-opus-5-5` | Model that grades answers in the evaluation |
| `RAG_EFFORT` | `medium` | Reasoning effort for both |
| `RAG_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model (rebuild the index after changing it) |
| `RAG_INDEX_DIR` | `./index` | Where the index is stored |
