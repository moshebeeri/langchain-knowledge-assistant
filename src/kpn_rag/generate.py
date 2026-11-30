"""Grounded answer generation with validated citations."""

import re
import time
from dataclasses import dataclass

from . import config
from .llm import LLMResult, call_json
from .retrieve import Hit, Retriever

STATUSES = ("answered", "partial", "insufficient")

SYSTEM_PROMPT = """You are a technical assistant answering questions about LangChain \
and its ecosystem. You are given a question and numbered source chunks retrieved from \
a fixed knowledge source (documentation and source code).

The chunks are your only source of facts. Your own background knowledge may help you \
read them, but every technical claim in your answer has to be backed by a chunk, \
because users verify the answer by opening the cited sources.

Citations: put the chunk number in square brackets right after each claim it supports, \
for example "Use `RecursiveCharacterTextSplitter` for this [2]." Cite several chunks as \
[1][4]. Put markers in the prose, not inside code blocks. Only cite a chunk that \
actually states or shows the claim. A technical claim you cannot attach a chunk number \
to does not belong in the answer: leave it out, or say the sources do not cover it.

Decide how well the chunks cover the question and set `status`:
- "answered": the chunks support a complete answer.
- "partial": the chunks support part of it. Answer that part, then say plainly what \
the knowledge source does not cover.
- "insufficient": the chunks do not contain the information needed. Say so in one or \
two sentences and do not guess. A chunk that merely mentions the same topic is not \
evidence for an answer.

Write the answer for a developer: direct, concrete, with short code where it helps."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": list(STATUSES)},
        "answer": {"type": "string"},
    },
    "required": ["status", "answer"],
    "additionalProperties": False,
}

_MARKER = re.compile(r"\[(\d+)\]")
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)  # `items[0]` in code is not a citation


@dataclass(frozen=True)
class Answer:
    status: str
    text: str
    contexts: list[Hit]  # chunk n in the prompt is contexts[n - 1]
    cited_numbers: list[int]  # valid markers, in order of first use
    invalid_markers: list[int]  # markers pointing at no chunk
    llm: LLMResult
    retrieval_seconds: float

    @property
    def cited_ids(self) -> list[str]:
        return [self.contexts[n - 1].doc_id for n in self.cited_numbers]


def format_chunks(hits: list[Hit]) -> str:
    return "\n\n".join(
        f'<chunk number="{n}" document_id="{hit.doc_id}">\n{hit.text}\n</chunk>'
        for n, hit in enumerate(hits, start=1)
    )


def parse_markers(text: str, n_chunks: int) -> tuple[list[int], list[int]]:
    """Split [n] markers into those naming a provided chunk and those that do not."""
    valid: list[int] = []
    invalid: list[int] = []
    prose = _CODE.sub(" ", text)
    for number in (int(m) for m in _MARKER.findall(prose)):
        target = valid if 1 <= number <= n_chunks else invalid
        if number not in target:
            target.append(number)
    return valid, invalid


def generate_answer(question: str, hits: list[Hit], model: str) -> LLMResult:
    user = f"<chunks>\n{format_chunks(hits)}\n</chunks>\n\n<question>\n{question}\n</question>"
    return call_json(model, SYSTEM_PROMPT, user, ANSWER_SCHEMA)


def answer_from_hits(
    question: str, hits: list[Hit], model: str, retrieval_seconds: float = 0.0
) -> Answer:
    llm = generate_answer(question, hits, model)
    valid, invalid = parse_markers(llm.data["answer"], len(hits))
    return Answer(
        status=llm.data["status"],
        text=llm.data["answer"],
        contexts=hits,
        cited_numbers=valid,
        invalid_markers=invalid,
        llm=llm,
        retrieval_seconds=retrieval_seconds,
    )


def answer_question(
    retriever: Retriever,
    question: str,
    model: str = config.GENERATOR_MODEL,
    k: int = config.CONTEXT_CHUNKS,
    mode: str = config.RETRIEVAL_MODE,
) -> Answer:
    started = time.time()
    hits = retriever.search(question, k, mode, dedupe_text=True)
    return answer_from_hits(question, hits, model, time.time() - started)
