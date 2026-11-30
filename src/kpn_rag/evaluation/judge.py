"""LLM judges: does the answer contain the key facts, and do citations support it."""

from ..data import Query
from ..generate import Answer
from ..llm import LLMResult, call_json

NUGGET_SYSTEM = """You grade an answer to a technical question against a list of \
nuggets: the key facts a good answer should contain. For each nugget decide whether \
the answer conveys it:
- "supported": the answer states the fact, in any wording.
- "partial": the answer conveys some of it but misses an essential part.
- "missing": the answer does not convey it.
Judge only what the answer says; do not credit facts it leaves out. Also set \
`contradicts_reference` to true if the answer gives advice that conflicts with the \
reference answer in a way that would mislead the asker."""

NUGGET_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "nugget": {"type": "integer"},
                    "verdict": {"type": "string", "enum": ["supported", "partial", "missing"]},
                },
                "required": ["nugget", "verdict"],
                "additionalProperties": False,
            },
        },
        "contradicts_reference": {"type": "boolean"},
        "comment": {"type": "string"},
    },
    "required": ["verdicts", "contradicts_reference", "comment"],
    "additionalProperties": False,
}

CITATION_SYSTEM = """You audit the citations of an answer. The answer cites source \
chunks with markers like [3]. You are given the answer and the full text of every \
cited chunk.

Break the answer into its substantive technical claims (skip greetings, transitions \
and statements about what the sources lack). For each claim list the chunk numbers \
cited for it and give a verdict based only on those chunks:
- "supported": the cited chunks state or directly show the claim.
- "partial": they support part of the claim, or support it only by inference.
- "unsupported": they do not support it.
- "uncited": the claim has no citation marker.
Be strict: a chunk about the same topic that does not state the claim is not support."""

CITATION_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "cited": {"type": "array", "items": {"type": "integer"}},
                    "verdict": {
                        "type": "string",
                        "enum": ["supported", "partial", "unsupported", "uncited"],
                    },
                },
                "required": ["claim", "cited", "verdict"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


def judge_nuggets(query: Query, answer_text: str, model: str) -> LLMResult:
    nuggets = "\n".join(f"{i}. {n.text}" for i, n in enumerate(query.nuggets, start=1))
    user = (
        f"<question>\n{query.question}\n</question>\n\n"
        f"<reference_answer>\n{query.reference_answer}\n</reference_answer>\n\n"
        f"<nuggets>\n{nuggets}\n</nuggets>\n\n"
        f"<answer_to_grade>\n{answer_text}\n</answer_to_grade>"
    )
    return call_json(model, NUGGET_SYSTEM, user, NUGGET_SCHEMA)


def judge_citations(answer: Answer, model: str) -> LLMResult:
    chunks = "\n\n".join(
        f'<chunk number="{n}">\n{answer.contexts[n - 1].text}\n</chunk>'
        for n in answer.cited_numbers
    )
    user = f"<answer>\n{answer.text}\n</answer>\n\n<cited_chunks>\n{chunks}\n</cited_chunks>"
    return call_json(model, CITATION_SYSTEM, user, CITATION_SCHEMA)


def nugget_recall(verdicts: list[dict], n_nuggets: int) -> float:
    """Supported counts 1, partial 0.5, over the number of nuggets.

    Raises if the judge did not return exactly one verdict per nugget, since a
    repeated or missing verdict would silently distort the score.
    """
    numbers = sorted(v["nugget"] for v in verdicts)
    if numbers != list(range(1, n_nuggets + 1)):
        raise ValueError(f"Judge returned verdicts for nuggets {numbers}, expected 1..{n_nuggets}")
    credit = {"supported": 1.0, "partial": 0.5, "missing": 0.0}
    return sum(credit[v["verdict"]] for v in verdicts) / n_nuggets
