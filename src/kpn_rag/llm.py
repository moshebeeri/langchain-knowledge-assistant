"""Thin wrapper around the Anthropic Messages API with JSON-schema output."""

import json
import time
from dataclasses import dataclass
from functools import lru_cache

import anthropic

from . import config


@dataclass(frozen=True)
class LLMResult:
    data: dict
    input_tokens: int
    output_tokens: int
    seconds: float
    model: str

    @property
    def cost_usd(self) -> float:
        price_in, price_out = config.PRICES[self.model]
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1e6


@lru_cache(maxsize=1)
def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic(max_retries=5)


def call_json(model: str, system: str, user: str, schema: dict) -> LLMResult:
    """One request whose reply is guaranteed to match `schema`."""
    started = time.time()
    response = _client().messages.create(
        model=model,
        max_tokens=config.MAX_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={
            "effort": config.EFFORT,
            "format": {"type": "json_schema", "schema": schema},
        },
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"{model} stopped with {response.stop_reason!r}, not a full reply")
    text = next(block.text for block in response.content if block.type == "text")
    return LLMResult(
        data=json.loads(text),
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        seconds=time.time() - started,
        model=model,
    )
