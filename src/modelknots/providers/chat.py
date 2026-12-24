"""A timed answer over the OpenAI chat API, which every engine so far speaks."""

import json
import time
from collections.abc import Callable
from typing import Any

from modelknots.problems import Problem
from modelknots.providers.base import Answer
from modelknots.providers.http import Api, message

PATH = "/v1/chat/completions"


def ask(
    api: Api,
    model: str,
    prompt: str,
    output_tokens: int,
    *,
    extra: dict[str, Any],
    headers: dict[str, str],
    figures: Callable[[dict[str, Any]], dict[str, float]],
) -> Answer:
    """`extra` is what this engine needs in the request beside the usual. `figures` takes the
    engine's own times and speeds from the chunk with the token counts."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    } | extra
    first: float | None = None
    ended: float | None = None
    counted: dict[str, Any] | None = None
    parts: dict[str, list[str]] = {"reasoning_content": [], "content": []}

    started = time.perf_counter()
    with api.stream(PATH, body, headers) as lines, api.understanding(PATH):
        for line in lines:
            now = time.perf_counter()
            if not line.startswith("data:"):
                continue  # a comment that only keeps the connection open
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise api.failed(PATH, message(chunk))
            if chunk.get("usage"):
                counted = chunk
            for choice in chunk.get("choices") or ():
                for kind, texts in parts.items():
                    # Empty text is no token: engines send it while they still read the prompt.
                    if text := (choice.get("delta") or {}).get(kind):
                        texts.append(text)
                        first = first or now
                if choice.get("finish_reason"):
                    ended = now
        if first is None or ended is None or counted is None:
            raise Problem(f"the answer of {model} broke off before its end")
        usage = counted["usage"]
        return Answer(
            first_token_s=first - started,
            total_s=ended - started,
            prompt_tokens=int(usage["prompt_tokens"]),
            cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            output_tokens=int(usage["completion_tokens"]),
            reasoning="".join(parts["reasoning_content"]),
            text="".join(parts["content"]),
            engine_figures=figures(counted),
        )
