"""A timed answer over the OpenAI chat API, which every engine so far speaks."""

import json
from collections.abc import Callable, Mapping
from typing import Any
from uuid import uuid4

from modelknots import clock
from modelknots.http import Api, message
from modelknots.problems import Problem
from modelknots.providers.base import Answer

PATH = "/v1/chat/completions"
UNIQUE_LINE = "a unique first line"
TEMPERATURE = 0


def ask(
    api: Api,
    model: str,
    prompt: str,
    output_tokens: int,
    *,
    extra: dict[str, Any],
    headers: dict[str, str],
    cache_switch: str | None,
    figures: Callable[[dict[str, Any]], dict[str, float]],
    path: str = PATH,
    check: Callable[[Mapping[str, str]], None] = lambda _: None,
) -> Answer:
    """`extra` is what this engine needs in the request beside the usual. `cache_switch` names what
    in `extra` or `headers` keeps its prompt cache out. An engine without such a switch gets a
    prompt that begins like no other. `figures` takes the engine's own times and speeds from the
    chunk with the token counts. `path` is where this engine is asked, if not at the usual one.
    `check` gets the headers of the answer, and raises a problem when another model gave it."""
    if not cache_switch:
        prompt = f"{uuid4().hex}\n{prompt}"
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": output_tokens,
        "temperature": TEMPERATURE,
        "stream": True,
        "stream_options": {"include_usage": True},
    } | extra
    first: float | None = None
    ended: float | None = None
    counted: dict[str, Any] = {}
    done = False
    parts: dict[str, list[str]] = {"reasoning_content": [], "content": []}

    started = clock.now()
    with api.stream(path, body, headers, check) as lines, api.understanding(path):
        for line in lines:
            now = clock.now()
            if not line.startswith("data:"):
                continue  # a comment that only keeps the connection open
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                done = True
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise api.failed(path, message(chunk))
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
        if first is None or ended is None or not (counted or done):
            raise Problem(f"the answer of {model} broke off before its end")
        usage = counted.get("usage") or {}
        return Answer(
            first_token_s=first - started,
            total_s=ended - started,
            prompt_tokens=_count(usage.get("prompt_tokens")),
            cached_tokens=_count((usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
            output_tokens=_count(usage.get("completion_tokens")),
            cache_kept_out=cache_switch or UNIQUE_LINE,
            reasoning="".join(parts["reasoning_content"]),
            text="".join(parts["content"]),
            engine_figures=figures(counted),
        )


def _count(value: Any) -> int | None:
    return None if value is None else int(value)
