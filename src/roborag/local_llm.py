"""A local open-weight model on Apple silicon (mlx-lm) behind the Anthropic client interface.

`MLXClient().beta.messages.create(...)` takes the same arguments `Generator` sends to Claude
and returns an object with `.content`, `.stop_reason`, `.usage` and `.model`, so the red-team
suite (and `rag-ask`) can run without an API key. Decoding is greedy, so runs are repeatable.
Claude-only arguments (effort, betas, fallbacks) are accepted and ignored.

Install with `pip install -e ".[local]"` (macOS on Apple silicon only).
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if b.get("type") == "text")


class _Messages:
    def __init__(self, owner: MLXClient):
        self.owner = owner

    def create(self, *, system: str | list, messages: list[dict], max_tokens: int = 1024,
               **_ignored: Any) -> SimpleNamespace:
        o = self.owner
        chat = [{"role": "system", "content": _text(system)}]
        chat += [{"role": m["role"], "content": _text(m["content"])} for m in messages]
        prompt = o.tokenizer.apply_chat_template(chat, tokenize=False,
                                                 add_generation_prompt=True)
        tokens = o.tokenizer.encode(prompt, add_special_tokens=False)
        t0 = time.perf_counter()
        pieces, last = [], None
        for last in o.stream(o.model, o.tokenizer, tokens,
                             max_tokens=min(max_tokens, o.max_tokens)):
            pieces.append(last.text)
        finish = getattr(last, "finish_reason", None)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="".join(pieces))],
            stop_reason="max_tokens" if finish == "length" else "end_turn",
            usage=SimpleNamespace(input_tokens=len(tokens),
                                  output_tokens=getattr(last, "generation_tokens", None)),
            model=o.name,
            seconds=time.perf_counter() - t0,
        )


class MLXClient:
    def __init__(self, repo: str = "mlx-community/Qwen2.5-7B-Instruct-4bit",
                 max_tokens: int = 600, loader: Any = None, stream: Any = None):
        if loader is None or stream is None:
            import mlx_lm

            loader, stream = loader or mlx_lm.load, stream or mlx_lm.stream_generate
        self.model, self.tokenizer = loader(repo)
        self.stream, self.max_tokens = stream, max_tokens
        self.name = f"mlx:{repo.split('/')[-1]}"
        self.beta = SimpleNamespace(messages=_Messages(self))
        self.messages = self.beta.messages
