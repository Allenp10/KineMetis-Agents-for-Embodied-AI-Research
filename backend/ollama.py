"""Native local chat. Never use provider text or private fields as tool authority."""

import json

from .responses import InvalidReply


class ContextLimit(InvalidReply):
    """A prompt or response did not fit the configured window."""


class PromptTooLarge(ContextLimit):
    """The full input failed before generation."""


def payload(a, prompt, schema):
    options = {"num_ctx": a.context, "num_predict": a.output}
    if a.temperature is not None:
        options["temperature"] = a.temperature
    body = dict(
        model=a.model,
        stream=True,
        messages=[
            dict(role="system", content=a.prompt),
            dict(role="user", content=prompt),
        ],
        options=options,
        truncate=False,
        shift=False,
        keep_alive=0,
    )
    if a.json_mode:
        body["format"] = schema or "json"
        if (
            a.model.lower().startswith("qwen3.5:")
            and schema
            and schema.get("title") == "Action"
        ):
            # Reserve the worker's generation budget for the structured action.
            body["think"] = False
    return "/api/chat", body


def context_error(message):
    # Match known server diagnostics without exposing any response content.
    return isinstance(message, str) and any(
        marker in message.lower()
        for marker in (
            "context length",
            "context window",
            "input too long",
            "prompt too long",
            "input length exceeds",
            "context size",
        )
    )


async def chunks(response, acc):
    if response.status_code in (400, 413, 500):
        data = await response.aread()
        if response.status_code == 413 or context_error(
            data[:2048].decode(errors="ignore")
        ):
            raise PromptTooLarge("Ollama rejected the full prompt at this context size")
    response.raise_for_status()
    async for line in response.aiter_lines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            raise InvalidReply("Incomplete Ollama stream") from None
        if not isinstance(event, dict):
            raise InvalidReply("Invalid Ollama stream")
        if "error" in event:
            if context_error(event["error"]):
                raise ContextLimit("Ollama ran out of context")
            raise ValueError("provider")
        message = event.get("message") or {}
        if not isinstance(message, dict) or message.get("tool_calls"):
            raise InvalidReply("Unexpected Ollama message")
        yield message.get("content", "")
        if event.get("done") is True:
            i, o = event.get("prompt_eval_count"), event.get("eval_count")
            if all(type(n) is int and n >= 0 for n in (i, o)):
                acc["usage"] = dict(
                    prompt_tokens=i, completion_tokens=o, total_tokens=i + o
                )
            if event.get("done_reason") == "length":
                raise ContextLimit("Ollama stopped at the context or output limit")
            if event.get("done_reason") != "stop":
                raise InvalidReply("Ollama did not confirm a complete response")
            return
    raise InvalidReply("Incomplete Ollama stream")
