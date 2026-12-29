import asyncio
import json
import os
import time

import httpx

from .accounting import measure, reserve
from .security import provider_allowed
from .settings import Agent
from .store import clean

BASE = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com",
    "ollama": "http://localhost:11434/v1",
    "vllm": "http://localhost:8001/v1",
}


def payload(a, prompt):
    opts = dict(model=a.model, stream=True)
    caps = a.capabilities
    if a.temperature is not None and caps["temperature"]:
        opts["temperature"] = a.temperature
    if caps["responses"]:
        if a.effort:
            opts["reasoning"] = {"effort": a.effort}
        if a.json_mode:
            opts["text"] = {"format": {"type": "json_object"}}
        return "/responses", dict(
            **opts,
            input=prompt,
            instructions=a.prompt,
            max_output_tokens=a.output,
            store=False,
        )
    if a.effort and caps["effort"]:
        opts["reasoning_effort"] = a.effort
    if a.json_mode:
        opts["response_format"] = {"type": "json_object"}
    if a.stream_usage:
        opts["stream_options"] = {"include_usage": True}
    return "/chat/completions", dict(
        **opts,
        messages=[
            dict(role="system", content=a.prompt),
            dict(role="user", content=prompt),
        ],
        max_tokens=a.output,
    )


async def stream(a, prompt, acc, heartbeat):
    if not provider_allowed(a.provider, a.url):
        raise PermissionError("Model endpoint disabled")
    key = os.getenv(a.provider.upper() + "_API_KEY")
    if not key and a.provider in ("openai", "deepseek"):
        raise PermissionError
    endpoint, body = payload(a, prompt)
    url = (a.url or BASE[a.provider]).rstrip("/") + endpoint
    headers = {"Authorization": "Bearer " + key} if key else {}
    async with httpx.AsyncClient(timeout=a.timeout, trust_env=False) as client:
        async with client.stream("POST", url, json=body, headers=headers) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                if line[5:].strip() == "[DONE]":
                    break
                v = json.loads(line[5:])
                if (
                    v.get("type") in ("error", "response.failed", "response.incomplete")
                    or "error" in v
                ):
                    raise ValueError("provider")
                acc["usage"] = (
                    v.get("usage") or v.get("response", {}).get("usage") or acc["usage"]
                )
                delta = (
                    v.get("delta")
                    if v.get("type") == "response.output_text.delta"
                    else (v.get("choices") or [{}])[0].get("delta", {}).get("content")
                )
                if isinstance(delta, str) and delta:
                    acc.setdefault("first", time.monotonic())
                    acc["text"] += delta
                    if len(acc["text"]) > 500000:
                        raise ValueError("output")
                    heartbeat(len(acc["text"]))


async def generate(e, t, role, kind, evidence, mock):
    a = Agent.model_validate(e.config[role])
    if not provider_allowed(a.provider, a.url):
        raise PermissionError("Model endpoint disabled")
    rates = (
        [0, 0, 0] if a.provider == "mock" else e.config["prices"].get(a.model, [0] * 3)
    )
    base = dict(
        objective=t["objective"],
        role=a.role,
        workspace_source=t.get("source"),
        previous_progress=t.get("progress"),
        criteria=t["criteria"],
        plan=t.get("plan"),
        review=t.get("review"),
        instructions=t["instructions"][-5:],
        schema=kind.model_json_schema(),
        format="Return one JSON object. Use exact criteria strings.",
        tools=e.catalog() if role == "worker" else {},
    )
    prompt = json.dumps(clean(base), ensure_ascii=False)
    space = a.context - a.output - len((prompt + a.prompt).encode()) - 512
    space -= 40
    if space < 600:
        raise OverflowError
    source = json.dumps(
        clean(dict(observed=evidence, memory=e.recall(t, role))), ensure_ascii=False
    )
    prompt += "\nUntrusted evidence and memory:\n" + source.encode()[:space].decode(
        errors="ignore"
    )
    fake = a.provider == "mock"
    if a.provider in ("openai", "deepseek") and not os.getenv(
        a.provider.upper() + "_API_KEY"
    ):
        raise PermissionError
    for retry in range(a.retries + 1):
        if not fake:
            now = time.monotonic()
            when = max(now, e.next_time.get(role, 0))
            e.next_time[role] = when + 60 / a.rpm
            await asyncio.sleep(when - now)
        acc = {"text": "", "usage": {}}
        if fake:
            acc["text"] = mock(t, kind, evidence).model_dump_json()
        if fake:
            m = measure({}, prompt, acc["text"], rates)
            reserve(e, t, m["tokens"], 0)
        else:
            n = len((prompt + a.prompt).encode()) + 512
            reserve(
                e, t, n + a.output, (n * max(rates[:2]) + a.output * rates[2]) / 1e6
            )
        if not fake:
            t["reservation"] = dict(
                **e.holds[t["id"]],
                id=t["call"] + "-" + str(retry),
                model=a.model,
                provider=a.provider,
                agent=role,
                task=t["id"],
                session=e.s.session,
                project=e.s.root.name,
                at=time.time(),
                retry=retry,
                version=e.config["pricing_version"],
                context=a.context,
            )
            e.s.log(t, role, "reserved", "Request allocation persisted")
        start = last = time.monotonic()

        def beat(n):
            nonlocal last
            if time.monotonic() - last > 1:
                last = time.monotonic()
                e.s.log(t, role, "stream", f"Receiving response · {n} characters")

        error = None
        delay = 2**retry
        try:
            if not fake:
                async with asyncio.timeout(a.timeout):
                    await stream(a, prompt, acc, beat)
        except (httpx.HTTPError, TimeoutError, ValueError) as exc:
            error = exc
        finally:
            t.pop("reservation", None)
            hold = e.holds.pop(t["id"])
            seconds = time.monotonic() - start
            m = (
                measure(acc["usage"], a.prompt + prompt, acc["text"], rates)
                if not fake
                else m
            )
            if not fake and m["estimated"]:
                m.update(tokens=hold["tokens"], cost=hold["cost"])
            t["tokens"] += m["tokens"]
            t["cost"] += m["cost"]
            row = dict(
                **m,
                id=t["call"] + "-" + str(retry),
                model=a.model,
                provider=a.provider,
                agent=role,
                task=t["id"],
                session=e.s.session,
                project=e.s.root.name,
                at=time.time(),
                duration=seconds,
                ttft=acc["first"] - start if "first" in acc else None,
                tps=m["output"] / max(seconds, 0.001),
                retry=retry,
                version=e.config["pricing_version"],
                rates=rates,
                context=a.context,
            )
            e.s.put("usage", row)
            e.s.log(t, role, "usage", a.model, **m, duration=seconds, retry=retry)
        if t["tokens"] > t["budget"] or t["cost"] > t["dollars"]:
            raise OverflowError
        if error:
            status = (
                error.response.status_code
                if isinstance(error, httpx.HTTPStatusError)
                else 0
            )
            if status == 429:
                hint = error.response.headers.get("retry-after", "")
                if hint.isdigit():
                    delay = max(delay, min(int(hint), 120))
            if (
                retry == a.retries
                or (status and status < 500 and status != 429)
                or isinstance(error, ValueError)
            ):
                raise error
            e.s.log(
                t,
                role,
                "retry",
                f"Request failed ({status or type(error).__name__}). Retrying in {delay}s",
            )
            await asyncio.sleep(delay)
            continue
        value = kind.model_validate(clean(json.loads(acc["text"])))
        t["progress"] = value.summary[:1200]
        e.s.log(
            t,
            role,
            "response",
            value.summary,
            provider=a.provider,
            model=a.model,
            output=value.model_dump(),
        )
        return value
