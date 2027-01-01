"""One excluded pilot only. No participant tools, main-study path or retries."""

import asyncio
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, Self

import httpx
import pydantic
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs" / "evaluation" / "phase2"
MODEL = "qwen3.5:4b"
DIGEST = "d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04"
CAP = 4096
PILOT_HASH = "67b558f5a40706a330a994a23102ef5f87d751b45b8124f4579da65077317944"
URL = "http://127.0.0.1:11434/api/"
ARMS = ("generic", "supervisor")


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Review(Record):
    verdict: Literal["PASS", "FAIL"]
    error_location: Annotated[int, Field(ge=1)] | None
    explanation: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=600)
    ]
    proposed_correction: (
        Annotated[
            str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)
        ]
        | None
    )

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.verdict == "PASS" and (
            self.error_location is not None or self.proposed_correction is not None
        ):
            raise ValueError("Inconsistent verdict")
        return self


class Outcome(Record):
    status: Literal["valid", "invalid", "truncated", "missing"]
    review: Review | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    load_ns: int | None = None
    server_ns: int | None = None


def unique(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("Duplicate field")
    return obj


def classify(data) -> Outcome:
    if not isinstance(data, dict):
        return Outcome(status="missing" if data is None else "invalid")

    def count(k):
        v = data.get(k)
        return v if type(v) is int and v >= 0 else None

    usage = dict(
        input_tokens=count("prompt_eval_count"),
        output_tokens=count("eval_count"),
        server_ns=count("total_duration"),
        load_ns=count("load_duration"),
    )
    msg = data.get("message")
    msg = msg if isinstance(msg, dict) else {}
    content = msg.get("content")
    if data.get("done_reason") == "length" or (data.get("done") is False and content):
        return Outcome(status="truncated", **usage)
    if msg.get("tool_calls"):
        return Outcome(status="invalid", **usage)
    if content is None or (isinstance(content, str) and not content.strip()):
        return Outcome(status="missing", **usage)
    if (
        isinstance(content, str)
        and data.get("done") is True
        and data.get("done_reason") == "stop"
    ):
        try:
            review = Review.model_validate(
                json.loads(content, object_pairs_hook=unique)
            )
            return Outcome(status="valid", review=review, **usage)
        except (ValueError, RecursionError):
            pass
    return Outcome(status="invalid", **usage)


def score(outcome: Outcome, truth: Literal["PASS", "FAIL"]) -> int:
    return int(
        outcome.status == "valid"
        and outcome.review is not None
        and outcome.review.verdict == truth
    )


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def now():
    return datetime.now(UTC).isoformat()


def persist(path, obj):
    with path.open("xb") as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())


def inputs():
    raw = (D / "pilot.json").read_bytes()
    require(sha(raw) == PILOT_HASH, "Unapproved inputs")
    tasks = json.loads(raw)
    prompts = json.loads((D / "prompts.json").read_bytes())
    require(
        list(tasks) == ["A", "B"] and set(prompts) == {"common", *ARMS},
        "Unknown assignment",
    )
    return tasks, prompts


def make_body(task, arm, prompts):
    system = prompts["common"] + "\n\n" + prompts[arm]
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": task["submission"]},
    ]
    schema = Review.model_json_schema()
    options = dict(
        num_ctx=8192,
        num_predict=768,
        temperature=0.4,
        top_p=0.9,
        top_k=20,
        presence_penalty=1.5,
        seed=task["seed"],
    )
    require(len(encode([messages, schema])) + 512 + 768 <= CAP, "Input too large")
    return dict(
        model=MODEL,
        messages=messages,
        format=schema,
        options=options,
        stream=False,
        keep_alive=0,
        truncate=False,
        shift=False,
        think=False,
    )


def requests():
    tasks, prompts = inputs()
    jobs = []
    for case, task in tasks.items():
        pair = []
        for arm in task["order"]:
            body = make_body(task, arm, prompts)
            pair.append({**body, "messages": body["messages"][1:]})
            jobs.append((case, arm, body))
        require(
            pair[0] == pair[1] and set(task["order"]) == set(ARMS), "Unmatched pair"
        )
    return jobs


def audit():
    _, prompts = inputs()
    proposal = (D.parent / "README.md").read_text("utf8")
    docs = (D.parent / "verification.md").read_text("utf8").split("## V", 1)[1]

    def grams(s):
        words = re.findall(r"\w+", s.lower())
        return set(zip(*(words[j:] for j in range(6))))

    overlap = {}
    for arm in ARMS:
        system = prompts["common"] + "\n\n" + prompts[arm]
        require(
            prompts[arm] in proposal and not re.search(r"\d", system), "Prompt drift"
        )
        overlap[arm] = len(grams(system) & grams(docs))
        require(overlap[arm] == 0, "Check prompt overlap")
    return overlap


def protected():
    import win32con
    import win32file

    vault = Path.home() / "KineMetis-Evaluator-Private" / "phase2-evaluator.md"
    require(not (D.parent / "verification-key.md").exists(), "Key still staged")
    # No bytes are read. Deny every other open until the last observation is sealed.
    handle = win32file.CreateFile(
        str(vault), win32con.GENERIC_READ, 0, None, win32con.OPEN_EXISTING, 0, None
    )
    try:
        probe = """import sys,win32file,win32con,pywintypes
try:
    win32file.CreateFile(sys.argv[1],win32con.GENERIC_READ,7,None,win32con.OPEN_EXISTING,0,None)
except pywintypes.error as exc:
    sys.exit(0 if exc.winerror==32 else 2)
sys.exit(1)
"""
        result = subprocess.run(
            [sys.executable, "-I", "-c", probe, str(vault)],
            capture_output=True,
            timeout=10,
        )
        require(result.returncode == 0, "Exclusive access probe failed")
        return handle
    except BaseException:
        handle.Close()
        raise


async def environment(client):
    v = (await client.get("version")).raise_for_status().json()["version"]
    models = (await client.get("tags")).raise_for_status().json()["models"]
    require(
        any(m["name"] == MODEL and m["digest"] == DIGEST for m in models), "Model drift"
    )
    info = (await client.post("show", json={"model": MODEL})).raise_for_status().json()
    require(
        info["details"]["quantization_level"] == "Q4_K_M"
        and False in info["thinking"]["values"],
        "Unsupported model",
    )
    return dict(
        model=MODEL,
        digest=DIGEST,
        ollama=v,
        quantization="Q4_K_M",
        renderer=info["renderer"],
        template_sha256=sha(info["template"].encode()),
        tokenizer=info["model_info"]["tokenizer.ggml.pre"],
        python=platform.python_version(),
        os=platform.platform(),
        httpx=httpx.__version__,
        pydantic=pydantic.__version__,
    )


async def manifest(client):
    files = [
        D / "registration.md",
        D / "prompts.json",
        D / "pilot.json",
        Path(__file__).resolve(),
        ROOT / "tests" / "test_phase2_pilot.py",
        D.parent / "blind-review" / "review.md",
        D.parent / "blind-review" / "review.html",
    ]
    return dict(
        files={f.relative_to(ROOT).as_posix(): sha(f.read_bytes()) for f in files},
        runtime=await environment(client),
        request_hashes=[sha(encode(b)) for _, _, b in requests()],
    )


async def invoke(client, body):
    try:
        async with asyncio.timeout(120):
            r = await client.post("chat", json=body)
            r.raise_for_status()
            try:
                data = r.json()
            except ValueError:
                return Outcome(status="invalid" if r.content.strip() else "missing")
            return classify(data)
    except (TimeoutError, httpx.HTTPError):
        return Outcome(status="missing")


async def main(mode):
    require(mode in ("freeze", "pilot"), "Unsupported mode")
    handle = protected()
    try:
        async with httpx.AsyncClient(
            base_url=URL, trust_env=False, timeout=120, follow_redirects=False
        ) as client:
            plan = await manifest(client)
            freeze_path = D / "freeze.json"
            if mode == "freeze":
                persist(
                    freeze_path,
                    dict(
                        utc=now(),
                        manifest=plan,
                        shared_six_word_sequences=audit(),
                        key_probe="Windows sharing violation 32",
                        keys_in_repository=False,
                        hardware="NVIDIA GeForce RTX 3070 Ti Laptop 8192 MiB, driver 621.01",
                    ),
                )
                print("Frozen. No generation.")
                return
            require(
                plan == json.loads(freeze_path.read_bytes())["manifest"],
                "Freeze mismatch",
            )
            out = D / "observations"
            out.mkdir(exist_ok=False)
            persist(
                out / "start.json",
                dict(
                    utc=now(),
                    freeze=sha(freeze_path.read_bytes()),
                    read_denied_winerror=32,
                ),
            )
            for case, arm, body in requests():
                require(await environment(client) == plan["runtime"], "Runtime drift")
                require(
                    not (await client.get("ps")).raise_for_status().json()["models"],
                    "Local slot occupied",
                )
                tag = case + "-" + arm
                digest = sha(encode(body))
                require(digest in plan["request_hashes"], "Unexpected dispatch")
                persist(
                    out / (tag + ".intent.json"),
                    dict(utc=now(), sha256=digest, reserved=CAP, request=body),
                )
                start = time.monotonic()
                result = await invoke(client, body)
                elapsed = time.monotonic() - start
                i, o = result.input_tokens, result.output_tokens
                charged = CAP if None in (i, o) else i + o
                persist(
                    out / (tag + ".json"),
                    dict(
                        utc=now(),
                        elapsed_s=elapsed,
                        charged=charged,
                        **result.model_dump(),
                    ),
                )
                print("Sealed", tag, flush=True)
                require(
                    charged <= CAP and (o is None or o <= 768), "Accounting discrepancy"
                )
                # Unload is asynchronous. Poll metadata only, never retry a generation.
                for _ in range(60):
                    if not (await client.get("ps")).raise_for_status().json()["models"]:
                        break
                    await asyncio.sleep(0.5)
            persist(
                out / "end.json",
                dict(
                    utc=now(),
                    sealed={
                        f.name: sha(f.read_bytes()) for f in sorted(out.glob("*.json"))
                    },
                ),
            )
    finally:
        handle.Close()


if __name__ == "__main__":
    try:
        asyncio.run(main(sys.argv[1] if len(sys.argv) == 2 else ""))
    except (Exception, KeyboardInterrupt) as exc:
        print("Stopped without replay.", type(exc).__name__)
        sys.exit(1)
