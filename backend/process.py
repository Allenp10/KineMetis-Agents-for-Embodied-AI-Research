import asyncio
import os
import shutil
import sys
import time

import psutil

from .security import host_enabled
from .store import clean


def terminate(pid):
    try:
        parent = psutil.Process(pid)
        for proc in parent.children(recursive=True) + [parent]:
            try:
                proc.kill()
            except psutil.Error:
                pass
    except psutil.Error:
        pass


async def run(
    e,
    t,
    argv,
    emit=None,
    internal=False,
    timeout=None,
    cid=None,
    quiet=False,
    memory=None,
):
    """Run one process. A quiet one keeps its lines out of the journal and only calls emit."""
    root = e.s.folder(t)
    cfg = e.config
    cid = cid or t["call"]
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP", "LANG")
    }
    env.update(
        PYTHONIOENCODING="utf-8",
        PYTHONUNBUFFERED="1",
        GIT_TERMINAL_PROMPT="0",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
    )
    docker = cfg["execution"] == "docker" and not internal
    if (
        not internal
        and not docker
        and not (cfg["execution"] == "host" and host_enabled())
    ):
        raise PermissionError("Custom commands disabled")
    if docker:
        if "," in str(root) or not argv or argv[0].startswith("-"):
            raise ValueError("Invalid runner inputs")
        user = (
            f"{os.getuid()}:{os.getgid()}"
            if os.name == "posix" and os.getuid()
            else "65534:65534"
        )
        argv = [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--user",
            user,
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,nodev,size=128m",
            "--env",
            "HOME=/tmp",
            "--name",
            "kinemetis-" + cid,
            "--network=none",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=96",
            "--cpus=2",
            "--memory",
            str(cfg["memory_mb"]) + "m",
            "--mount",
            f"type=bind,source={root},target=/work",
            "-w",
            "/work",
            "kinemetis-runner",
            *argv,
        ]
    elif argv[0] == "python":
        argv = [sys.executable, *argv[1:]]
    elif not os.path.isabs(argv[0]):
        binary = shutil.which(argv[0])
        if not binary:
            raise FileNotFoundError
        argv = [binary, *argv[1:]]
    launch = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *argv, cwd=root, env=env, stdin=-3, stdout=-1, stderr=-1
        )
    )
    try:
        p = await asyncio.shield(launch)
    except asyncio.CancelledError:
        p = await launch
        terminate(p.pid)
        await p.communicate()
        raise
    start = time.monotonic()
    e.s.log(
        t, "worker", "process", "Process started", pid=p.pid, argv=argv, correlation=cid
    )
    output = {"stdout": "", "stderr": ""}

    async def drain(stream, key):
        count = 0
        # Assemble a complete line before redaction, including split JSONL events.
        pending = b""
        while True:
            block = await stream.read(4096)
            count += len(block)
            if count > 4000000:
                raise RuntimeError("Output limit")
            pending += block
            end = pending.rfind(b"\n") + 1 if block else len(pending)
            if len(pending) - end > 262144:
                raise RuntimeError("Line limit")
            if not end and block:
                continue
            if not end:
                break
            text = clean(pending[:end].decode(errors="replace"))
            pending = pending[end:]
            output[key] = (output[key] + text)[-12000:]
            if not quiet and not t.get("benchmark"):
                e.s.log(t, "worker", key, text, correlation=cid)
            if emit:
                emit(text, key)
            if not block:
                break

    async def monitor():
        while p.returncode is None:
            try:
                proc = psutil.Process(p.pid)
                mem = sum(
                    x.memory_info().rss for x in [proc] + proc.children(recursive=True)
                )
                if mem > (memory or cfg["memory_mb"]) * 1048576:
                    raise MemoryError
            except psutil.Error:
                pass
            await asyncio.sleep(0.3)

    try:
        async with asyncio.timeout(timeout or cfg["timeout"]):
            await asyncio.gather(
                drain(p.stdout, "stdout"),
                drain(p.stderr, "stderr"),
                p.wait(),
                monitor(),
            )
    finally:
        if p.returncode is None:
            terminate(p.pid)
            await p.communicate()
            if docker:
                cleanup = await asyncio.create_subprocess_exec(
                    "docker",
                    "rm",
                    "-f",
                    "kinemetis-" + cid,
                    env=env,
                    stdout=-3,
                    stderr=-3,
                )
                await cleanup.wait()
    return dict(**output, exit=p.returncode, seconds=time.monotonic() - start)
