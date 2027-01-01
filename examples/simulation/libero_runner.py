"""Ubuntu WSL2 or Linux only. No policy downloads and no physical interfaces."""

import hashlib
import importlib.metadata as md
import json
import os
import re
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / ".libero"
PYTHON = BASE / "venv/bin/python"
POLICY = BASE / "smolvla_libero"
REPORT = Path("readiness.json")
VLM = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
PINS = BASE.parent / "configs/libero-assets.json"


def write_report(data):
    tmp = REPORT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf8")
    tmp.replace(REPORT)


def progress(stage):
    print("km.stage " + stage, flush=True)


def observe(child):
    """Translate simulator output into a finite list of milestones. Never forward raw logs."""
    markers = [
        (b"Making environment", "environment"),
        (b"Making policy.", "policy"),
        (b"Running rollout", "episode"),
        (b"Overall Aggregated Metrics", "recording"),
    ]
    current = -1
    tail = b""
    for chunk in iter(lambda: child.stderr.read1(8192), b""):
        tail = (tail + chunk)[-16384:]
        for i, (marker, stage) in enumerate(markers):
            if i > current and marker in tail:
                progress(stage)
                current = i
    return tail


def valid_assets(revision):
    try:
        manifest = json.loads((BASE / "assets.json").read_text())
        pins = json.loads(PINS.read_text())
        if any(
            manifest[k] != pins[k]
            for k in ("lerobot/smolvla_libero", VLM, "policy_sha256", "config_sha256")
        ):
            return False
        vlm = manifest[VLM]
        hub = BASE / "cache/hub" / ("models--" + VLM.replace("/", "--"))
        config = (POLICY / "config.json").read_bytes()
        if not (
            re.fullmatch("[0-9a-f]{40}", revision)
            and manifest["lerobot/smolvla_libero"] == revision
            and re.fullmatch("[0-9a-f]{40}", vlm)
            and (hub / "refs/main").read_text().strip() == vlm
            and (hub / "snapshots" / vlm / "config.json").is_file()
            and (hub / "snapshots" / vlm / "tokenizer.json").is_file()
            and (hub / "snapshots" / vlm / "model.safetensors").is_file()
            and hashlib.sha256(config).hexdigest() == manifest["config_sha256"]
            and json.loads(config)["vlm_model_name"] == VLM
        ):
            return False
        with (POLICY / "model.safetensors").open("rb") as f:
            return (
                hashlib.file_digest(f, "sha256").hexdigest()
                == manifest["policy_sha256"]
            )
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def environment(egl_device=None):
    """Leave CUDA_VISIBLE_DEVICES unset. Robosuite reads it as the EGL device number."""
    selected = {} if egl_device is None else {"MUJOCO_EGL_DEVICE_ID": str(egl_device)}
    return {
        **selected,
        "PATH": f"{PYTHON.parent}:/usr/bin:/bin:/usr/lib/wsl/lib",
        "HOME": str(Path.cwd()),
        "HF_HOME": str(BASE / "cache"),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "MUJOCO_GL": "egl",
        "WANDB_MODE": "disabled",
        "HF_HUB_DISABLE_XET": "1",
        "NUMBA_CACHE_DIR": str(BASE / "numba"),
        "PYOPENGL_PLATFORM": "egl",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "LD_LIBRARY_PATH": "/usr/lib/wsl/lib",
    }


def find_egl_device(egl):
    """Index of the first EGL device that starts. Robosuite tries a single device."""
    for index, device in enumerate(egl.eglQueryDevicesEXT()):
        try:
            display = egl.eglGetPlatformDisplayEXT(
                egl.EGL_PLATFORM_DEVICE_EXT, device, None
            )
            if egl.eglInitialize(display, None, None) == egl.EGL_TRUE:
                return index
        except Exception:
            continue
    return None


def inspect():
    versions = {}
    for lib in ("torch", "lerobot", "hf-libero", "mujoco", "transformers"):
        try:
            versions[lib] = md.version(lib)
        except md.PackageNotFoundError:
            pass
    checks = {
        "python312": sys.version_info[:2] == (3, 12),
        "lerobot071": versions.get("lerobot") == "0.7.1",
        "libero": "hf-libero" in versions,
        "mujoco": False,
        "cuda": False,
        "egl": False,
    }
    device = None
    try:
        import torch

        checks["cuda"] = bool(torch.cuda.is_available())
    except Exception:
        pass
    try:
        import mujoco

        checks["mujoco"] = True
        from mujoco.egl import egl_ext

        device = find_egl_device(egl_ext)
        if device is None:
            raise RuntimeError
        # Check the same device the simulator will be told to use.
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(device)
        gl = mujoco.GLContext(32, 32)
        gl.make_current()
        gl.free()
        checks["egl"] = True
    except Exception:
        pass
    print(json.dumps({"versions": versions, "checks": checks, "egl_device": device}))


def diagnose(tail):
    categories = {
        "out of memory": "memory",
        "libtorchcodec": "codec",
        "EGL": "rendering",
        "libGL": "rendering",
        "No module named": "dependency",
        "cannot import name": "dependency",
        "OfflineModeIsEnabled": "cache",
        "LocalEntryNotFoundError": "cache",
        "FileNotFoundError": "files",
        "CUDA": "cuda",
        "rename_map": "cameras",
        "unrecognized arguments": "arguments",
    }
    return next((v for k, v in categories.items() if k in tail), "evaluation")


def main():
    if sys.argv[1] == "inspect":
        inspect()
        return
    checks = {
        "environment": PYTHON.is_file(),
        "policy": (POLICY / "config.json").is_file()
        and (POLICY / "model.safetensors").is_file(),
        "revision": False,
        "assets": False,
        "scenes": (BASE / "scenes.json").is_file()
        and all(
            (
                BASE / "venv/lib/python3.12/site-packages/libero/libero/assets" / folder
            ).is_dir()
            for folder in (
                "articulated_objects",
                "stable_scanned_objects",
                "turbosquid_objects",
                "stable_hope_objects",
                "scenes",
            )
        ),
    }
    progress("checks")
    data = {"checks": checks, "versions": {}}
    env = environment()
    if checks["environment"]:
        probe = subprocess.run(
            [str(PYTHON), "-I", __file__, "inspect"],
            env=env,
            timeout=90,
            stdout=-1,
            stderr=-3,
        )
        if probe.returncode == 0:
            status = json.loads(probe.stdout.splitlines()[-1])
            checks.update(status["checks"])
            data["versions"] = status["versions"]
            data["egl_device"] = status["egl_device"]
            env = environment(status["egl_device"])
        else:
            checks["imports"] = False
    progress("weights")
    if (BASE / "revision.txt").is_file():
        revision = (BASE / "revision.txt").read_text().strip()
        if re.fullmatch("[0-9a-f]{40}", revision):
            data["revision"] = revision
            checks["revision"] = True
            checks["assets"] = valid_assets(revision)
            if checks["assets"]:
                assets = json.loads((BASE / "assets.json").read_text())
                data["policy_sha256"] = assets["policy_sha256"]
                data["vision_revision"] = assets[VLM]
            if checks["scenes"]:
                data["scene_revision"] = json.loads((BASE / "scenes.json").read_text())[
                    "revision"
                ]
                checks["scenes"] = (
                    data["scene_revision"]
                    == json.loads(PINS.read_text())["lerobot/libero-assets"]
                )
    write_report(data)
    if sys.argv[1] == "probe" or not all(checks.values()):
        return
    seed, task_id = int(sys.argv[2]), int(sys.argv[3])
    assert sys.argv[1] == "libero" and 0 <= task_id <= 9
    args = [
        str(PYTHON),
        "-I",
        "-m",
        "lerobot.scripts.lerobot_eval",
        f"--policy.path={POLICY}",
        "--policy.device=cuda",
        '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}',
        "--env.type=libero",
        "--env.task=libero_spatial",
        f"--env.task_ids=[{task_id}]",
        "--eval.batch_size=1",
        "--eval.n_episodes=1",
        "--env.max_parallel_tasks=1",
        "--output_dir=evaluation",
        f"--seed={seed}",
    ]
    # The Linux child retains the lock even if the Windows launcher is cancelled.
    import fcntl

    with (BASE / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress("imports")
        with subprocess.Popen(
            args, env=env, stdin=-3, stdout=-3, stderr=-1, pass_fds=(lock.fileno(),)
        ) as child:
            tail = observe(child)
            status = child.wait()
    if status:
        # Keep only fixed categories and source line numbers from the simulator.
        text = tail.decode(errors="replace")
        data["failure"] = diagnose(text)
        data["frames"] = [
            int(n) for n in re.findall(r'lerobot_eval\.py", line (\d+)', text)[-5:]
        ]
        write_report(data)
        raise SystemExit(2)
    progress("evidence")
    result = Path("evaluation/eval_info.json")
    if not result.is_file() or result.stat().st_size > 1_000_000:
        raise SystemExit(3)
    data["completed"] = dict(
        seed=seed,
        task_id=task_id,
        sha256=hashlib.sha256(result.read_bytes()).hexdigest(),
    )
    write_report(data)


if __name__ == "__main__":
    main()
