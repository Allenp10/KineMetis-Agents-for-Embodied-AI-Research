"""Assemble allowlisted research evidence from recorded bytes, without executing files."""

import io
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile

from . import (
    arm_study,
    benchmarks,
    campaign,
    negotiation,
    tools,
    verification,
    world_review,
    world_study,
)


def bundle(e, t):
    r = t.get("research")
    if not r or t["state"] != "COMPLETED" or r.get("phase") != "Complete":
        raise ValueError("No completed study")
    for kind in (world_review, world_study, campaign):
        if r.get("study") == kind.STUDY:
            return archive_bytes(kind.bundle_files(e, t))
    verification.verify_history(e, t)
    negotiation.verify(e, t)
    if verification.verify(e, t) != r["verified"]:
        raise ValueError("Measurements changed")
    root = e.s.folder(t)
    files = {
        "report.md": t["report"].encode(),
        "evidence.json": json.dumps(r, indent=2, ensure_ascii=False).encode(),
    }
    for item in t["results"]:
        key = item["id"]
        if not re.fullmatch("[a-f0-9]{12}", key):
            raise ValueError("Unexpected run")
        run = e.experiments.records[key]
        prefix = f"runs/{key}/"
        files[prefix + "metrics.json"] = json.dumps(run["metrics"], indent=2).encode()
        expected = {prefix + "source.py": r["source"]}
        for cp in run["checkpoints"]:
            if (
                cp["path"] != prefix + f"q-{cp['step']}.json"
                or type(cp["step"]) is not int
            ):
                raise ValueError("Unexpected checkpoint")
            expected[cp["path"]] = cp["sha256"]
        for name, sha in expected.items():
            with tools.path(root, name).open("rb") as f:
                raw = f.read(1_000_001)
            if len(raw) > 1_000_000 or verification.digest(raw) != sha:
                raise ValueError("File changed")
            files[name] = raw
    return archive_bytes(files)


def simulation_bundle(s, t):
    """Export only the artifacts recorded by the fixed runner, excluding its caches."""
    b = t["benchmark"]
    if t["state"] != "COMPLETED" or b["phase"] != "Finished":
        raise ValueError("Incomplete simulation")
    if b["config"]["mode"] == "reach_study":
        return archive_bytes(arm_study.bundle_files(s.folder(t), b))
    spec = benchmarks.Benchmark.model_validate(b["config"])
    root = s.folder(t)
    result = b["result"]
    expected = {"runner.py": b["source"]}
    files = {
        "report.md": t["report"].encode(),
        "evidence.json": json.dumps(b, indent=2).encode(),
    }
    if spec.mode == "reach":
        expected.update(
            {"trajectories.json": result["sha256"], "arm.xml": b["model_sha256"]}
        )
        if (
            benchmarks.reach_result(
                root, spec, json.dumps({"sha256": result["sha256"]})
            )
            != result
        ):
            raise ValueError("Trajectory scores changed")
    else:
        expected["readiness.json"] = b["readiness_sha256"]
        if spec.mode == "libero":
            if benchmarks.libero_result(root, spec) != result:
                raise ValueError("Episode changed")
            expected["evaluation/eval_info.json"] = result["sha256"]
            if result.get("video_sha256"):
                expected[benchmarks.video_path(spec.task_id)] = result["video_sha256"]
    for name, sha in expected.items():
        limit = 32_000_000 if name.endswith(".mp4") else 1_000_000
        with tools.path(root, name).open("rb") as f:
            raw = f.read(limit + 1)
        if len(raw) > limit or verification.digest(raw) != sha:
            raise ValueError("Artifact changed")
        files[name] = raw
    return archive_bytes(files)


def archive_bytes(files):
    files["SHA256SUMS"] = "".join(
        f"{verification.digest(data)}  {name}\n" for name, data in files.items()
    ).encode()
    out = io.BytesIO()
    with ZipFile(out, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return out.getvalue()
