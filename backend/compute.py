"""Monotonic execution accounting owned by the single scheduler."""

import asyncio
import time
from contextlib import contextmanager
from dataclasses import dataclass

from .store import uid


@dataclass
class Span:
    id: str
    task: str
    kind: str
    run_id: str | None
    gpu: bool
    start: float
    at: float
    samples: int = 0
    utilization_sum: float = 0
    peak: int | None = None
    last_reading: float = 0
    outcome: str = ""  # set by the work itself when it ended early without an error

    def sample(self, health):
        gpu = health.get("gpu")
        stamp = health.get("at", 0)
        if not self.gpu or not gpu or stamp < self.at or stamp <= self.last_reading:
            return
        if (
            len(gpu) < 2
            or type(gpu[0]) not in (int, float)
            or not 0 <= gpu[0] <= 100
            or type(gpu[1]) is not int
            or gpu[1] < 0
        ):
            return
        self.last_reading = stamp
        self.samples += 1
        self.utilization_sum += gpu[0]
        self.peak = max(self.peak or 0, gpu[1])


class Meter:
    def __init__(self, store):
        self.s = store
        self.live: dict[str, Span] = {}
        self.last = 0.0
        # Preserve only time observed before a crash. Never bill controller downtime.
        with store.db:
            store.db.execute(
                "UPDATE compute_spans SET status='interrupted' WHERE status='active'"
            )

    def save(self, span, now, status):
        self.s.db.execute(
            """UPDATE compute_spans SET wall_seconds=?,status=?,samples=?,utilization_sum=?,peak_device_mib=? WHERE id=?""",
            (
                max(0, now - span.start),
                status,
                span.samples,
                span.utilization_sum,
                span.peak,
                span.id,
            ),
        )

    def checkpoint(self, health):
        now = time.monotonic()
        if not self.live or now - self.last < 1:
            return
        self.last = now
        with self.s.db:
            for span in self.live.values():
                span.sample(health)
                self.save(span, now, "active")

    @contextmanager
    def track(self, t, kind, run_id=None, *, gpu=False, experiment=None):
        key = t["id"]
        if key in self.live:
            raise RuntimeError("Overlapping work on one task")
        span = Span(uid(), key, kind, run_id, gpu, time.monotonic(), time.time())
        with self.s.db:
            self.s.db.execute(
                """INSERT INTO compute_spans(id,task,session,kind,run_id,started,gpu_slot,status)
                            VALUES (?,?,?,?,?,?,?,'active')""",
                (span.id, key, self.s.session, kind, run_id, span.at, int(gpu)),
            )
        self.live[key] = span
        status = "finished"
        try:
            yield span
            end_state = experiment["state"] if experiment else t["state"]
            if end_state in ("FAILED", "CANCELLED"):
                status = end_state.lower()
            elif (
                end_state == "WAITING_FOR_HUMAN"
                and (t.get("benchmark") or {}).get("phase") == "Stopped"
            ):
                status = "stopped"
            status = span.outcome or status
        except asyncio.CancelledError:
            status = "cancelled" if t["state"] == "CANCELLED" else "interrupted"
            raise
        except BaseException:
            status = "failed"
            raise
        finally:
            self.live.pop(key)
            with self.s.db:
                self.save(span, time.monotonic(), status)

    def summary(self, task=None, limit=0):
        where = " WHERE task=?" if task else ""
        args = (task,) if task else ()
        rows = self.s.db.execute(
            """
        SELECT task, sum(wall_seconds),sum(gpu_slot*wall_seconds),sum(status='interrupted'),
               count(*),sum(samples),sum(utilization_sum),max(peak_device_mib)
        FROM compute_spans"""
            + where
            + " GROUP BY task",
            args,
        )
        by_task = {}
        for key, wall, gpu, interrupted, count, samples, total, peak in rows:
            by_task[key] = dict(
                wall_seconds=wall,
                gpu_seconds=gpu,
                interrupted=interrupted,
                spans=count,
                device_samples=samples,
                device_mean_percent=total / samples if samples else None,
                device_peak_mib=peak,
                active=False,
            )
        now = time.monotonic()
        for key, span in self.live.items():
            if key not in by_task:
                continue
            saved = self.s.db.execute(
                "SELECT wall_seconds FROM compute_spans WHERE id=?", (span.id,)
            ).fetchone()[0]
            extra = max(0, now - span.start - saved)
            by_task[key]["active"] = True
            by_task[key]["wall_seconds"] += extra
            if span.gpu:
                by_task[key]["gpu_seconds"] += extra
        out = {
            k: sum(item[k] for item in by_task.values())
            for k in ("wall_seconds", "gpu_seconds", "interrupted", "spans")
        }
        out.update(
            wall_hours=out["wall_seconds"] / 3600,
            gpu_hours=out["gpu_seconds"] / 3600,
            tasks=by_task,
        )
        if limit:
            recent = self.s.db.execute(
                """SELECT id,task,kind,run_id,started,wall_seconds,gpu_slot,status FROM compute_spans"""
                + where
                + " ORDER BY started DESC LIMIT ?",
                (*args, limit),
            )
            out["recent"] = [
                dict(
                    id=i,
                    task=k,
                    kind=kind,
                    run_id=run,
                    started=start,
                    wall_seconds=max(w, now - self.live[k].start)
                    if status == "active" and k in self.live
                    else w,
                    gpu_slot=bool(slot),
                    status=status,
                )
                for i, k, kind, run, start, w, slot, status in recent
            ]
        return out
