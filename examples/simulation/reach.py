"""Headless two-link reaching comparison. Only the MuJoCo physics API is used."""

import hashlib
import json
import math
import random
import sys
from pathlib import Path

import mujoco

MODEL = """
<mujoco model="planar reach">
  <option timestep="0.002" integrator="RK4" gravity="0 0 0"/>
  <default>
    <joint type="hinge" axis="0 0 1" damping="0.06" armature="0.03"/>
    <geom type="capsule" size="0.022" mass="0.7"/>
    <motor ctrllimited="true" ctrlrange="-8 8"/>
  </default>
  <worldbody>
    <body>
      <joint name="shoulder"/>
      <geom fromto="0 0 0 0.4 0 0"/>
      <body pos="0.4 0 0">
        <joint name="elbow"/>
        <geom fromto="0 0 0 0.3 0 0"/>
        <site name="tip" pos="0.3 0 0"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="shoulder"/><motor joint="elbow"/></actuator>
</mujoco>
"""


def reach(model, target, damping):
    data = mujoco.MjData(model)
    trace = []
    for i in range(1001):
        if i % 10 == 0:
            mujoco.mj_forward(model, data)
            trace.append([*map(float, data.qpos), *map(float, data.site_xpos[0][:2])])
        if i < 1000:
            data.ctrl[:] = 16 * (target - data.qpos) - damping * data.qvel
            mujoco.mj_step(model, data)
    return trace


def batch(job):
    """Run one controller-approved matrix. No shell, models or external assets."""
    records = []
    xml = {}
    for mass in job["masses"]:
        model_xml = MODEL.replace(
            '<geom fromto="0 0 0 0.3 0 0"/>',
            f'<geom fromto="0 0 0 0.3 0 0" mass="{mass}"/>',
        )
        model = mujoco.MjModel.from_xml_string(model_xml)
        xml[str(mass)] = model_xml
        for seed in job["seeds"]:
            rng = random.Random(seed)
            angles = [rng.uniform(-1, 1), rng.uniform(0.45, 1.9)]
            for gains in job["gains"]:
                records.append(
                    dict(
                        seed=seed,
                        mass=float(model.body_mass[2]),
                        gains=gains,
                        trace=reach(model, angles, gains),
                    )
                )
    raw = json.dumps(
        dict(
            job=job,
            models=xml,
            version=mujoco.__version__,
            python=sys.version.split()[0],
            records=records,
        ),
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    with Path(job["stage"] + ".json").open("xb") as f:
        f.write(raw)
    print(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest())), flush=True)


def main():
    if sys.argv[1] == "--batch":
        return batch(json.loads(sys.argv[2]))
    seed, trials, damping = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    rng = random.Random(seed)
    model = mujoco.MjModel.from_xml_string(MODEL)
    Path("arm.xml").write_text(MODEL, encoding="utf-8")
    rows = []
    for i in range(trials):
        angles = [rng.uniform(-1, 1), rng.uniform(0.45, 1.9)]
        goal = [
            0.4 * fn(angles[0]) + 0.3 * fn(sum(angles)) for fn in (math.cos, math.sin)
        ]
        rows.append(
            dict(
                goal=goal,
                baseline=reach(model, angles, 0.45),
                candidate=reach(model, angles, damping),
            )
        )
        print(json.dumps({"step": i + 1}), flush=True)
    raw = json.dumps(
        dict(
            seed=seed,
            damping=damping,
            version=mujoco.__version__,
            python=sys.version.split()[0],
            trials=rows,
        ),
        allow_nan=False,
    ).encode()
    Path("trajectories.json").write_bytes(raw)
    print(json.dumps({"sha256": hashlib.sha256(raw).hexdigest()}), flush=True)


if __name__ == "__main__":
    main()
