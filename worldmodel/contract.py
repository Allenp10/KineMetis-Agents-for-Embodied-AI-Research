"""Robot data contract. Checks what the recorded numbers mean before any training.

Needs the LIBERO simulator. Prints progress, writes contract.json and comparison images.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from worldmodel.data import Demos, best_shift, moving_windows, split_digest

BOWL = "akita_black_bowl_1"
HORIZONS = (1, 5, 10, 25)


def correlation(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def image_error(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def save_image(path, pixels):
    import av

    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="rgb24")
    with av.open(str(path), "w") as out:
        stream = out.add_stream("png", rate=1)
        stream.width, stream.height, stream.pix_fmt = frame.width, frame.height, "rgb24"
        for packet in [*stream.encode(frame), *stream.encode()]:
            out.mux(packet)


def localise(xml, assets):
    """Point the recording machine's scene paths at the local copies of those files."""
    return re.sub(r'file="[^"]*/chiliocosm/assets/', lambda _: f'file="{assets}/', xml)


class Replayer:
    """One simulator instance that can load any demonstration's exact scene."""

    def __init__(self, bddl, size=None, names=None):
        """Leave size unset for physics only, which skips all rendering."""
        from libero.libero.envs.env_wrapper import ControlEnv

        cameras = {"camera_heights": size, "camera_widths": size} if size else {}
        if names:
            cameras["camera_names"] = names
        self.env = ControlEnv(
            bddl_file_name=str(bddl),
            has_offscreen_renderer=bool(size),
            use_camera_obs=bool(size),
            **cameras,
        )
        self.env.reset()

    def load(self, model_file, state):
        from libero.libero import get_assets_path
        from libero.libero.utils.utils import postprocess_model_xml

        scene = localise(postprocess_model_xml(model_file, {}), get_assets_path())
        self.env.reset_from_xml_string(scene)
        self.env.sim.reset()
        return self.env.regenerate_obs_from_state(state)

    def positions(self, states):
        """Arm and bowl positions straight from saved states, without rendering."""
        sim = self.env.sim
        bowl = sim.model.body_name2id(self.env.env.objects_dict[BOWL].root_body)
        site = self.env.robots[0].eef_site_id
        arm, item = [], []
        for state in states:
            sim.set_state_from_flattened(state)
            sim.forward()
            arm.append(sim.data.site_xpos[site].copy())
            item.append(sim.data.body_xpos[bowl].copy())
        return np.array(arm), np.array(item)


def check_demo(replayer, demo, folder, name):
    states, actions, obs = demo["states"], demo["actions"], demo["obs"]
    first = replayer.load(demo["model_file"], states[0])
    shape = first["agentview_image"].shape
    arm, bowl = replayer.positions(states)
    shift, errors = best_shift(obs["ee_pos"][()], arm)
    moved = np.diff(arm, axis=0)
    fingers = np.abs(obs["gripper_states"][()]).sum(axis=1)
    grip = actions[:, 6]
    change = np.diff(fingers)
    # Compare a stored image with fresh renders in all four flips, at both time offsets.
    middle = len(states) // 2
    stored = obs["agentview_rgb"][middle]
    looks = {}
    for offset in (0, 1):
        fresh = replayer.env.regenerate_obs_from_state(states[middle + offset])
        pixels = fresh["agentview_image"]
        for label, view in {
            "same": pixels,
            "flip_vertical": pixels[::-1],
            "flip_horizontal": pixels[:, ::-1],
            "rotate_180": pixels[::-1, ::-1],
        }.items():
            looks[f"{label}@t+{offset}"] = round(image_error(stored, view), 2)
    save_image(folder / f"{name}.png", np.hstack([stored[::-1], pixels[::-1]]))
    return {
        "steps": len(actions),
        "image_shape": list(stored.shape),
        "render_shape": list(shape),
        "arm_recording_shift": shift,
        "arm_error_mm_by_shift": {
            str(k): round(v * 1000, 3) for k, v in errors.items()
        },
        "action_to_motion_correlation": [
            round(correlation(actions[:-1, i], moved[:, i]), 3) for i in range(3)
        ],
        "action_range": [
            round(float(actions.min()), 3),
            round(float(actions.max()), 3),
        ],
        "gripper_values": sorted({round(float(v), 2) for v in grip}),
        "finger_change_when_positive_mm": round(
            float(change[grip[1:] > 0].sum()) * 1000, 2
        ),
        "finger_change_when_negative_mm": round(
            float(change[grip[1:] < 0].sum()) * 1000, 2
        ),
        "image_error": looks,
        "image_best": min(looks, key=looks.get),
        "bowl_travel_mm": round(float(np.linalg.norm(bowl[-1] - bowl[0])) * 1000, 1),
        "bowl_lift_mm": round(float(bowl[:, 2].max() - bowl[0, 2]) * 1000, 1),
        "moving_windows": {
            str(h): [int(moving_windows(bowl, h).sum()), max(0, len(bowl) - h)]
            for h in HORIZONS
        },
    }


def judge(report):
    """Pass or fail for each rule the world model relies on. Needs no simulator."""
    demos = list(report.get("demos", {}).values())
    controller = report.get("controller", {})
    each = {
        "arm readings are saved one step after their state": lambda d: (
            d["arm_recording_shift"] == 1 and d["arm_error_mm_by_shift"]["1"] < 2
        ),
        "images are saved one step late and only upside down": lambda d: (
            d["image_best"] == "same@t+1"
        ),
        "each position action moves the arm along its own axis": lambda d: (
            min(d["action_to_motion_correlation"]) >= 0.8
        ),
        "actions stay between -1 and 1": lambda d: (
            d["action_range"][0] >= -1 and d["action_range"][1] <= 1
        ),
        "the gripper action is -1 or +1, and +1 closes it": lambda d: (
            set(d["gripper_values"]) <= {-1, 1}
            and d["finger_change_when_positive_mm"] < 0
        ),
        "the bowl is carried": lambda d: d["bowl_travel_mm"] > 50,
    }
    checks = {
        "the control rate is 20 Hz": report.get("control_hz") == 20,
        "actions are relative movements": controller.get("control_delta") is True,
        "at least three training demonstrations were checked": len(demos) >= 3,
    }
    for label, rule in each.items():
        try:
            checks[label] = bool(demos) and all(rule(d) for d in demos)
        except (KeyError, TypeError, ValueError, IndexError):
            checks[label] = False
    return {"passed": all(checks.values()), "checks": checks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("bddl")
    parser.add_argument("output")
    parser.add_argument("--demos", type=int, default=3)
    args = parser.parse_args()
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    demos = Demos(args.file)
    settings = json.loads(demos.data.attrs["env_args"])["env_kwargs"]
    controller = settings.get("controller_configs", {})
    report = {
        "splits": {k: len(v) for k, v in demos.splits.items()},
        "split_digest": split_digest(demos.splits),
        "control_hz": settings.get("control_freq"),
        "controller": {
            k: controller.get(k)
            for k in ("type", "control_delta", "output_max", "input_max")
        },
        "demos": {},
    }
    replayer = Replayer(args.bddl, settings["camera_heights"])
    print("simulator ready", flush=True)
    for name in demos.names("train")[: args.demos]:
        report["demos"][name] = check_demo(replayer, demos.load(name), folder, name)
        print(name, json.dumps(report["demos"][name]), flush=True)
    demos.close()
    report["verdict"] = judge(report)
    (folder / "contract.json").write_text(json.dumps(report, indent=1))
    print("CONTRACT DATA WRITTEN", json.dumps(report["verdict"]), flush=True)
    raise SystemExit(not report["verdict"]["passed"])


if __name__ == "__main__":
    main()
