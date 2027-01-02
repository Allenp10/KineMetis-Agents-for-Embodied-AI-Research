"""Robot data contract. Checks what the recorded numbers mean before any training.

    check   read recordings through the simulator, write contract.json and comparison images
    judge   apply the limits below to a saved contract.json again, without the simulator

Both exit with an error if a limit is broken. A study on real recordings will not start
without a contract that passed for the same recordings.
"""

import argparse
import json
import re
from pathlib import Path

import av
import numpy as np

from worldmodel.data import Demos, best_shift, moving_windows, split_digest
from worldmodel.prepare import sha256

BOWL = "akita_black_bowl_1"
HORIZONS = (1, 5, 10, 25)


def correlation(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def image_error(a, b):
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def save_image(path, pixels):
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
    """Everything that would make the training code misread these recordings."""
    wrong = []
    controller = report["controller"]
    if report["control_hz"] != 20:
        wrong.append("The robot was not controlled 20 times per second.")
    if controller["type"] != "OSC_POSE" or controller["control_delta"] is not True:
        wrong.append("Actions are not relative hand movements.")
    if not report["demos"]:
        wrong.append("No recording was checked.")
    for name, demo in report["demos"].items():
        errors = demo["arm_error_mm_by_shift"]
        low, high = demo["action_range"]
        for ok, text in (
            (
                demo["arm_recording_shift"] == 1 and errors["1"] < 1,
                "arm readings are not one step after the saved states",
            ),
            (
                demo["image_best"] == "same@t+1",
                "images are not one step after the saved states, or are flipped",
            ),
            (
                min(demo["action_to_motion_correlation"]) >= 0.8,
                "the arm does not follow its actions on every axis",
            ),
            (-1 <= low and high <= 1, "actions are not scaled to -1 to 1"),
            (
                demo["gripper_values"] == [-1.0, 1.0],
                "the gripper command is not open or close",
            ),
            (
                demo["finger_change_when_positive_mm"] < 0
                and demo["finger_change_when_negative_mm"] > 0,
                "a positive gripper command does not close the fingers",
            ),
            (demo["bowl_lift_mm"] >= 50, "the bowl is not lifted"),
            (
                demo["moving_windows"]["10"][0] >= 20,
                "the bowl hardly moves at the main horizon",
            ),
        ):
            if not ok:
                wrong.append(f"{name}: {text}.")
    return wrong


def settle(report, path):
    report["failures"] = judge(report)
    report["passed"] = not report["failures"]
    path.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("passed", "failures")}), flush=True)
    raise SystemExit(not report["passed"])


def main():
    parser = argparse.ArgumentParser()
    stages = parser.add_subparsers(dest="stage", required=True)
    one = stages.add_parser("check")
    one.add_argument("file")
    one.add_argument("bddl")
    one.add_argument("output")
    one.add_argument("--demos", type=int, default=3)
    two = stages.add_parser("judge")
    two.add_argument("contract")
    args = parser.parse_args()
    if args.stage == "judge":
        path = Path(args.contract)
        settle(json.loads(path.read_text()), path)
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    demos = Demos(args.file)
    settings = json.loads(demos.data.attrs["env_args"])["env_kwargs"]
    controller = settings.get("controller_configs", {})
    report = {
        "splits": {k: len(v) for k, v in demos.splits.items()},
        "split_digest": split_digest(demos.splits),
        "demonstrations_sha256": sha256(args.file),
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
    settle(report, folder / "contract.json")


if __name__ == "__main__":
    main()
