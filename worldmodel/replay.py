"""Replay recorded actions in the installed simulator. Prints one JSON line per demonstration.

Two questions: does the whole recording still succeed, and how far does a single step
drift when it starts from the true state? Run several parts at once to save time.
"""

import argparse
import json

import numpy as np

from worldmodel.contract import Replayer
from worldmodel.data import Demos


def distance_mm(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1) * 1000


def replay(replayer, demo):
    states, actions = demo["states"], demo["actions"]
    replayer.load(demo["model_file"], states[0])
    arm, bowl = replayer.positions(states)
    replayer.load(demo["model_file"], states[0])
    success = False
    for action in actions:
        success |= bool(replayer.env.step(action)[2])
    # The last saved state precedes the last action, so this gap includes one extra step.
    arm_end, bowl_end = replayer.positions([replayer.env.get_sim_state()])
    # Setting a simulator state does not clear the arm controller, so reload the scene.
    replayer.load(demo["model_file"], states[0])
    gripper = replayer.env.robots[0].gripper
    # The gripper keeps a command that is not in the saved state. It starts open here.
    command = np.array([1.0, -1.0]) * (1 if actions[0, 6] < 0 else -1)
    after = []
    for state, action in zip(states[:-1], actions[:-1], strict=True):
        replayer.env.regenerate_obs_from_state(state)
        gripper.current_action = command.copy()
        replayer.env.step(action)
        command = gripper.current_action.copy()
        after.append(replayer.env.get_sim_state())
    arm_step, bowl_step = replayer.positions(after)
    arm_gap, bowl_gap = distance_mm(arm_step, arm[1:]), distance_mm(bowl_step, bowl[1:])
    return {
        "success": success,
        "end_arm_mm": round(float(distance_mm(arm_end[0], arm[-1])), 2),
        "end_bowl_mm": round(float(distance_mm(bowl_end[0], bowl[-1])), 2),
        "one_step_arm_mm": [
            round(float(arm_gap.mean()), 3),
            round(float(arm_gap.max()), 2),
        ],
        "one_step_bowl_mm": [
            round(float(bowl_gap.mean()), 3),
            round(float(bowl_gap.max()), 2),
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("bddl")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    demos = Demos(args.file)
    names = demos.names("train") + demos.names("validation")
    replayer = Replayer(args.bddl)
    for name in names[args.part :: args.parts]:
        print(
            json.dumps({"demo": name, **replay(replayer, demos.load(name))}), flush=True
        )
    demos.close()


if __name__ == "__main__":
    main()
