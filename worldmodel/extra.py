"""Extra simulator pictures with known positions. Only the position reader learns from them.

The reader is the measuring instrument of every study. From 34 recordings alone it was about
10 mm off on new ones, because it had seen too few scenes. Each picture here starts from a saved
state of a training recording. The arm moves by up to 8 cm, a held bowl moves with it, and the
loose objects are shifted. States where things overlap are thrown away. No world model is
trained on these pictures, and none comes from a validation or test recording.

    python -m worldmodel.extra DEMOS.hdf5 DATA --bddl TASK.bddl --part 0 --parts 2
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from worldmodel.prepare import SIZE, finish

PICTURES = 60  # from each training recording
MOVED = 0.005
NEAR = 0.09  # metres between gripper and bowl centre when the bowl is held
OVERLAP = 0.002


def spin(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def turned(quaternion, angle):
    """The same orientation after turning about the vertical axis."""
    w, x, y, z = quaternion
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    return np.array([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w])


def reach(model, data, site, goal, turn):
    """Move the seven arm joints until the gripper has this pose. False if it cannot."""
    import mujoco

    place, angle = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(40):
        mujoco.mj_forward(model, data)
        gap = goal - data.site_xpos[site]
        r = turn @ data.site_xmat[site].reshape(3, 3).T
        off = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2
        if np.linalg.norm(gap) < 2e-4 and np.linalg.norm(off) < 2e-3:
            low, high = model.jnt_range[:7].T
            return bool(((data.qpos[:7] > low) & (data.qpos[:7] < high)).all())
        mujoco.mj_jacSite(model, data, place, angle, site)
        j = np.vstack([place, angle])[:, :7]
        wanted = np.concatenate([gap, off])
        data.qpos[:7] += j.T @ np.linalg.solve(j @ j.T + 1e-4 * np.eye(6), wanted)
    return False


class Scene:
    """One recording's scene, with the parts that may be moved."""

    def __init__(self, replayer, demo):
        from worldmodel.contract import BOWL

        replayer.load(demo["model_file"], demo["states"][0])
        self.env, self.states = replayer.env, demo["states"]
        self.sim = self.env.sim
        self.model, self.data = self.sim.model._model, self.sim.data._data
        _, self.bowl = replayer.positions(self.states)
        self.site = self.env.robots[0].eef_site_id
        self.body = self.sim.model.body_name2id(
            self.env.env.objects_dict[BOWL].root_body
        )
        m = self.model
        free = {
            m.joint(j).name: int(m.jnt_qposadr[j])
            for j in range(m.njnt)
            if m.jnt_type[j] == 0
        }
        self.mine = free.pop(f"{BOWL}_joint0")
        self.loose = list(free.values())
        parts = [m.body_rootid[m.geom_bodyid[g]] for g in range(m.ngeom)]
        names = [m.body(m.geom_bodyid[g]).name for g in range(m.ngeom)]
        own = m.body_rootid[self.body]
        self.of_bowl = {g for g, root in enumerate(parts) if root == own}
        self.of_robot = {
            g for g, name in enumerate(names) if name.startswith(("robot", "gripper"))
        }

    def overlaps(self, held):
        for c in self.data.contact[: self.data.ncon]:
            pair = {int(c.geom1), int(c.geom2)}
            grip = held and pair & self.of_robot and pair & self.of_bowl
            if c.dist < -OVERLAP and not grip:
                return True
        return False

    def vary(self, step, rng):
        """Change the saved state at this step. False if the result is not plausible."""
        import mujoco

        self.sim.set_state_from_flattened(self.states[step])
        self.sim.forward()
        d, q = self.data, self.data.qpos
        grip = d.site_xpos[self.site].copy()
        pose = d.site_xmat[self.site].reshape(3, 3).copy()
        held = np.linalg.norm(grip - self.bowl[step]) < NEAR
        lifted = np.linalg.norm(self.bowl[step] - self.bowl[0]) > MOVED
        shift = rng.uniform([-0.08, -0.08, -0.04], [0.08, 0.08, 0.08])
        angle = rng.uniform(-0.4, 0.4)
        if held and not lifted:
            shift[2] = 0  # The bowl still stands on the table.
        if not reach(self.model, d, self.site, grip + shift, spin(angle) @ pose):
            return False
        at = self.mine
        if held:
            q[at : at + 3] = grip + shift + spin(angle) @ (q[at : at + 3] - grip)
            q[at + 3 : at + 7] = turned(q[at + 3 : at + 7], angle)
        elif not lifted:
            q[at : at + 2] += rng.uniform(-0.08, 0.08, 2)
        for other in self.loose:
            under = np.linalg.norm(q[other : other + 2] - q[at : at + 2]) < 0.06
            if lifted and not held and under:
                continue  # The bowl was put down on this.
            q[other : other + 2] += rng.uniform(-0.05, 0.05, 2)
            q[other + 3 : other + 7] = turned(
                q[other + 3 : other + 7], rng.uniform(-0.5, 0.5)
            )
        mujoco.mj_forward(self.model, d)
        return not self.overlaps(held)

    def picture(self):
        state = self.sim.get_state().flatten()
        image = self.env.regenerate_obs_from_state(state)["agentview_image"][::-1]
        arm = self.data.site_xpos[self.site].copy()
        return image, arm, self.data.xpos[self.body].copy()


def pictures(scene, rng, count=PICTURES):
    """Two thirds start from a moment after pickup, because that is where errors count."""
    lifted = np.linalg.norm(scene.bowl - scene.bowl[0], axis=1) > MOVED
    before, after = np.flatnonzero(~lifted), np.flatnonzero(lifted)
    made = []
    for _ in range(count * 40):
        if len(made) == count:
            break
        if scene.vary(int(rng.choice(after if len(made) % 3 else before)), rng):
            made.append(scene.picture())
    else:
        raise SystemExit("Too many of the changed scenes were not plausible.")
    frames, arm, bowl = zip(*made)
    return {
        "frames": np.stack(frames),
        "arm": np.array(arm),
        "bowl": np.array(bowl),
    }


def main():
    from worldmodel.contract import Replayer
    from worldmodel.data import Demos

    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("output")
    parser.add_argument("--bddl", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    demos = Demos(args.file)
    folder = Path(args.output) / "extra" / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    replayer = Replayer(args.bddl, SIZE, ["agentview"])
    for name in demos.names("train")[args.part :: args.parts]:
        path = folder / f"{name}.npz"
        if path.exists():
            continue
        began = time.perf_counter()
        scene = Scene(replayer, demos.load(name))
        # One recording always gives the same pictures, whichever part renders it.
        arrays = pictures(scene, np.random.default_rng([2027, int(name[5:])]))

        def write(target, arrays=arrays):
            with open(target, "wb") as out:
                np.savez_compressed(out, **arrays)

        finish(path, write)
        seconds = round(time.perf_counter() - began, 1)
        print(json.dumps({"demo": name, "s": seconds}), flush=True)
    demos.close()


if __name__ == "__main__":
    main()
