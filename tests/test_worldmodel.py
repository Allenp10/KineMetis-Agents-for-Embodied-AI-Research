"""World model data rules. Needs numpy, and torch for the encoder checks."""

import pytest

np = pytest.importorskip("numpy")

from worldmodel import data  # noqa: E402

NAMES = [f"demo_{i}" for i in range(50)]


def test_splits_are_whole_disjoint_and_stable():
    splits = data.split_demos(NAMES)
    assert {k: len(v) for k, v in splits.items()} == {
        "train": 34,
        "validation": 8,
        "test": 8,
    }
    assert sorted(sum(splits.values(), [])) == sorted(NAMES)
    assert data.split_demos(NAMES[::-1]) == splits
    assert data.split_digest(data.split_demos(NAMES, 1)) != data.split_digest(splits)
    with pytest.raises(ValueError):
        data.split_demos(["demo_0", "demo_0", "demo_1"])


def test_test_demonstrations_stay_sealed():
    demos = object.__new__(data.Demos)
    demos.splits = data.split_demos(NAMES)
    with pytest.raises(data.SealedSplit):
        demos.names("test")
    with pytest.raises(data.SealedSplit):
        demos.load(demos.splits["test"][0])
    assert len(demos.names("validation")) == 8


def test_shift_finds_recordings_saved_one_step_late():
    path = np.cumsum(np.random.default_rng(0).normal(size=(40, 3)), axis=0)
    late = np.vstack([path[1:], path[-1:]])
    assert data.best_shift(late, path)[0] == 1
    assert data.best_shift(path, path)[0] == 0


def test_moving_windows_use_distance_travelled():
    still = np.zeros((10, 3))
    assert not data.moving_windows(still, 5).any()
    there_and_back = still.copy()
    there_and_back[4, 0] = 0.01
    assert data.moving_windows(there_and_back, 5).all()
    assert data.moving_windows(there_and_back, 1).tolist() == [
        i in (3, 4) for i in range(9)
    ]
    assert len(data.moving_windows(still, 10)) == 0


def test_encoder_input_and_pooling_keep_the_layout():
    torch = pytest.importorskip("torch")
    from worldmodel import encoders

    frames = torch.zeros(2, 128, 128, 3, dtype=torch.uint8)
    assert encoders.prepare(frames).shape == (2, 3, 256, 256)
    with pytest.raises(ValueError):
        encoders.prepare(frames.float())
    with pytest.raises(ValueError):
        encoders.prepare(frames[:, :100])
    tokens = torch.zeros(1, 256, 4)
    tokens[0, 17] = 4  # row 1, column 1 belongs to the top-left pooled cell
    pooled = encoders.pool(tokens, 8)
    assert pooled.shape == (1, 64, 4)
    assert pooled[0, 0, 0] == 1 and pooled[0, 1:].abs().sum() == 0
    with pytest.raises(ValueError):
        encoders.pool(tokens, 5)


def test_recorded_scene_paths_point_to_local_files():
    pytest.importorskip("av")
    from worldmodel.contract import localise

    xml = '<a file="/Users/x/libero-dev/chiliocosm/assets/b/c.msh"/><d file="/local/e.stl"/>'
    assert localise(xml, "/s") == '<a file="/s/b/c.msh"/><d file="/local/e.stl"/>'


def test_image_gap_is_lower_at_the_true_offset(tmp_path):
    from worldmodel import prepare

    rendered = np.random.default_rng(0).integers(0, 256, (6, 8, 8, 3), dtype=np.uint8)
    small = prepare.halve(rendered)
    stored = np.concatenate([small[1:], small[-1:]])
    same, late = prepare.image_gap(stored, rendered)
    assert late == 0 and same > 1


def test_stopped_write_leaves_no_finished_file(tmp_path):
    from worldmodel import prepare

    def stop(path):
        path.write_text("half")
        raise RuntimeError

    with pytest.raises(RuntimeError):
        prepare.finish(tmp_path / "a.npy", stop)
    assert not (tmp_path / "a.npy").exists()


def test_hot_gpu_pauses_until_cool():
    from worldmodel import prepare

    def reader(*values):
        return iter(values).__next__

    def skip(_):
        return None

    assert prepare.cool(reader(80), skip) == (80, 0)
    assert prepare.cool(reader(90, 82, 76, 75), skip) == (90, 15)
    with pytest.raises(RuntimeError):
        prepare.cool(lambda: 95, skip, limit=10)


def test_kernel_ridge_matches_ordinary_ridge():
    torch = pytest.importorskip("torch")
    from worldmodel import readout

    draw = torch.Generator().manual_seed(0)
    x = torch.randn(30, 4, 2, generator=draw)
    y = x.flatten(1).double()[:, :3] + 5
    fit, ask = torch.arange(20), torch.arange(20, 30)
    guess = readout.ridge(readout.gram(x), y, fit, ask, 0.1)
    a = x.flatten(1).double() / 8**0.5
    middle, level = a[fit].mean(0), y[fit].mean(0)
    c = a[fit] - middle
    penalty = 0.1 * (c**2).sum(1).mean() * torch.eye(8, dtype=torch.float64)
    weights = torch.linalg.solve(c.T @ c + penalty, c.T @ (y[fit] - level))
    assert torch.allclose(guess, (a[ask] - middle) @ weights + level, atol=1e-5)


def test_reader_size_is_the_same_for_both_grids_and_error_is_in_mm():
    torch = pytest.importorskip("torch")
    from worldmodel import readout

    model = readout.Reader(width=8)
    assert (
        model(torch.zeros(2, 64, 8)).shape
        == model(torch.zeros(2, 256, 8)).shape
        == (2, 6)
    )
    squared = np.array([3e-6, 3e-6, 1.0])
    assert readout.rmse_mm(squared, np.array([0, 1])) == pytest.approx(1)
    demos = np.array([0, 1, 1])
    assert readout.interval(squared * 4, squared, demos, np.array([0, 1])) == [1, 1]


def test_verifier_agrees_with_the_training_code_on_windows_and_units():
    from worldmodel import verify

    path = np.cumsum(np.random.default_rng(1).normal(scale=0.002, size=(40, 3)), axis=0)
    for horizon in (1, 5, 10):
        expected = np.flatnonzero(data.moving_windows(path, horizon)).tolist()
        assert verify.moving(path, horizon) == expected
    assert verify.error_mm(np.full((4, 3), 0.001), np.zeros((4, 3))) == pytest.approx(1)


def test_windows_never_cross_recordings():
    pytest.importorskip("torch")
    from worldmodel import dynamics

    rows = dynamics.starts([6, 5], 2).tolist()
    assert rows == [2, 3, 8]
    owner = [0] * 6 + [1] * 5
    assert all(owner[r - 2] == owner[r + 2] for r in rows)


def test_forecast_cannot_see_the_future_and_reacts_to_actions():
    torch = pytest.importorskip("torch")
    from worldmodel import dynamics

    torch.manual_seed(0)
    model = dynamics.Dynamics(width=8, size=16, layers=1, heads=2, cells=4).eval()
    seen, actions = torch.randn(1, 3, 4, 8), torch.randn(1, 6, 7)
    start = list(dynamics.rollout(model, seen, actions, 4))
    assert torch.equal(start[3], seen[:, -1])  # An untrained model predicts no change.
    torch.nn.init.normal_(model.outputs.weight)
    before = list(dynamics.rollout(model, seen, actions, 4))
    later = actions.clone()
    later[:, 4] += 1  # Used from the third predicted step onwards.
    after = list(dynamics.rollout(model, seen, later, 4))
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    assert not torch.allclose(before[2], after[2])


def test_both_arms_draw_the_same_windows():
    torch = pytest.importorskip("torch")
    from worldmodel import dynamics

    rows = torch.arange(100, 200)
    first, second = dynamics.batch_rows(rows, 0, 5), dynamics.batch_rows(rows, 0, 5)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert not torch.equal(first[0], first[1])
    assert not torch.equal(first[0], dynamics.batch_rows(rows, 0, 6)[0])


def test_three_seed_rule_needs_every_seed_and_a_clear_interval():
    from worldmodel import seeds

    rng = np.random.default_rng(0)
    demos = np.repeat(np.arange(8), 40)
    base = rng.uniform(0.9, 1.1, (3, len(demos))) * 3e-4
    better = seeds.combine(base * 0.5, base, demos)
    assert seeds.holds(better)
    assert np.allclose(
        better["real_mm"], np.array(better["shuffled_mm"]) * 0.5**0.5, 0.01
    )
    assert not seeds.holds(seeds.combine(base, base * 0.5, demos))
    # A large average lead does not hide one seed that lost.
    mixed = base * np.array([0.2, 0.2, 1.1])[:, None]
    result = seeds.combine(mixed, base, demos)
    assert result["mean_difference_mm"] < 0 and not seeds.holds(result)
    # A lead that comes from one demonstration is not a clear interval.
    lucky = base * np.where(demos == 0, 0.2, 1.01)
    assert not seeds.holds(seeds.combine(lucky, base, demos))


def test_scored_windows_stay_inside_one_recording():
    from worldmodel import seeds

    owner = np.repeat([0, 1], 20)
    positions = np.zeros((40, 6))
    positions[10:20, 3] = np.arange(10) * 0.01
    inside, moves, target = seeds.chosen_windows(owner, positions, np.arange(2, 40), 5)
    rows = np.arange(2, 40)
    assert (owner[target[inside]] == owner[rows[inside]]).all()
    assert inside.sum() == 13 + 15
    assert moves[inside & (owner[rows] == 1)].sum() == 0
    assert moves[rows == 12][0] and not moves[rows == 2][0]


def test_edited_actions_change_only_what_they_claim():
    torch = pytest.importorskip("torch")
    from worldmodel import export

    future = torch.rand(4, 25, 7) * 2 - 1
    future[..., 6] = 1.0
    before = torch.zeros(4, 7)
    before[:, 6] = -1.0
    kept = future.clone()
    made = {k: export.change(k, future, before) for k in export.ACTIONS if k != "other"}
    assert torch.equal(future, kept)
    assert torch.equal(made["recorded"], future)
    assert (made["hold"][..., :6] == 0).all() and (made["hold"][..., 6] == -1).all()
    assert torch.equal(made["half"][..., :6], future[..., :6] * 0.5)
    assert torch.equal(made["reverse"][..., :6], -future[..., :6])
    assert torch.equal(made["open"][..., :6], future[..., :6])
    assert (made["open"][..., 6] == -1).all()
    with pytest.raises(ValueError):
        export.change("other", future, before)


def test_exported_positions_and_camera_projection():
    from worldmodel import export

    packed = export.pack([[0.12345, np.nan], [-1.0, 0.0]])
    assert packed.tolist() == [[1234, export.EMPTY], [-10000, 0]]
    with pytest.raises(ValueError):
        export.pack([5.0])
    # Camera one metre above the origin, looking straight down, x right and y up.
    camera = {
        "position": [0, 0, 1],
        "rotation": np.eye(3).tolist(),
        "fovy": 90,
        "size": 200,
    }
    spots = export.project([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0]], camera)
    assert np.allclose(spots, [[100, 100], [150, 100], [100, 50]])


@pytest.fixture(scope="module")
def practice(tmp_path_factory):
    """The made-up dataset, and a network small enough to train in seconds."""
    torch = pytest.importorskip("torch")
    from worldmodel import datasets, dynamics, synthetic

    torch.set_num_threads(2)
    root = tmp_path_factory.mktemp("practice")
    synthetic.write(root, "practice")
    scale = datasets.Scale(
        size=16, layers=1, heads=2, dropout=0.1, batch=4, reader_updates=20
    )
    return root, dynamics.Data(root, "cpu"), scale


def fit(practice, folder, resume=None, identity="same settings", stop=None, arm="real"):
    """Train for 16 updates. `stop` breaks the run after that checkpoint, like a crash."""
    from worldmodel import dynamics

    _, data, scale = practice
    said = []

    def tell(kind, **values):
        said.append((kind, values))
        if kind == "checkpoint" and values["step"] == stop:
            raise KeyboardInterrupt

    try:
        dynamics.train(data, folder, arm, 0, 16, scale, identity, resume, tell)
    except KeyboardInterrupt:
        pass
    return [values for kind, values in said if kind == "checkpoint"]


def weights(path):
    import torch

    return torch.load(path, weights_only=True)["model"]


def test_resumed_training_gives_the_same_weights(practice, tmp_path):
    import torch

    whole, broken = tmp_path / "whole", tmp_path / "broken"
    fit(practice, whole)
    saved = fit(practice, broken, stop=8)
    assert not (broken / "real-0.pt").exists()
    after = fit(practice, broken, resume=saved[-1])
    assert saved[-1]["step"] == 8 and after[0]["step"] == 10
    first, second = weights(whole / "real-0.pt"), weights(broken / "real-0.pt")
    assert first.keys() == second.keys()
    assert all(torch.equal(first[k], second[k]) for k in first)
    # Only the newest two checkpoints are kept.
    assert len(list((broken / "real-0").glob("*.pt"))) == 2


def test_a_checkpoint_is_used_only_if_hash_and_settings_match(practice, tmp_path):
    from worldmodel.prepare import Changed, sha256

    saved = fit(practice, tmp_path, stop=4)[-1]
    with pytest.raises(Changed):
        fit(practice, tmp_path, resume=saved, identity="other settings")
    with pytest.raises(Changed):
        fit(practice, tmp_path, resume=saved | {"sha256": "0" * 64})
    file = tmp_path / "real-0" / "4.pt"
    with pytest.raises(Changed):
        fit(practice, tmp_path, resume={"step": 2, "sha256": sha256(file)})
    file.write_bytes(file.read_bytes() + b"x")
    with pytest.raises(Changed):
        fit(practice, tmp_path, resume=saved)
    assert not (tmp_path / "real-0.pt").exists()


def test_both_arms_start_from_the_same_weights(practice):
    import torch

    from worldmodel import dynamics

    _, data, scale = practice
    one, two, other = (dynamics.build(data, s, 16, scale)[0] for s in (3, 3, 4))
    pairs = list(zip(one.parameters(), two.parameters(), strict=True))
    assert all(torch.equal(a, b) for a, b in pairs)
    assert not torch.equal(one.place, other.place)


def test_invalid_numbers_stop_training(practice, tmp_path, monkeypatch):
    from worldmodel import dynamics
    from worldmodel.prepare import Diverged

    monkeypatch.setattr(dynamics, "feature_error", lambda *_: float("nan"))
    with pytest.raises(Diverged):
        fit(practice, tmp_path)
    assert not (tmp_path / "real-0.pt").exists()


def test_changed_recordings_are_refused(tmp_path):
    pytest.importorskip("torch")
    from worldmodel import dynamics, synthetic
    from worldmodel.prepare import Changed

    synthetic.write(tmp_path, "practice_random")
    file = sorted((tmp_path / "features").iterdir())[0]
    raw = bytearray(file.read_bytes())
    raw[-1] ^= 1
    file.write_bytes(raw)
    with pytest.raises(Changed):
        dynamics.Data(tmp_path, "cpu")


def test_practice_data_is_repeatable_and_never_writes_the_test_split(
    practice, tmp_path
):
    import json

    from worldmodel import synthetic

    root, data_, _ = practice
    synthetic.write(tmp_path, "practice")
    first, second = (
        json.loads((p / "manifest.json").read_text()) for p in (root, tmp_path)
    )
    assert first == second
    sealed = data.split_demos([f"demo_{i}" for i in range(34)])["test"]
    assert not set(sealed) & set(first["demos"])
    written = {p.stem for p in (root / "features").iterdir()}
    assert written == set(first["demos"]) and len(data_.lengths["validation"]) == 5
    # Every step of a moving bowl is clearly above the 5 mm that counts as moving.
    for name in first["demos"]:
        with np.load(root / "frames" / f"{name}.npz") as saved:
            steps = np.linalg.norm(np.diff(saved["bowl"], axis=0), axis=1)
        assert ((steps < 1e-12) | (steps > 0.008)).all() and (steps > 0).any()


def test_practice_actions_explain_the_motion_only_when_they_should(practice, tmp_path):
    from worldmodel import synthetic

    synthetic.write(tmp_path, "practice_random")
    fits = []
    for root in (practice[0], tmp_path):
        made, told = [], []
        for file in sorted((root / "frames").iterdir()):
            with np.load(file) as saved:
                made.append(np.diff(saved["arm"], axis=0))
                told.append(saved["actions"][:-1, :3])
        made, told = np.concatenate(made), np.concatenate(told)
        fits.append(abs(np.corrcoef(made.ravel(), told.ravel())[0, 1]))
    assert fits[0] > 0.99 and fits[1] < 0.05


@pytest.fixture(scope="module")
def result(practice, tmp_path_factory):
    """One finished three-seed result on practice data. It is checked, not judged."""
    from worldmodel import dynamics, seeds

    _, data, scale = practice
    folder = tmp_path_factory.mktemp("result")

    def quiet(*_, **__):
        pass

    for seed in range(3):
        for arm in dynamics.ARMS:
            dynamics.train(data, folder, arm, seed, 8, scale, "x", None, quiet)
        dynamics.forecast(data, folder, seed, scale, quiet)
    seeds.combine_runs(folder, [0, 1, 2])
    return folder


def test_separate_code_confirms_an_untouched_result(practice, result):
    from worldmodel import verify

    assert verify.check_result(practice[0], result, [0, 1, 2], 2) == []
    assert (result / "seeds-checked.json").exists()


@pytest.mark.parametrize("part", ["bowl_moving", "bowl_still", "arm"])
@pytest.mark.parametrize(
    "key", ["real_mm", "stays_still_mm", "mean_difference_mm", "windows"]
)
def test_separate_code_finds_one_wrong_number(practice, result, tmp_path, part, key):
    import json
    import shutil

    from worldmodel import verify

    folder = tmp_path / "copy"
    shutil.copytree(result, folder)
    report = json.loads((folder / "seeds.json").read_text())
    block = report["horizons"]["25"][part]
    if isinstance(block[key], list):
        block[key][2] += 0.02
    else:
        block[key] += 0.02 if key != "windows" else 1
    (folder / "seeds.json").write_text(json.dumps(report))
    wrong = verify.check_seeds(practice[0], folder)
    assert len(wrong) == 1 and wrong[0][:3] == [25, part, key]


def test_separate_code_notices_other_weights(practice, result, tmp_path):
    """Forecasts must come from the saved models, not only add up."""
    import shutil

    from worldmodel import verify

    folder = tmp_path / "copy"
    shutil.copytree(result, folder)
    shutil.copy(folder / "real-1.pt", folder / "real-0.pt")
    wrong, _ = verify.check_features(practice[0], folder, [0, 1, 2], 2)
    assert wrong and {w[0] for w in wrong} == {0}
    assert "shuffled" not in {w[1] for w in wrong}


def test_wrong_decision_or_interval_is_found(practice, result, tmp_path):
    import json
    import shutil

    from worldmodel import verify

    folder = tmp_path / "copy"
    shutil.copytree(result, folder)
    original = json.loads((folder / "seeds.json").read_text())

    def check(change):
        report = json.loads(json.dumps(original))
        change(report)
        (folder / "seeds.json").write_text(json.dumps(report))
        return verify.check_seeds(practice[0], folder)

    def flip(report):
        report["uses_actions_across_seeds"] = not report["uses_actions_across_seeds"]

    def narrow(report):
        block = report["horizons"]["5"]["arm"]
        block["interval_over_demonstrations"] = [block["mean_difference_mm"]] * 2

    assert [w[0] for w in check(flip)] == ["decision"]
    assert [w[:3] for w in check(narrow)] == [[5, "arm", "interval"]]


def test_intervals_are_compared_by_how_often_they_are_passed():
    from worldmodel import verify

    drawn = [v / 100 for v in range(1000)]
    assert verify.plausible(drawn, 0.25, 0.025) and verify.plausible(drawn, 9.75, 0.975)
    assert not verify.plausible(drawn, 0.6, 0.025)
    assert not verify.plausible(drawn, 9.4, 0.975)
    # Few recordings give few distinct values. Every value between two of them is as good.
    lumpy = [0.0] * 25 + [5.0] * 975
    assert verify.plausible(lumpy, 2.0, 0.025) and verify.plausible(lumpy, 0.0, 0.025)


def good_contract():
    demo = {
        "arm_recording_shift": 1,
        "arm_error_mm_by_shift": {"0": 7.4, "1": 0.3},
        "action_range": [-1.0, 1.0],
        "image_best": "same@t+1",
        "action_to_motion_correlation": [0.9, 0.95, 0.96],
        "gripper_values": [-1.0, 1.0],
        "finger_change_when_positive_mm": -60,
        "finger_change_when_negative_mm": 15,
        "bowl_lift_mm": 90,
        "moving_windows": {"10": [60, 100]},
    }
    return {
        "controller": {"type": "OSC_POSE", "control_delta": True},
        "control_hz": 20,
        "demos": {"demo_0": demo},
    }


@pytest.mark.parametrize(
    "where,value,text",
    [
        ("arm_recording_shift", 0, "one step after"),
        ("image_best", "flip_vertical@t+1", "flipped"),
        ("action_to_motion_correlation", [0.9, -0.9, 0.9], "follow its actions"),
        ("action_range", [-3.0, 1.0], "scaled"),
        ("finger_change_when_positive_mm", 60, "close the fingers"),
        ("bowl_lift_mm", 2, "lifted"),
        ("moving_windows", {"10": [3, 100]}, "hardly moves"),
    ],
)
def test_robot_data_checks_pass_or_fail(where, value, text):
    pytest.importorskip("av")
    from worldmodel import contract

    good = good_contract()
    assert contract.judge(good) == []
    good["demos"]["demo_0"][where] = value
    wrong = contract.judge(good)
    assert len(wrong) == 1 and text in wrong[0]
    assert contract.judge(good_contract() | {"demos": {}})
    assert contract.judge(good_contract() | {"control_hz": 10})
