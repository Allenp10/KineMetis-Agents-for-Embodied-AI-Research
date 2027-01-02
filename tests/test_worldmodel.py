"""World model data rules. Needs numpy, and torch for the encoder checks."""

import os

import pytest

np = pytest.importorskip("numpy")
# PyTorch opens a GPU in every training step, even for a model on the processor.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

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


def test_dinov2_gives_one_feature_per_cell_of_the_same_grid(tmp_path):
    """A tiny random model stands in for the download, which only changes the numbers."""
    torch = pytest.importorskip("torch")
    from transformers import Dinov2Config, Dinov2Model

    from worldmodel import encoders

    torch.manual_seed(0)
    tiny = Dinov2Config(
        hidden_size=12,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=518,
        patch_size=14,
    )
    Dinov2Model(tiny).save_pretrained(tmp_path)
    encoder = encoders.MODELS["dinov2"](tmp_path, "cpu")
    frames = torch.zeros(2, 256, 256, 3, dtype=torch.uint8)
    frames[1, :32, 224:] = 255  # Only the top right corner differs.
    made = encoder.encode(frames)
    assert made.shape == (2, 256, 12)
    embedded = encoder.model.embeddings(
        encoders.prepare(frames, encoder.size).to(torch.float32)
    )[:, 1:]
    changed = (embedded[0] - embedded[1]).abs().amax(-1).reshape(16, 16) > 1e-4
    assert changed[0, 15] and changed[:3, 13:].sum() == changed.sum()
    alone = encoder.encode(frames[:1])
    assert torch.allclose(alone[0], made[0], atol=1e-5)


def test_processor_features_are_rounded_like_gpu_features():
    torch = pytest.importorskip("torch")
    from worldmodel import encoders

    kept = torch.tensor([0.0, 1.0, -3.0, 1 + 2**-10, 1e-20])
    assert torch.equal(encoders.rounded(kept)[:4], kept[:4])
    assert encoders.rounded(torch.tensor([1 + 2**-12]))[0] == 1
    layer = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1, bias=False))
    layer[0].weight.data[:] = 1 + 2**-12
    encoders.like_a_gpu(layer)
    assert layer(torch.full((1, 1, 1, 1), 3 + 2**-12)).item() == 3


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


def test_a_record_of_files_is_never_replaced_by_a_different_one(tmp_path):
    import json

    from worldmodel import prepare

    path = tmp_path / "manifest.json"
    old = {"demos": {"demo_1": {"steps": 5, "frames_sha256": "a", "other": "b"}}}
    path.write_text(json.dumps(old))
    same = {"demos": {"demo_1": {"steps": 5, "frames_sha256": "a"}}}
    prepare.note(path, same)
    assert json.loads(path.read_text()) == old
    for wrong in (
        {"demo_1": {"steps": 5, "frames_sha256": "c"}},
        {"demo_2": {"steps": 5, "frames_sha256": "a"}},
        {},
    ):
        with pytest.raises((SystemExit, AttributeError)):
            prepare.note(path, {"demos": wrong})
    assert json.loads(path.read_text()) == old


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
    # A version that sees more frames starts later, and so does the one it is compared with.
    assert dynamics.starts([8, 7], 2, first=4).tolist() == [4, 5, 12]


@pytest.mark.parametrize("history", [1, 2, 3, 5])
def test_forecast_cannot_see_the_future_and_reacts_to_actions(history):
    torch = pytest.importorskip("torch")
    from worldmodel import dynamics

    torch.manual_seed(0)
    model = dynamics.Dynamics(
        width=8, size=16, layers=1, heads=2, cells=4, history=history
    ).eval()
    seen = torch.randn(1, history, 4, 8)
    actions = torch.randn(1, history - 1 + 4, 7)
    start = list(dynamics.rollout(model, seen, actions, 4))
    assert torch.equal(start[3], seen[:, -1])  # An untrained model predicts no change.
    torch.nn.init.normal_(model.outputs.weight)
    before = list(dynamics.rollout(model, seen, actions, 4))
    later = actions.clone()
    later[:, history + 1] += 1  # Used from the third predicted step onwards.
    after = list(dynamics.rollout(model, seen, later, 4))
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])
    assert not torch.allclose(before[2], after[2])


def test_history_changes_no_other_starting_weight():
    torch = pytest.importorskip("torch")
    from worldmodel import dynamics

    def start(history):
        torch.manual_seed(5)
        return dynamics.Dynamics(
            width=8, size=16, layers=1, heads=2, history=history
        ).state_dict()

    usual = start(3)
    for history in (1, 2, 5):
        other = start(history)
        assert len(other["when"]) == history
        kept = min(history, 3)
        assert torch.equal(other["when"][-kept:], usual["when"][-kept:])
        assert all(torch.equal(other[k], usual[k]) for k in usual if k != "when")


def test_smaller_sets_of_recordings_are_nested_and_differ_between_seeds():
    pytest.importorskip("torch")
    from worldmodel import dynamics
    from worldmodel.prepare import Changed

    names = [f"demo_{i}" for i in range(12)]
    listing = {"demos": {n: {"split": "train"} for n in names}}
    listing["demos"]["demo_99"] = {"split": "validation"}
    few, more = (dynamics.chosen(listing, n, 0) for n in (4, 8))
    assert (
        len(few) == 4 and set(few) < set(more) and more == sorted(more, key=names.index)
    )
    assert dynamics.chosen(listing, 12, 0) == names
    assert dynamics.chosen(listing, 4, 1) != few
    with pytest.raises(Changed):
        dynamics.chosen(listing, 13, 0)


def test_both_versions_draw_the_same_windows():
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
    good = seeds.combine(base * 0.5, base, demos)
    assert seeds.better(good) == "candidate" and good["mean_lead_mm"] > 0
    assert np.allclose(
        good["candidate_mm"], np.array(good["baseline_mm"]) * 0.5**0.5, 0.01
    )
    # The same rule holds in the other direction.
    swapped = seeds.combine(base, base * 0.5, demos)
    assert seeds.better(swapped) == "baseline"
    assert swapped["lead_mm"] == [-v for v in good["lead_mm"]]
    assert seeds.better(seeds.combine(base, base, demos)) is None
    # A large average lead does not hide one seed that lost.
    mixed = base * np.array([0.2, 0.2, 1.1])[:, None]
    result = seeds.combine(mixed, base, demos)
    assert result["mean_lead_mm"] > 0 and seeds.better(result) is None
    # A lead that comes from one demonstration is not a clear interval.
    lucky = base * np.where(demos == 0, 0.2, 1.01)
    assert seeds.better(seeds.combine(lucky, base, demos)) is None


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
    from worldmodel import datasets, synthetic

    torch.set_num_threads(2)
    root = tmp_path_factory.mktemp("practice")
    synthetic.write(root, "practice")
    scale = datasets.Scale(size=16, layers=1, heads=2, dropout=0.1, batch=4)
    return root, data.listing(root, ["sharp", "blurred"]), scale


def version(**changes):
    usual = {"actions": "real", "encoder": "sharp", "history": 3}
    return usual | {"updates": 16, "recordings": 24} | changes


@pytest.fixture(scope="module")
def lessons(practice):
    from worldmodel import dynamics

    root, listing, _ = practice
    return dynamics.Lessons(root, listing, version(), 0, "cpu")


def fit(practice, lessons, folder, resume=None, identity="same settings", stop=None):
    """Train for 16 updates. `stop` breaks the run after that checkpoint, like a crash."""
    from worldmodel import dynamics

    said = []

    def tell(kind, **values):
        said.append((kind, values))
        if kind == "checkpoint" and values["step"] == stop:
            raise KeyboardInterrupt

    given = (version(), 2, practice[2], identity, resume, tell)
    try:
        dynamics.train(lessons, folder, "candidate", 0, *given)
    except KeyboardInterrupt:
        pass
    return [values for kind, values in said if kind == "checkpoint"]


def weights(path):
    import torch

    return torch.load(path, weights_only=True)["model"]


def test_resumed_training_gives_the_same_weights(practice, lessons, tmp_path):
    import torch

    whole, broken = tmp_path / "whole", tmp_path / "broken"
    fit(practice, lessons, whole)
    saved = fit(practice, lessons, broken, stop=8)
    assert not (broken / "candidate-0.pt").exists()
    after = fit(practice, lessons, broken, resume=saved[-1])
    assert saved[-1]["step"] == 8 and after[0]["step"] == 10
    first, second = (weights(f / "candidate-0.pt") for f in (whole, broken))
    assert first.keys() == second.keys()
    assert all(torch.equal(first[k], second[k]) for k in first)
    # Only the newest two checkpoints are kept.
    assert len(list((broken / "candidate-0").glob("*.pt"))) == 2


def test_a_checkpoint_is_used_only_if_hash_and_settings_match(
    practice, lessons, tmp_path
):
    from worldmodel.prepare import Changed, sha256

    saved = fit(practice, lessons, tmp_path, stop=4)[-1]
    with pytest.raises(Changed):
        fit(practice, lessons, tmp_path, resume=saved, identity="other settings")
    with pytest.raises(Changed):
        fit(practice, lessons, tmp_path, resume=saved | {"sha256": "0" * 64})
    file = tmp_path / "candidate-0" / "4.pt"
    with pytest.raises(Changed):
        fit(practice, lessons, tmp_path, resume={"step": 2, "sha256": sha256(file)})
    file.write_bytes(file.read_bytes() + b"x")
    with pytest.raises(Changed):
        fit(practice, lessons, tmp_path, resume=saved)
    assert not (tmp_path / "candidate-0.pt").exists()


def test_both_versions_start_from_the_same_weights(practice, lessons):
    import torch

    from worldmodel import dynamics

    scale = practice[2]
    one, two, other = (
        dynamics.build(lessons, s, version(), scale)[0] for s in (3, 3, 4)
    )
    pairs = list(zip(one.parameters(), two.parameters(), strict=True))
    assert all(torch.equal(a, b) for a, b in pairs)
    assert not torch.equal(one.place, other.place)


def test_invalid_numbers_stop_training(practice, lessons, tmp_path, monkeypatch):
    from worldmodel import dynamics
    from worldmodel.prepare import Diverged

    monkeypatch.setattr(dynamics, "feature_error", lambda *_: float("nan"))
    with pytest.raises(Diverged):
        fit(practice, lessons, tmp_path)
    assert not (tmp_path / "candidate-0.pt").exists()


def test_changed_recordings_are_refused(tmp_path):
    pytest.importorskip("torch")
    from worldmodel import dynamics, reader, synthetic
    from worldmodel.prepare import Changed

    synthetic.write(tmp_path, "practice_random")
    listing = data.listing(tmp_path, ["sharp"])
    for folder in ("features", "extra/features"):
        file = tmp_path / folder / f"{next(iter(listing['extra']))}.npy"
        raw = bytearray(file.read_bytes())
        raw[-1] ^= 1
        file.write_bytes(raw)
    with pytest.raises(Changed):
        dynamics.Lessons(tmp_path, listing, version(), 0, "cpu")
    with pytest.raises(Changed):
        reader.extras(tmp_path, listing, "sharp", list(listing["extra"]))


def test_an_encoder_must_cover_exactly_these_recordings(practice, tmp_path):
    import json
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(practice[0], root)
    path = root / "features-blurred.json"
    good = json.loads(path.read_text())
    for part in ("demos", "extra"):
        less = dict(list(good[part].items())[1:])
        path.write_text(json.dumps(good | {part: less}))
        with pytest.raises(data.Unprepared):
            data.listing(root, ["blurred"])
    path.write_text(json.dumps(good | {"manifest_sha256": "0" * 64}))
    with pytest.raises(data.Unprepared):
        data.listing(root, ["blurred"])
    path.unlink()
    with pytest.raises(data.Unprepared):
        data.listing(root, ["blurred"])
    assert data.listing(root, ["sharp"])["encoders"] == {"sharp": "0" * 64}


def test_scaling_never_uses_recordings_outside_the_training_set(practice):
    import torch

    from worldmodel import dynamics

    root, listing, _ = practice
    few = dynamics.Lessons(root, listing, version(recordings=4), 1, "cpu")
    assert few.names[:4] == dynamics.chosen(listing, 4, 1)
    assert few.names[4:] == data.scored(listing)
    own = few.tokens[: sum(few.lengths[:4])].float()
    assert own.mean((0, 1)).abs().max() < 0.01
    assert torch.allclose(own.std((0, 1)), torch.ones(own.shape[-1]), atol=0.01)
    rows, others = few.windows(2)
    assert rows.max() < sum(few.lengths[:4]) <= others.min()


def test_positions_do_not_depend_on_how_a_model_scaled_its_features(
    practice, lessons, tmp_path
):
    """The same reader measures every model, also one that learned from fewer recordings."""
    import torch

    from worldmodel import dynamics, reader

    root, listing, _ = practice
    file = reader.make(lessons, root, listing, "sharp", tmp_path / "r.pt", 64, 60)
    state = reader.load(file)
    usual = reader.Positions(state, lessons.scaling, "cpu")
    assert usual.same
    few = dynamics.Lessons(root, listing, version(recordings=4), 0, "cpu")
    other = reader.Positions(state, few.scaling, "cpu")
    assert not other.same
    row, mine = (sum(d.lengths[:-1]) for d in (few, lessons))
    first = usual(lessons.tokens[mine : mine + 20])
    assert np.array_equal(first, state["seen"][-lessons.lengths[-1] :][:20])
    second = other(few.tokens[row : row + 20])
    assert np.abs(first - second).max() < 0.002
    assert first.shape == (20, 6) and first.dtype == np.float64
    truth = lessons.positions[mine : mine + 20]
    assert np.sqrt(((first - truth) ** 2).mean()) < 0.03
    assert torch.equal(usual.convert(lessons.tokens[:2]), lessons.tokens[:2].float())


def test_practice_data_is_repeatable_and_never_writes_the_test_split(
    practice, tmp_path
):
    import json

    from worldmodel import synthetic

    root, listing, _ = practice
    synthetic.write(tmp_path, "practice")
    first, second = (
        json.loads((p / "manifest.json").read_text()) for p in (root, tmp_path)
    )
    assert first == second
    sealed = data.split_demos([f"demo_{i}" for i in range(34)])["test"]
    assert not set(sealed) & set(first["demos"])
    written = {p.stem for p in (root / "features").iterdir()}
    assert written == set(first["demos"])
    splits = [r["split"] for r in listing["demos"].values()]
    assert splits.count("validation") == 5 and splits.count("train") == 24
    # Extra pictures come from training recordings only.
    pictures = {p.stem for p in (root / "extra" / "frames").iterdir()}
    assert pictures == {n for n, r in listing["demos"].items() if r["split"] == "train"}
    # Every step of a moving bowl is clearly above the 5 mm that counts as moving.
    for name in first["demos"]:
        with np.load(root / "frames" / f"{name}.npz") as saved:
            steps = np.linalg.norm(np.diff(saved["bowl"], axis=0), axis=1)
        assert ((steps < 1e-12) | (steps > 0.008)).all() and (steps > 0).any()


def test_the_second_practice_set_shares_nothing_with_the_first(practice, tmp_path):
    import json

    from worldmodel import datasets, synthetic

    about = datasets.DATASETS
    assert about["practice"].repeat == "practice_kept" and not about["practice"].kept
    kept = {name for name, d in about.items() if d.kept}
    assert kept == {d.repeat for d in about.values() if d.repeat}
    synthetic.write(tmp_path, "practice_kept")
    first, second = (
        {
            sha
            for name in ("manifest.json", "features.json", "features-blurred.json")
            for sha in json.dumps(json.loads((root / name).read_text())).split('"')
            if len(sha) == 64 and sha != "0" * 64
        }
        for root in (practice[0], tmp_path)
    )
    # The split names and the code are the same, and no recording is.
    shared = {
        json.loads((tmp_path / "manifest.json").read_text())[k]
        for k in ("generator", "split_digest")
    }
    assert len(first) > 80 and first & second == shared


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


COMPARISONS = {
    "actions": (
        {
            "candidate": version(updates=8),
            "baseline": version(updates=8, actions="shuffled"),
        },
        2,
        10,
    ),
    "encoder": (
        {
            arm: version(updates=8, encoder=encoder, history=5, recordings=10)
            for arm, encoder in (("candidate", "blurred"), ("baseline", "sharp"))
        },
        4,
        25,
    ),
    "history": (
        {
            "candidate": version(updates=8, history=1),
            "baseline": version(updates=8, history=4),
        },
        3,
        25,
    ),
}


def quiet(*_, **__):
    pass


def study(practice, comparison, folder):
    """Write one finished three-seed result on practice data. It is checked, not judged."""
    import json

    from worldmodel import dynamics, reader, seeds

    root, listing, scale = practice
    versions, first, main = comparison
    (folder / "data.json").write_text(json.dumps(listing))
    for encoder in {v["encoder"] for v in versions.values()}:
        everything = dynamics.Lessons(root, listing, version(encoder=encoder), 0, "cpu")
        file = folder / f"reader-{encoder}.pt"
        reader.make(everything, root, listing, encoder, file, 32, 20)
    for seed in range(3):
        for arm, chosen in versions.items():
            lessons = dynamics.Lessons(root, listing, chosen, seed, "cpu")
            dynamics.train(
                lessons, folder, arm, seed, chosen, first, scale, "x", None, quiet
            )
        dynamics.forecast(
            root, listing, folder, seed, versions, first, scale, "cpu", quiet
        )
    seeds.combine_runs(folder, [0, 1, 2], main)


@pytest.fixture(scope="module", params=COMPARISONS)
def finished(request, practice, tmp_path_factory):
    folder = tmp_path_factory.mktemp(request.param)
    study(practice, COMPARISONS[request.param], folder)
    return request.param, folder


only_actions = pytest.mark.parametrize("finished", ["actions"], indirect=True)


def test_separate_code_confirms_an_untouched_result(practice, finished):
    from worldmodel import verify

    compare, folder = finished
    versions, first, main = COMPARISONS[compare]
    given = (practice[0], folder, [0, 1, 2], versions, first)
    assert verify.check_result(*given, main, 2) == []
    assert (folder / "seeds-checked.json").exists()
    # The same files do not pass for other settings.
    wrong = verify.check_result(*given[:4], first + 1, main, 2)
    assert wrong and not (folder / "seeds-checked.json").exists()
    assert verify.check_result(*given, 5, 2)[0][0] == "main"


def test_the_page_shows_exactly_the_scored_forecasts(
    practice, finished, tmp_path, monkeypatch
):
    import json
    from dataclasses import replace

    from worldmodel import datasets, export, verify

    compare, folder = finished
    if compare != "actions":
        # The edited actions take most of the time and do not depend on the comparison.
        few = {k: export.ACTIONS[k] for k in ("recorded", "other")}
        monkeypatch.setattr(export, "ACTIONS", few)
    versions, first, main = COMPARISONS[compare]
    given = (practice[0], folder, [0, 1, 2], versions, first, main)
    verify.check_result(*given, 2)
    job = {"versions": versions, "first": first, "main": main, "compare": compare}
    about = replace(datasets.DATASETS["practice"], scale=practice[2])
    path = export.build(practice[0], folder, tmp_path / "page", job, about)
    made = json.loads(path.read_text())
    assert made["format"] == 2 and made["compare"] == compare and made["main"] == main
    assert made["largest_gap_to_scored_mm"] < 0.5
    assert [m["id"] for m in made["models"]] == ["candidate", "baseline"]
    assert made["models"][0]["label"] != made["models"][1]["label"]
    assert set(made["encoders"]) == set(practice[1]["encoders"])
    one = made["recordings"][0]
    assert one["first_start"] == first and one["starts"] == one["steps"] - 1 - first
    paths = np.fromfile(tmp_path / "page" / f"{one['name']}-paths.bin", "<i2")
    shape = (2, 3, len(made["actions"]), one["starts"], 25, 6)
    assert paths.size == np.prod(shape)
    with np.load(folder / "forecasts-1.npz") as saved:
        scored = saved["baseline_10"][: one["starts"]]
    shown = paths.reshape(shape)[1, 1, 0, :, 9] / 1e4
    inside = ~np.isnan(scored[:, 0])
    assert np.abs(shown[inside] - scored[inside]).max() < 0.0006
    maps = np.fromfile(tmp_path / "page" / f"{one['name']}-maps.bin", np.uint8)
    frames = 2 * one["steps"] + 2 * 3 * one["starts"] * 25
    assert maps.size == frames * 64 * 3


@only_actions
@pytest.mark.parametrize("part", ["bowl_moving", "bowl_still", "arm"])
@pytest.mark.parametrize(
    "key", ["candidate_mm", "stays_still_mm", "mean_lead_mm", "reader_mm", "windows"]
)
def test_separate_code_finds_one_wrong_number(practice, finished, tmp_path, part, key):
    import json
    import shutil

    from worldmodel import verify

    folder = tmp_path / "copy"
    shutil.copytree(finished[1], folder)
    report = json.loads((folder / "seeds.json").read_text())
    block = report["horizons"]["25"][part]
    if isinstance(block[key], list):
        block[key][2] += 0.02
    elif isinstance(block[key], dict):
        block[key]["baseline"] += 0.02
    else:
        block[key] += 0.02 if key != "windows" else 1
    (folder / "seeds.json").write_text(json.dumps(report))
    wrong = verify.check_seeds(practice[0], practice[1], folder, 2, 10)
    assert len(wrong) == 1 and wrong[0][:3] == [25, part, key]


@only_actions
@pytest.mark.parametrize("kind", ["model", "reader"])
def test_separate_code_notices_other_weights(practice, finished, tmp_path, kind):
    """Forecasts must come from the saved models and readers, not only add up."""
    import shutil

    import torch

    from worldmodel import verify

    folder = tmp_path / "copy"
    shutil.copytree(finished[1], folder)
    if kind == "model":
        shutil.copy(folder / "candidate-1.pt", folder / "candidate-0.pt")
    else:
        state = torch.load(folder / "reader-sharp.pt", weights_only=True)
        state["centre"][4] += 0.003
        torch.save(state, folder / "reader-sharp.pt")
    versions, first, _ = COMPARISONS["actions"]
    given = (practice[0], practice[1], folder, [0, 1, 2], versions, first, 2)
    wrong, *_ = verify.check_models(*given)
    if kind == "model":
        assert wrong and {w[0] for w in wrong} == {0}
        assert "baseline" not in {w[1] for w in wrong}
    else:
        # Found in the reader's own readings, and in every forecast that it read.
        ways = {"candidate", "baseline", "wrong_actions"}
        assert {w[1] for w in wrong} == {"sharp"} | ways


@only_actions
def test_wrong_decision_or_interval_is_found(practice, finished, tmp_path):
    import json
    import shutil

    from worldmodel import verify

    folder = tmp_path / "copy"
    shutil.copytree(finished[1], folder)
    original = json.loads((folder / "seeds.json").read_text())

    def check(change):
        report = json.loads(json.dumps(original))
        change(report)
        (folder / "seeds.json").write_text(json.dumps(report))
        return verify.check_seeds(practice[0], practice[1], folder, 2, 10)

    def flip(report):
        report["better"] = None if report["better"] else "candidate"

    def narrow(report):
        block = report["horizons"]["5"]["arm"]
        block["interval_over_recordings"] = [block["mean_lead_mm"]] * 2

    assert [w[0] for w in check(flip)] == ["decision"]
    assert [w[:3] for w in check(narrow)] == [[5, "arm", "interval"]]


@pytest.fixture(scope="module")
def opened(practice, tmp_path_factory):
    """A finished study on a kept set, whose test recordings were opened and scored."""
    from dataclasses import replace
    from types import SimpleNamespace

    from worldmodel import datasets, job, synthetic

    base = tmp_path_factory.mktemp("kept")
    root, folder, here = (base / n for n in ("data", "study", "windows"))
    for place in (root, folder, here):
        place.mkdir()
    synthetic.write(root, "practice_kept")
    kept = (root, data.listing(root, ["sharp", "blurred"]), practice[2])
    # Two encoders, so there are two readers. One past frame, because that is quicker.
    versions = {
        arm: version(updates=4, encoder=encoder, history=1)
        for arm, encoder in (("candidate", "blurred"), ("baseline", "sharp"))
    }
    first, main = 2, 25
    study(kept, (versions, first, main), folder)
    about = replace(datasets.DATASETS["practice_kept"], scale=practice[2])
    at = SimpleNamespace(about=about, data=root, folder=folder, here=here)
    order = {"study": "a" * 12, "data": "practice_kept", "seeds": [0, 1, 2]}
    order |= {"versions": versions, "first": first, "main": main}
    order |= {"compare": "encoder", "code": job.code_digest(), "inputs": {}}
    opening = {"campaign": "b" * 12, "task": "a" * 12}

    def run(stage, part="test", **more):
        given = order | {"stage": stage, "part": part, "opening": None} | more
        return job.run(given, at)[0]

    made = run("unseal", "", opening=opening)
    for seed in range(3):
        made |= run("forecast", seed=seed)
    made |= run("score") | run("recheck") | run("export")
    return SimpleNamespace(run=run, at=at, opening=opening, made=made, order=order)


def test_only_an_opening_for_this_study_unseals_the_test_recordings(opened, practice):
    from dataclasses import replace
    from types import SimpleNamespace

    from worldmodel import job

    for wrong in (
        None,
        {},
        {"campaign": "b" * 12},
        opened.opening | {"task": "c" * 12},
        opened.opening | {"campaign": ""},
    ):
        with pytest.raises(data.SealedSplit) as refused:
            opened.run("unseal", "", opening=wrong)
        assert job.reason(refused.value) == "sealed"
    # A set that searches may use, and real recordings, stay closed even with an opening.
    for change in ({"kept": False}, {"synthetic": False}):
        at = vars(opened.at) | {"about": replace(opened.at.about, **change)}
        given = opened.order | {
            "stage": "unseal",
            "part": "",
            "opening": opened.opening,
        }
        with pytest.raises(data.SealedSplit):
            job.run(given, SimpleNamespace(**at))
    # No test recording is written with the prepared ones.
    sealed = set(data.split_demos([f"demo_{i}" for i in range(34)])["test"])
    for root in (practice[0], opened.at.data):
        assert not sealed & {p.stem for p in root.rglob("demo_*")}


@pytest.mark.parametrize("device,seen", [("cpu", ""), ("cuda", "0")])
def test_practice_jobs_cannot_see_the_gpu(monkeypatch, device, seen):
    from types import SimpleNamespace

    pytest.importorskip("torch")
    from worldmodel import dynamics, job

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(dynamics, "limit_memory", lambda: None)
    look = {"reader": lambda *_: ({}, os.environ["CUDA_VISIBLE_DEVICES"])}
    monkeypatch.setattr(job, "STAGES", look)
    given = {"stage": "reader", "part": "", "inputs": {}, "code": job.code_digest()}
    at = SimpleNamespace(about=SimpleNamespace(device=device))
    assert job.run(given, at)[1] == seen


def test_kept_recordings_never_become_pictures(opened):
    import json

    # The part before the test recordings: the repeat itself, on validation recordings.
    opened.run("recheck", "")
    opened.run("export", "")
    page = opened.at.here / "forecasts"
    made = json.loads((page / "manifest.json").read_text())
    assert made["split"] == "validation" and made["seen_maps"] == 0
    assert [a["id"] for a in made["actions"]] == ["recorded", "other"]
    paths = {r["paths"]["name"] for r in made["recordings"]}
    assert not any(r.keys() & {"sheet", "maps"} for r in made["recordings"])
    assert {p.name for p in page.iterdir()} == paths | {"manifest.json"}


def test_opened_recordings_are_scored_with_the_same_models_and_rules(opened):
    import json

    from worldmodel.prepare import sha256

    folder = opened.at.folder
    names = {f"{arm}-{s}.pt" for arm in ("candidate", "baseline") for s in range(3)}
    names |= {"data.json", "reader-sharp.pt", "reader-blurred.pt"}
    assert {f"test/{n}" for n in names} <= set(opened.made)
    for name in names - {"data.json", "reader-sharp.pt", "reader-blurred.pt"}:
        assert sha256(opened.made[f"test/{name}"]) == sha256(folder / name)
    known = json.loads((folder / "test/data.json").read_text())
    sealed = set(data.split_demos([f"demo_{i}" for i in range(34)])["test"])
    assert known["scored"] == "test" and set(data.scored(known)) == sealed
    assert {r["split"] for r in known["demos"].values()} == {"train", "test"}
    one, two = (
        json.loads((f / "seeds.json").read_text()) for f in (folder, folder / "test")
    )
    assert one["seeds"] == two["seeds"] and one["main"] == two["main"]
    assert one["horizons"] != two["horizons"]
    # The controller gets the paths to check the scores. Nobody gets a picture.
    page = opened.at.here / "test" / "forecasts"
    made = json.loads((page / "manifest.json").read_text())
    assert made["split"] == "test" and made["seen_maps"] == 0
    assert {r["name"] for r in made["recordings"]} == sealed
    assert [a["id"] for a in made["actions"]] == ["recorded", "other"]
    assert {p.suffix for p in page.iterdir()} == {".bin", ".json"}
    assert not list(page.glob("*-maps.bin"))
    assert made["hashes"]["candidate-1"] == sha256(folder / "candidate-1.pt")


@pytest.mark.parametrize("kind", ["model", "reader"])
def test_other_models_or_readers_cannot_be_scored_on_the_test_recordings(
    opened, tmp_path, kind
):
    import shutil

    import torch

    from worldmodel import verify

    target = tmp_path / "test"
    shutil.copytree(opened.at.folder / "test", target)
    known = {"encoders": {"sharp": "", "blurred": ""}}
    assert verify.check_same(known, target, opened.at.folder) == []
    if kind == "model":
        shutil.copy(target / "candidate-1.pt", target / "candidate-0.pt")
        name = "candidate-0.pt"
    else:
        name = "reader-sharp.pt"
        state = torch.load(target / name, weights_only=True)
        state["nets"][1]["head.2.bias"][4] += 0.003
        torch.save(state, target / name)
    found = verify.check_same(known, target, opened.at.folder)
    assert found == [[name, "differs"]]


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


def test_labels_name_the_setting_that_differs():
    from worldmodel import datasets

    both = version(encoder="dinov2", history=1, recordings=8)
    said = {k: datasets.describe(k, both) for k in both}
    assert said == {
        "actions": ("Real actions", "trained on real actions"),
        "encoder": ("DINOv2", "using DINOv2"),
        "history": ("1 past frame", "that sees 1 past frame"),
        "updates": ("16 updates", "trained for 16 updates"),
        "recordings": ("8 recordings", "trained on 8 recordings"),
    }
    for about in datasets.DATASETS.values():
        limits = about.limits()
        assert about.encoders[0] in limits["encoder"]
        assert about.history in limits["history"] and about.updates in limits["updates"]
        assert about.training in limits["recordings"]
