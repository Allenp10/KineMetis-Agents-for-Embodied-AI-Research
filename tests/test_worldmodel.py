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
