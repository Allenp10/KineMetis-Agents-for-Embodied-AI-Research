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
