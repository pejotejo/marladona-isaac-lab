import os
import sys

import numpy as np
import pytest
from rerun.recording import load_recording
from soccer_eval.record import write_episode
from soccer_eval.serve import child, free_port
from soccer_eval.viewer import (
    CONTROL_CELL,
    Catalog,
    _closest,
    _control_grid,
    _Tensors,
    dataset_name,
    find_evals,
    prepare,
    segment_id,
)


def episode(scenario="duel", index=0):
    return {
        "schema": "soccer_eval.episode/1",
        "policy": "midfield",
        "checkpoint": "model_20",
        "scenario": scenario,
        "episode": index,
        "seed": 7,
        "dt": 0.08,
        "end_reason": "goal",
        "metrics": {"goals_for": 1},
        "field": {"length": 5.4, "width": 3.6, "goal_width": 1.44},
        "robots": [
            {"team": "own", "index": 0, "control": "learner"},
            {"team": "opp", "index": 0, "control": "bot:keeper"},
        ],
        "reward_weights": {"goal": 10, "cost": -2},
        "frames": {
            "t": [0.0, 0.08],
            "ball": [[0, 0], [0.1, 0]],
            "owner": [-1, 0],
            "robots": [[[0, 0, 0], [1, 0, 3.14]], [[0.1, 0, 0], [1, 0, 3.14]]],
            "reward": {"goal": [0, 10], "cost": [-3, 1]},
            "events": [
                {"t": 0.08, "type": "kick_target", "origin": [0.1, 0], "target": [2.7, 0.2]},
                {"t": 0.08, "type": "goal"},
            ],
        },
    }


def test_episode_recordings(tmp_path):
    source = write_episode(tmp_path, episode())
    replay = prepare(tmp_path)
    assert sorted(p.name for p in replay.iterdir()) == ["duel_ep0.rrd", "format", "layout.rbl"]
    recording = load_recording(replay / "duel_ep0.rrd")
    assert recording.recording_id() == segment_id(source)
    assert [c.name for c in recording.schema().index_columns()] == ["time"]
    paths = set(recording.schema().entity_paths())
    assert {"/pitch/field", "/step/goal", "/step/total", "/cumulative/cost", "/lines/step/goal",
            "/lines/cumulative/total", "/overlays/kick_target", "/overlays/ball_path", "/overlays/walk_path",
            "/overlays/control"} <= paths

    def column(path, name):
        batches = (c.to_record_batch() for c in recording.chunks() if c.entity_path == path)
        return [row for batch in batches if name in batch.schema.names for row in batch.column(name).to_pylist()]

    # Bars: goal (episode total 10) before cost (-2), total last; each bar has zero-width partners.
    assert column("/step/goal", "BarChart:abscissa")[0][0]["buffer"] == [0, 0]
    assert column("/step/cost", "BarChart:abscissa")[0][0]["buffer"] == [1, 1]
    assert [r[0]["buffer"][0] for r in column("/step/cost", "BarChart:values")] == [-3, 1]
    assert [r[0]["buffer"][0] for r in column("/cumulative/cost", "BarChart:values")] == [-3, -2]
    # The total's partners pin the value axis to the episode's largest absolute value.
    assert column("/cumulative/total", "BarChart:values")[-1][0]["buffer"] == pytest.approx([8, 10.5, -10.5])
    assert np.allclose(column("/pitch/robots", "Points2D:positions"), [[[0, 0], [1, 0]], [[0.1, 0], [1, 0]]])
    assert np.allclose(column("/overlays/kick_target/mark", "Points2D:positions"), [[[2.7, 0.2]]])
    assert len(column("/overlays/control", "SegmentationImage:buffer")) == 2


def test_tensor_column_rows():
    rows = _Tensors([[1.0, 0.0], [2.0, 5.0]]).as_arrow_array().to_pylist()
    assert [(r["shape"], r["buffer"]) for r in rows] == [([2], [1, 0]), ([2], [2, 5])]


def test_closest_robot_per_cell():
    field = {"length": 5.4, "width": 3.6}
    grid = _control_grid(field)
    assert grid.shape == (round(3.6 / CONTROL_CELL), round(5.4 / CONTROL_CELL), 2)
    assert np.allclose(grid[0, 0], [-2.7 + CONTROL_CELL / 2, -1.8 + CONTROL_CELL / 2])
    # Robot 1 is parked off the pitch, so robot 0 is closest everywhere in frame 0; in frame 1 the halves split.
    positions = np.array([[[-1.0, 0.0], [0.0, 5.0]], [[-1.0, 0.0], [1.0, 0.0]]])
    owner = _closest(grid, positions, field)
    assert (owner[0] == 1).all()
    assert (owner[1][grid[..., 0] < -0.1] == 1).all() and (owner[1][grid[..., 0] > 0.1] == 2).all()
    assert (_closest(grid, np.full((1, 1, 2), 9.0), field) == 0).all()  # Nobody on the pitch.


def test_prepare_keeps_current_recordings(tmp_path):
    write_episode(tmp_path, episode())
    target = prepare(tmp_path) / "duel_ep0.rrd"
    built = target.stat().st_mtime_ns
    prepare(tmp_path)
    assert target.stat().st_mtime_ns == built
    (tmp_path / "replay" / "format").write_text("old\n")
    prepare(tmp_path)
    assert target.stat().st_mtime_ns != built


def test_find_and_name_evaluations(tmp_path):
    first = tmp_path / "midfield" / "2026-12-03_round6" / "eval" / "model_0010000_seed7_n20"
    second = tmp_path / "defense" / "run(1)" / "eval" / "model_5"
    sources = [write_episode(d, episode()) for d in (first, second)]
    (tmp_path / "midfield" / "empty" / "eval" / "x" / "episodes").mkdir(parents=True)
    assert find_evals([tmp_path]) == sorted([first.resolve(), second.resolve()])
    assert find_evals([first]) == [first.resolve()]
    assert dataset_name(first) == "midfield 2026-12-03_round6 : model_0010000_seed7_n20"
    assert dataset_name(second) == "defense run_1_ : model_5"
    assert segment_id(sources[0]) == "duel ep00 model_0010000_seed7_n20"


def test_catalog_registers_new_evaluations(tmp_path):
    first = tmp_path / "midfield" / "a" / "eval" / "m1"
    write_episode(first, episode())
    write_episode(first, episode("duel", 1))
    port = free_port(0)
    with child([sys.executable, "-m", "rerun", "server", "--port", str(port)], env={**os.environ, "RUST_LOG": "warn"}):
        catalog = Catalog(f"rerun+http://127.0.0.1:{port}", [tmp_path])
        catalog.sync()
        dataset = catalog.client.get_dataset("midfield a : m1")
        assert sorted(dataset.segment_ids()) == ["duel ep00 m1", "duel ep01 m1"]
        assert catalog.segments[str(dataset.id).lower()] == ["duel ep00 m1", "duel ep01 m1"]
        assert dataset.default_blueprint()
        # A new evaluation gets its own dataset; a new episode joins its evaluation's.
        write_episode(tmp_path / "midfield" / "a" / "eval" / "m2", episode("solo"))
        write_episode(first, episode("solo"))
        catalog.sync()
        assert sorted(dataset.segment_ids()) == ["duel ep00 m1", "duel ep01 m1", "solo ep00 m1"]
        assert catalog.client.get_dataset("midfield a : m2").segment_ids() == ["solo ep00 m2"]
