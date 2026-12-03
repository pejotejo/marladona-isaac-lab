import os
import sys

import numpy as np
from rerun.recording import load_recording
from soccer_eval.record import write_episode
from soccer_eval.serve import child, free_port
from soccer_eval.viewer import (
    GAUGE_CELLS,
    HEAT_CELL,
    Catalog,
    _gauge,
    _heat_grid,
    _heatmap,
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


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def test_episode_layers(tmp_path):
    write_episode(tmp_path, episode())
    replay = prepare(tmp_path)
    assert sorted(p.name for p in replay.glob("*.rrd")) == ["duel_ep0.rrd", "info.rrd"]
    recording = load_recording(replay / "duel_ep0.rrd")
    # Every layer of an evaluation shares its recording id; each episode has its own timeline.
    assert recording.recording_id() == segment_id(tmp_path)
    assert [c.name for c in recording.schema().index_columns()] == ["duel ep00"]
    paths = set(recording.schema().entity_paths())
    assert {"/reward/terms/goal", "/reward/total", "/reward_cum/terms/cost", "/reward_cum/total", "/rewards",
            "/overlays/kick_target", "/overlays/ball_path", "/overlays/walk_path",
            "/overlays/heat_own", "/overlays/heat_opp"} <= paths
    assert "/events" not in paths
    assert "/pitch/field" in set(load_recording(replay / "info.rrd").schema().entity_paths())

    def column(path, name):
        batches = (c.to_record_batch() for c in recording.chunks() if c.entity_path == path)
        return next(batch.column(name).to_pylist() for batch in batches if name in batch.schema.names)

    first, last = (t[0].splitlines() for t in column("/rewards", "TextDocument:text"))
    # Rows by absolute episode total: goal (10) before cost (-2); the total row comes last.
    assert [cells(row)[:2] + cells(row)[3:4] for row in first[2:]] == [
        ["goal ×10", "0", "0"], ["cost ×-2", "-3.000", "-3.000"], ["**total**", "-3.000", "-3.000"]]
    assert cells(last[-1])[1] == "+11.000" and cells(last[-1])[3] == "+8.000"
    assert cells(last[2])[4] == _gauge(1)  # Goal's sum is the episode's largest: a full gauge.
    assert np.allclose(column("/pitch/robots", "Points2D:positions"), [[[0, 0], [1, 0]], [[0.1, 0], [1, 0]]])
    assert np.allclose(column("/overlays/kick_target/mark", "Points2D:positions"), [[[2.7, 0.2]]])


def test_gauge_steps():
    space = " " * GAUGE_CELLS
    assert _gauge(0) == f"`{space}│{space}`"
    assert _gauge(1) == f"`{space}│{'█' * GAUGE_CELLS}`"
    assert _gauge(-2) == f"`{'█' * GAUGE_CELLS}│{space}`"  # Clipped.
    assert _gauge(3 / (2 * GAUGE_CELLS)) == f"`{space}│{'█▌'.ljust(GAUGE_CELLS)}`"
    assert _gauge(-1 / (2 * GAUGE_CELLS)) == f"`{'▐'.rjust(GAUGE_CELLS)}│{space}`"


def test_heatmap_peaks_where_robots_stood():
    corner, size = _heat_grid({"length": 5.4, "width": 3.6})
    rgba = _heatmap(np.array([[1.0, -0.5]] * 10 + [[-2.0, 1.0]]), corner, size, [70, 150, 255])
    assert rgba.shape == (size[1], size[0], 4)
    row, column = np.unravel_index(rgba[..., 3].argmax(), rgba.shape[:2])
    assert np.allclose(corner + (np.array([column, row]) + 0.5) * HEAT_CELL, [1.0, -0.5], atol=HEAT_CELL)
    assert rgba[0, 0, 3] == 0 and (rgba[..., :3] == [70, 150, 255]).all()


def test_prepare_keeps_current_layers(tmp_path):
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
    for d in (first, second):
        write_episode(d, episode())
    (tmp_path / "midfield" / "empty" / "eval" / "x" / "episodes").mkdir(parents=True)
    assert find_evals([tmp_path]) == sorted([first.resolve(), second.resolve()])
    assert find_evals([first]) == [first.resolve()]
    assert dataset_name(first) == "midfield 2026-12-03_round6"
    assert segment_id(first) == "model_0010000_seed7_n20"
    assert dataset_name(second) == "defense run_1_"


def test_catalog_registers_new_evaluations(tmp_path):
    first = tmp_path / "midfield" / "a" / "eval" / "m1"
    write_episode(first, episode())
    write_episode(first, episode("duel", 1))
    port = free_port(0)
    with child([sys.executable, "-m", "rerun", "server", "--port", str(port)], env={**os.environ, "RUST_LOG": "warn"}):
        catalog = Catalog(f"rerun+http://127.0.0.1:{port}", [tmp_path])
        catalog.sync()
        dataset = catalog.client.get_dataset("midfield a")
        assert dataset.segment_ids() == ["m1"]
        table = dataset.segment_table().to_arrow_table()
        assert sorted(table["rerun_layer_names"][0].as_py()) == ["duel_ep0", "duel_ep1", "info"]
        assert {"duel ep00:start", "duel ep01:start"} <= set(table.column_names)
        assert dataset.default_blueprint()
        # A second evaluation of the same run joins its dataset; another run gets its own.
        write_episode(tmp_path / "midfield" / "a" / "eval" / "m2", episode("solo"))
        write_episode(tmp_path / "midfield" / "b" / "eval" / "m1", episode("solo"))
        catalog.sync()
        assert sorted(dataset.segment_ids()) == ["m1", "m2"]
        assert catalog.client.get_dataset("midfield b").segment_ids() == ["m1"]
        assert sorted(d.name for d in catalog.client.datasets()) == ["midfield a", "midfield b"]
