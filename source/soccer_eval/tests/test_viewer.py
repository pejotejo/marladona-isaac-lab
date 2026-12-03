import os
import sys

import numpy as np
from rerun.recording import load_recording
from soccer_eval.record import write_episode
from soccer_eval.serve import child, free_port
from soccer_eval.viewer import Catalog, dataset_name, find_evals, prepare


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
            "events": [{"t": 0.08, "type": "goal"}],
        },
    }


def test_episode_recording(tmp_path):
    write_episode(tmp_path, episode())
    replay = prepare(tmp_path)
    assert (replay / "layout.rbl").stat().st_size > 0
    recording = load_recording(replay / "duel_ep0.rrd")
    assert recording.recording_id() == "duel_ep0"
    paths = set(recording.schema().entity_paths())
    assert {"/reward/terms/goal", "/reward/total", "/reward_cum/terms/cost", "/reward_cum/total", "/rewards"} <= paths
    assert "/events" not in paths

    def column(path, name):
        batches = (c.to_record_batch() for c in recording.chunks() if c.entity_path == path)
        return next(batch.column(name).to_pylist() for batch in batches if name in batch.schema.names)

    tables = [t[0] for t in column("/rewards", "TextDocument:text")]
    # Rows by absolute episode total: goal (10) before cost (-2); the total row comes last.
    assert tables[0].splitlines()[2:] == ["| goal | ×10 | 0 | 0 |", "| cost | ×-2 | -3.000 | -3.000 |",
                                          "| **Total** | | **-3.000** | **-3.000** |"]
    assert tables[1].splitlines()[-1] == "| **Total** | | **+11.000** | **+8.000** |"
    assert np.allclose(column("/pitch/robots", "Points2D:positions"), [[[0, 0], [1, 0]], [[0.1, 0], [1, 0]]])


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
    for d in (first, second):
        write_episode(d, episode())
    (tmp_path / "midfield" / "empty" / "eval" / "x" / "episodes").mkdir(parents=True)
    assert find_evals([tmp_path]) == sorted([first.resolve(), second.resolve()])
    assert find_evals([first]) == [first.resolve()]
    assert dataset_name(first) == "midfield 2026-12-03_round6 model_0010000_seed7_n20"
    assert dataset_name(second) == "defense run_1_ model_5"


def test_catalog_registers_new_evaluations(tmp_path):
    first = tmp_path / "midfield" / "a" / "eval" / "m1"
    write_episode(first, episode())
    write_episode(first, episode("duel", 1))
    port = free_port(0)
    with child([sys.executable, "-m", "rerun", "server", "--port", str(port)], env={**os.environ, "RUST_LOG": "warn"}):
        catalog = Catalog(f"rerun+http://127.0.0.1:{port}", [tmp_path])
        catalog.sync()
        dataset = catalog.client.get_dataset("midfield a m1")
        assert sorted(dataset.segment_ids()) == ["duel_ep0", "duel_ep1"]
        assert dataset.default_blueprint()
        second = tmp_path / "midfield" / "b" / "eval" / "m2"
        write_episode(second, episode("solo"))
        catalog.sync()
        assert catalog.client.get_dataset("midfield b m2").segment_ids() == ["solo_ep0"]
        assert sorted(d.name for d in catalog.client.datasets()) == ["midfield a m1", "midfield b m2"]
