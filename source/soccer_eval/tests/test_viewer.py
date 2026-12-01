from rerun.recording import load_recording
from soccer_eval.record import write_episode
from soccer_eval.viewer import build


def test_build_replay(tmp_path):
    episode = {
        "schema": "soccer_eval.episode/1",
        "policy": "midfield",
        "checkpoint": "model_20",
        "scenario": "duel",
        "episode": 0,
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
            "reward": {"goal": [0, 10], "cost": [0, -2]},
            "events": [{"t": 0.08, "type": "goal"}],
        },
    }
    write_episode(tmp_path, episode)
    out = tmp_path / "replay.rrd"
    assert build([tmp_path], out) == out
    assert out.stat().st_size > 0
    recording = load_recording(out)
    paths = recording.schema().entity_paths()
    assert {"/rewards", "/reward/goal", "/reward/total", "/reward_cum/goal", "/reward_cum/total"} <= set(paths)
    assert "/events" not in paths and "/episode" not in paths
    batch = next(c.to_record_batch() for c in recording.chunks() if c.entity_path == "/rewards")
    documents = batch.column("TextDocument:text").to_pylist()
    assert len(documents) == 2
    final = documents[-1][0]
    assert final.index("goal ×10") < final.index("cost ×-2") < final.index("TOTAL")
    assert "**+10.000** | 10.000 | " + "■" * 12 in final
    assert "**-2.000** | -2.000 | □□" in final
    assert "**TOTAL** | **8.000** | **8.000**" in final
