import pytest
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
            "reward": {"goal": [0, 10], "cost": [-3, 1]},
            "events": [{"t": 0.08, "type": "goal"}],
        },
    }
    write_episode(tmp_path, episode)
    out = tmp_path / "replay.rrd"
    assert build([tmp_path], out) == out
    assert out.stat().st_size > 0
    recording = load_recording(out)
    paths = recording.schema().entity_paths()
    assert {"/reward/goal", "/reward/total", "/reward_cum/goal", "/reward_cum/total"} <= set(paths)
    assert "/events" not in paths and "/episode" not in paths

    def column(path, name):
        batches = (c.to_record_batch() for c in recording.chunks() if c.entity_path == "/rewards/" + path)
        return next(batch.column(name).to_pylist() for batch in batches if name in batch.schema.names)

    assert column("names", "Points2D:labels") == [["term ×weight", "goal ×10", "cost ×-2", "TOTAL"]]
    assert column("step/cost/value", "Points2D:labels") == [["-3.000"], ["+1.000"]]
    assert column("cum/cost/value", "Points2D:labels") == [["-3.000"], ["-2.000"]]
    arm = column("step/cost/arm", "LineStrips2D:strips")
    cumulative = column("cum/cost/bar", "LineStrips2D:strips")

    def extent(frame):
        start, end = frame[0]
        return end[0] - start[0]

    # Log needle: sign kept, a larger step swings further.
    assert extent(arm[0]) < 0 < extent(arm[1]) < -extent(arm[0])
    assert extent(cumulative[1]) == pytest.approx(2 / 3 * extent(cumulative[0]))
