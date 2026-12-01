from types import SimpleNamespace

from soccer_eval.scenario import Bot, Checkpoint, SelfPlay

from subpolicies.ball_duel import POLICY as BALL_DUEL
from subpolicies.defense import POLICY as DEFENSE
from subpolicies.positioning import POLICY as POSITIONING

from . import POLICY


def test_rosters_and_first_gate():
    assert POLICY.team_size == 5
    assert [p.team_size for p in (BALL_DUEL, DEFENSE, POSITIONING)] == [3, 3, 3]
    stage = POLICY.train.stages[0]
    assert not stage.finished(550, 100, {"goals_for": 0.8})
    assert not stage.finished(600, 100, {})
    assert not stage.finished(600, 100, {"goals_for": 0.6})
    assert stage.finished(600, 100, {"goals_for": 0.7})


def test_self_play_refresh_and_partners(tmp_path):
    from soccer_eval.isaaclab.control import Controllers

    raw = SimpleNamespace(common_step_counter=0)
    env = SimpleNamespace(unwrapped=raw)
    current = tmp_path / "current"
    current.mkdir()
    selfplay = SelfPlay(pool=2, fallback=Bot("player"))
    controls = Controllers(env, 7, checkpoints=current)
    assert controls.choose(selfplay) == selfplay.fallback
    for i in (9, 10, 11):
        (current / f"model_{i}.pt").touch()
    raw.common_step_counter = 249
    assert controls.choose(selfplay) == selfplay.fallback
    raw.common_step_counter = 250
    recent = {current / "model_10.pt", current / "model_11.pt"}
    assert {controls.choose(selfplay).path for _ in range(32)} == recent

    partner = tmp_path / "older"
    (partner / "checkpoints").mkdir(parents=True)
    file = partner / "checkpoints" / "old.pt"
    file.touch()
    single = tmp_path / "partner.pt"
    single.touch()
    controls = Controllers(env, 7, current, [partner, single])
    assert {controls.choose(selfplay).path for _ in range(64)} == recent | {file, single}
    new = partner / "checkpoints" / "later.pt"
    new.touch()
    raw.common_step_counter += 250
    assert {controls.choose(selfplay).path for _ in range(64)} == recent | {file, single, new}
    assert Controllers(env, 7, evaluated=file).choose(selfplay) == Checkpoint(file)
