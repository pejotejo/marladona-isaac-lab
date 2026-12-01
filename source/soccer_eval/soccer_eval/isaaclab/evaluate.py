from shutil import rmtree

from ..metrics import DEFAULT_METRICS
from ..record import Replay, write_episode, write_summary
from ..scenario import Stage
from ..tracker import EpisodeTracker
from ..viewer import build
from .control import load_actor
from .env import ScenarioEnv, snapshot


def checkpoint_path(run, filename):
    folder = run / "checkpoints"
    if filename:
        return folder / filename
    paths = folder.glob("model_*.pt")
    try:
        return max(paths, key=lambda p: int(p.stem.split("_")[-1]))
    except ValueError as exc:
        raise ValueError(f"No numbered checkpoint in {folder}") from exc


def evaluate(policy, args):
    path = checkpoint_path(args.run, args.checkpoint)
    out = args.run / "eval" / f"{path.stem}_seed{args.seed}_n{args.episodes}"
    if args.force and out.exists():
        rmtree(out)
    out.mkdir(parents=True, exist_ok=False)
    stages = [Stage({s: 1.0}) for s in policy.eval]
    env = ScenarioEnv(policy, stages, 1, args.seed, args.device)
    try:
        actor = load_actor(path, env)
        weights = {r.name: r.weight for r in policy.rewards}
        results = []
        for j, scenario in enumerate(policy.eval):
            env.matches.stage = j
            for episode in range(args.episodes):
                seed = args.seed + episode
                env.unwrapped.seed(seed)
                obs = env.reset()
                tracker = EpisodeTracker((*DEFAULT_METRICS, *policy.metrics))
                replay = Replay(
                    policy.name, path.stem, scenario, episode, seed, weights, snapshot(env.unwrapped), 0
                )
                while True:
                    obs, _, done, _ = env.step(actor(obs))
                    m = env.matches
                    tracker.update(m.terminal, m.terms)
                    replay.append(m.terminal, m.terms)
                    if done.item():
                        break
                reason = m.names[m.reason.item()]
                record = replay.finish(reason, tracker.finish([0])[0])
                write_episode(out, record)
                results.append(
                    {"scenario": scenario.name, "metrics": record["metrics"], "end_reason": reason}
                )
                print(
                    f"{scenario.name} episode {episode}: {reason} at {m.terminal.t.item():.2f}s",
                    flush=True,
                )
        write_summary(out, results)
        build([out], out / "replay.rrd")
        print(f"Evaluation {out / 'summary.md'}", flush=True)
    finally:
        env.close()
