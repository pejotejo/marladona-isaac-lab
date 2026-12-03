from shutil import rmtree
from time import perf_counter

from ..metrics import DEFAULT_METRICS
from ..record import Replay, cpu_snapshot, write_episode, write_summary
from ..scenario import Stage
from ..signals import EVENTS
from ..tracker import EpisodeTracker
from ..viewer import build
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
    env = ScenarioEnv(policy, stages, args.episodes, args.seed, args.device, evaluated=path)
    try:
        actor = env.other_actions.actor(path)
        weights = dict(policy.reward.weights)
        results = []
        started = perf_counter()
        matches = env.matches
        for j, scenario in enumerate(policy.eval):
            matches.stage = j
            env.unwrapped.seed(args.seed)
            obs = env.reset()
            world = cpu_snapshot(snapshot(env.unwrapped))
            active = {
                k: Replay(policy.name, path.stem, scenario, k, args.seed, weights, world, k)
                for k in range(args.episodes)
            }
            tracker = EpisodeTracker((*DEFAULT_METRICS, *policy.metrics))
            while active:
                obs, _, done, _ = env.step(actor(obs))
                world = cpu_snapshot(matches.terminal)
                terms = {name: values.cpu() for name, values in matches.terms.items()}
                events = {name: fn(world) for name, fn in EVENTS.items()}
                diagnostics = {name: values.cpu() for name, values in matches.diagnostics.items()}
                trace = {name: values.cpu() for name, values in matches.trace.items()}
                tracker.update(matches.terminal, matches.terms, matches.diagnostics)
                for replay in active.values():
                    replay.append(world, terms, events, diagnostics, trace)
                finished = [k for k, ended in enumerate(done.tolist()) if ended and k in active]
                if not finished:
                    continue
                reasons = matches.reason[finished].tolist()
                for k, code, metrics in zip(finished, reasons, tracker.finish(finished)):
                    reason = matches.names[code]
                    record = active.pop(k).finish(reason, metrics)
                    write_episode(out, record)
                    results.append({"scenario": scenario.name, "metrics": record["metrics"], "end_reason": reason})
                    print(f"{scenario.name} episode {k}: {reason} at {world.t[k]:.2f}s", flush=True)
        print(f"Rollout {perf_counter() - started:.3f}s", flush=True)
        write_summary(out, results)
        build([out], out / "replay.rrd")
        print(f"Evaluation {out / 'summary.md'}", flush=True)
    finally:
        env.close()
