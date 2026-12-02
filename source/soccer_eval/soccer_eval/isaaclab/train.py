import json
import subprocess
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from importlib import import_module
from pathlib import Path
from shutil import copytree, ignore_patterns
from statistics import fmean

from isaaclab_marl.config import WKS_LOGS_DIR
from rsl_marl.algorithms.fast_sac.config import FastSACConfig
from rsl_marl.algorithms.fast_sac.fast_sac_agent import FastSACAgent

from ..metrics import DEFAULT_METRICS
from ..tracker import EpisodeTracker
from .env import ScenarioEnv


def episode_means(rows):
    if not rows:
        return {}
    means = {}
    for key in rows[0]:
        values = [row[key] for row in rows if row[key] is not None]
        means[key] = fmean(values) if values else None
    return means


class TrainingEnv(ScenarioEnv):
    def __init__(self, policy, count, seed, device, run, cfg, partners):
        super().__init__(policy, policy.train.stages, count, seed, device, run / "checkpoints", partners)
        self.entered = 0
        self.tracker = EpisodeTracker((*DEFAULT_METRICS, *policy.metrics))
        self.episodes = defaultdict(list)
        self.log_path = run / "train_log.jsonl"
        self.cfg = cfg

    def step(self, actions):
        m = self.matches
        scenario_ids = m.ids.clone()
        result = super().step(actions)
        self.tracker.update(m.terminal, m.terms, m.diagnostics)
        ids = result[2].nonzero().flatten()
        if len(ids):
            for sid, row in zip(scenario_ids[ids].tolist(), self.tracker.finish(ids)):
                self.episodes[m.scenarios[sid].name].append(row)
        iteration = self.unwrapped.common_step_counter
        stage = m.stages[m.stage]
        log = iteration % self.cfg.logging_interval == 0 or iteration == self.cfg.num_learning_iterations
        rows = [r for group in self.episodes.values() for r in group] if log else []
        means_all = episode_means(rows) if stage.until else {}
        previous = m.stage
        if m.stage + 1 < len(m.stages) and stage.finished(iteration, self.entered, means_all):
            m.stage += 1
            self.entered = iteration
        if log or previous != m.stage:
            entry = {
                "iteration": iteration,
                "stage": m.stage,
                "previous_stage": previous,
                "completed_episodes": len(rows),
                "means": {k: episode_means(v) for k, v in self.episodes.items()} if log else {},
            }
            with self.log_path.open("a") as out:
                out.write(json.dumps(entry, allow_nan=False) + "\n")
            if log:
                self.episodes.clear()
        return result


def train(policy, args):
    options = dict(policy.algorithm.overrides)
    if args.iterations is not None:
        options["num_learning_iterations"] = args.iterations
    cfg = FastSACConfig(**options)
    count = args.num_envs or policy.num_envs
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ("_" + args.tag if args.tag else "")
    run = Path(WKS_LOGS_DIR) / "subpolicies" / policy.name / name
    run.mkdir(parents=True, exist_ok=False)
    print(f"Training run {run}", flush=True)
    package = Path(import_module("subpolicies." + args.policy).__file__).parent
    copytree(package, run / "policy_src", ignore=ignore_patterns("__pycache__", "*.pyc"))
    spec = {
        "policy": policy.name,
        "algorithm": asdict(cfg),
        "seed": args.seed,
        "num_envs": count,
        "team_size": policy.team_size,
        "partners": [str(path.resolve()) for path in args.partners],
        "device": args.device,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=package, text=True).strip(),
        "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=package)),
    }
    (run / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    env = TrainingEnv(policy, count, args.seed, args.device, run, cfg, args.partners)
    try:
        agent = FastSACAgent(env, cfg, env.device, str(run / "checkpoints"))
        agent.setup()
        agent.learn()
        print(f"Saved {run / 'checkpoints'}", flush=True)
    finally:
        env.close()
