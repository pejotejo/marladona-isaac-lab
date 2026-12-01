from collections import defaultdict
from functools import lru_cache
from random import Random

import torch
from rsl_marl.algorithms.fast_sac.config import FastSACConfig
from rsl_marl.algorithms.fast_sac.fast_sac import Actor, CNNActor
from rsl_marl.algorithms.fast_sac.fast_sac_utils import EmpiricalNormalization

from ..behaviors import command_actions
from ..scenario import IDLE, LEARNER, Bot, Checkpoint, OneOf, Scripted, SelfPlay
from ..spawn import uniform


def load_actor(path, env):
    data = torch.load(path, map_location="cpu", weights_only=True)
    cfg = FastSACConfig(**data["args"])
    indices = env.actor_obs_indices
    actor_cls = CNNActor if cfg.use_cnn_encoder else Actor
    actor = actor_cls(
        indices,
        [k for k in cfg.actor_obs_keys if k != cfg.encoder_obs_key],
        env.num_actions,
        env.num_envs,
        cfg.actor_hidden_dim,
        cfg.log_std_max,
        cfg.log_std_min,
        cfg.use_tanh,
        cfg.use_layer_norm,
        device=env.device,
        encoder_obs_key=cfg.encoder_obs_key,
        encoder_obs_shape=cfg.encoder_obs_shape,
    )
    actor.load_state_dict(data["actor_state_dict"])
    actor.eval()
    normalizer = None
    if cfg.obs_normalization:
        normalizer = EmpiricalNormalization(
            shape=sum(indices[k]["size"] for k in cfg.actor_obs_keys), device=env.device
        )
        normalizer.load_state_dict(data["obs_normalizer_state"])
        normalizer.eval()

    @torch.no_grad()
    def policy(obs):
        if normalizer is not None:
            obs = normalizer(obs, update=False)
        return actor(obs)[0].float()

    return policy


class Controllers:
    def __init__(self, env, seed, checkpoints=None, partners=(), evaluated=None):
        self.env = env
        self.rng = Random(seed)
        self.checkpoints = checkpoints
        self.evaluated = evaluated
        self.partner_dirs = []
        self.partner_files = []
        for path in partners:
            if path.is_dir():
                self.partner_dirs.append(path.resolve() / "checkpoints")
            elif path.is_file() and path.suffix == ".pt":
                self.partner_files.append(path.resolve())
            else:
                raise ValueError(f"Expected a partner run directory or .pt file at {path}")
        self.partners = []
        self.recent = []
        self.checked = -250
        self.assignments = {}
        self.groups = None
        self.params = {}
        self.actor = lru_cache(maxsize=32)(lambda path: load_actor(path, env))

    def choose(self, control):
        if isinstance(control, OneOf):
            return self.choose(self.rng.choices(control.controls, control.weights)[0])
        if isinstance(control, SelfPlay):
            if self.evaluated:
                return Checkpoint(self.evaluated)
            step = self.env.unwrapped.common_step_counter
            if step - self.checked >= 250:
                current = self.checkpoints.glob("model_*.pt") if self.checkpoints else ()
                self.recent = sorted(current, key=lambda p: int(p.stem.split("_")[-1]), reverse=True)
                self.partners = [sorted(d.glob("*.pt"), reverse=True) for d in self.partner_dirs]
                self.checked = step
            # Latest `pool` per run keeps the actor cache from thrashing.
            runs = [self.recent, *self.partners]
            choices = list(dict.fromkeys([*self.partner_files, *(p for run in runs for p in run[:control.pool])]))
            return Checkpoint(self.rng.choice(choices)) if choices else self.choose(control.fallback)
        return control

    def sample(self, ids, scenario):
        slots = self.env.unwrapped.env_data.num_agents_per_team
        env_ids = ids.tolist()
        for team, roster in enumerate((scenario.own, scenario.opp)):
            for index in range(slots):
                control = roster[index].control if index < len(roster) else IDLE
                if control == LEARNER:
                    continue
                draws = defaultdict(list)
                for i in env_ids:
                    chosen = self.choose(control)
                    self.assignments[i, team, index] = chosen
                    if isinstance(chosen, Scripted):
                        draws[chosen].append(i)
                for script, selected in draws.items():
                    key = (team, index, script)
                    if key not in self.params:
                        self.params[key] = {
                            k: torch.empty(self.env.num_envs, device=ids.device) if isinstance(v, tuple) else v
                            for k, v in script.params.items()
                        }
                    for k, v in script.params.items():
                        if isinstance(v, tuple):
                            param = self.params[key][k]
                            param[selected] = uniform(v, param[selected])
        self.groups = None

    def __call__(self, obs, actions):
        slots = self.env.unwrapped.env_data.num_agents_per_team
        limits = self.env.unwrapped.cfg.soccer_game.agents.cmd_speed_limit
        if self.groups is None:
            groups = defaultdict(list)
            for (env_id, team, index), control in self.assignments.items():
                # Checkpoint actors and bots consume team-relative observations directly.
                key = (team, index, control) if isinstance(control, Scripted) else (None, None, control)
                groups[key].append(env_id * (2 * slots) + team * slots + index)
            self.groups = {k: torch.tensor(v, device=actions.device) for k, v in groups.items()}
        for (team, index, control), actor_ids in self.groups.items():
            if control == IDLE:
                actions[actor_ids] = 0
            elif isinstance(control, Bot):
                actions[actor_ids] = self.env.bot_policy.act(
                    obs["bots"], actions, actor_ids, configs=[control.role] * slots
                )
            elif isinstance(control, Checkpoint):
                inputs = torch.cat((obs["policy"][actor_ids], obs["neighbor"][actor_ids]), 1)
                actions[actor_ids] = self.actor(control.path)(inputs)
            else:
                ids = actor_ids // (2 * slots)
                world = self.env.matches.previous.select(ids)
                if team:
                    world = world.mirrored()
                params = self.params[team, index, control]
                command = control.fn(world, index, **{
                    k: v[ids] if isinstance(v, torch.Tensor) else v for k, v in params.items()
                })
                actions[actor_ids] = command_actions(command, world, index, limits)
