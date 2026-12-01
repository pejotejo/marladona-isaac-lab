import torch
from rsl_marl.algorithms.fast_sac.config import FastSACConfig
from rsl_marl.algorithms.fast_sac.fast_sac import Actor, CNNActor
from rsl_marl.algorithms.fast_sac.fast_sac_utils import EmpiricalNormalization

from ..behaviors import command_actions
from ..scenario import IDLE, LEARNER, Bot, Checkpoint


def load_actor(path, env):
    data = torch.load(path, map_location=env.device, weights_only=True)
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
    def __init__(self, env):
        self.env = env
        self.actors = {}

    def __call__(self, obs, actions):
        matches = self.env.matches
        slots = self.env.unwrapped.env_data.num_agents_per_team
        limits = self.env.unwrapped.cfg.soccer_game.agents.cmd_speed_limit
        for j, scenario in enumerate(matches.scenarios):
            ids = (matches.ids == j).nonzero().flatten()
            if not len(ids):
                continue
            own = matches.previous.select(ids)
            for team, roster in enumerate((scenario.own, scenario.opp)):
                world = own.mirrored() if team else own
                for index in range(slots):
                    control = roster[index].control if index < len(roster) else IDLE
                    actor_ids = ids * (2 * slots) + team * slots + index
                    if control == LEARNER:
                        continue
                    if control == IDLE:
                        actions[actor_ids] = 0
                    elif isinstance(control, Bot):
                        actions[actor_ids] = self.env.bot_policy.act(
                            obs["bots"], actions, actor_ids, configs=[control.role] * slots
                        )
                    elif isinstance(control, Checkpoint):
                        if control.path not in self.actors:
                            self.actors[control.path] = load_actor(control.path, self.env)
                        inputs = torch.cat((obs["policy"][actor_ids], obs["neighbor"][actor_ids]), 1)
                        actions[actor_ids] = self.actors[control.path](inputs)
                    else:
                        params = matches.script_params[j, team, index]
                        command = control.fn(
                            world,
                            index,
                            **{k: v[ids] if isinstance(v, torch.Tensor) else v for k, v in params.items()},
                        )
                        actions[actor_ids] = command_actions(command, world, index, limits)
