import math

import torch


class EpisodeTracker:
    """Accumulate batched transitions on device. Clear only the matches that ended."""

    def __init__(self, metrics):
        self.metrics = tuple(metrics)
        self.values = {}
        self.steps = None

    def update(self, world, rewards, diagnostics=None):
        if self.steps is None:
            self.steps = torch.zeros_like(world.t, dtype=torch.long)
        for metric in self.metrics:
            self._add(metric.name, metric.reduce, metric.fn(world).float())
        for name, value in rewards.items():
            self._add("reward/" + name, "sum", value)
        for name, value in (diagnostics or {}).items():
            self._add(name, "sum", value)
        self._add("episode_length_s", "last", world.t)
        self.steps += 1

    def _add(self, name, reduction, value):
        if name not in self.values or reduction == "last":
            self.values[name] = value.clone()
            return
        old = self.values[name]
        if reduction in ("sum", "mean"):
            old.add_(value)
        elif reduction == "min":
            old.copy_(torch.where(self.steps == 0, value, torch.minimum(old, value)))
        elif reduction in ("max", "any"):
            old.copy_(torch.where(self.steps == 0, value, torch.maximum(old, value)))
        else:
            raise ValueError(f"Unknown metric reduction {reduction}")

    def finish(self, ids):
        mean = {m.name for m in self.metrics if m.reduce == "mean"}
        columns = [
            v[ids] / self.steps[ids].clamp_min(1) if k in mean else v[ids] for k, v in self.values.items()
        ]
        records = [
            {k: x if math.isfinite(x) else None for k, x in zip(self.values, row)}
            for row in torch.stack(columns, dim=1).tolist()
        ]

        for v in self.values.values():
            v[ids] = 0
        self.steps[ids] = 0
        return records
