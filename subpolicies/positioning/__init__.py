from soccer_eval.scenario import PolicySpec

from subpolicies.common import fast_sac

from .rewards import REWARD
from .scenarios import EVAL, TRAIN

POLICY = PolicySpec(name="positioning", algorithm=fast_sac(), reward=REWARD, train=TRAIN, eval=EVAL)
