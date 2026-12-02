from soccer_eval.scenario import FastSAC


def fast_sac():
    # FastSAC defaults (batch 8192, 8 updates per step, torch.compile) except the budget.
    return FastSAC({"num_learning_iterations": 20000})
