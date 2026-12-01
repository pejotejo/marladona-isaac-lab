from soccer_eval.scenario import FastSAC


def fast_sac():
    return FastSAC(
        {
            "num_learning_iterations": 20000,
            "compile": False,
            "batch_size": 1024,
            "num_updates": 2,
            "learning_starts": 1,
        }
    )
