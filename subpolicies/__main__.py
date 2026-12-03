import argparse
from importlib import import_module
from pathlib import Path

LOGS = Path(__file__).resolve().parents[1] / "wks_logs" / "subpolicies"


def positive(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return count


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--num_envs", type=positive)
    train.add_argument("--iterations", type=positive)
    train.add_argument("--tag", default="")
    train.add_argument("--partners", nargs="+", type=Path, default=[])
    evaluate = commands.add_parser("eval")
    evaluate.add_argument("--run", required=True, type=Path)
    evaluate.add_argument("--checkpoint")
    evaluate.add_argument("--episodes", type=positive, default=20)
    evaluate.add_argument("--force", action="store_true", help="replace this evaluation directory")
    for command in (train, evaluate):
        command.add_argument("policy")
        command.add_argument("--seed", type=int, default=7)
        command.add_argument("--device", default="cuda:0")
    view = commands.add_parser("view")
    view.add_argument("dirs", nargs="*", type=Path, default=[LOGS],
                      help="evaluation, run or any parent directories (default: all subpolicy runs)")
    args = parser.parse_args()
    if args.command == "view":
        from soccer_eval.viewer import show

        show(args.dirs)
        return
    if not args.policy.isidentifier():
        parser.error("Policy must be a Python module name")
    if args.command == "train" and ("/" in args.tag or "\\" in args.tag):
        parser.error("Tag must fit in a directory name")
    policy = import_module("subpolicies." + args.policy).POLICY
    from soccer_eval.isaaclab.launch import run

    run(policy, args)


if __name__ == "__main__":
    main()
