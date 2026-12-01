import argparse
import json
from pathlib import Path

from .record import markdown


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["view", "report"])
    parser.add_argument("eval_dirs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "view":
        from .viewer import show

        show(args.eval_dirs)
    else:
        from .viewer import expand

        dirs = expand(args.eval_dirs)
        print(markdown({str(d): json.loads((d / "summary.json").read_text()) for d in dirs}), end="")


if __name__ == "__main__":
    main()
