from __future__ import annotations

import sys

from .cli import main as unified_main


def main(argv: list[str] | None = None) -> int:
    """Run the unified pipeline with the headland solver explicitly pinned."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--mode" in arguments:
        index = arguments.index("--mode")
        if index + 1 >= len(arguments) or arguments[index + 1] != "headland":
            print("错误：bay-headland 固定使用 --mode headland", file=sys.stderr)
            return 2
    else:
        arguments.extend(("--mode", "headland"))
    return unified_main(arguments)


if __name__ == "__main__":
    raise SystemExit(main())
