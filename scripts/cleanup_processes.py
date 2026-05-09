#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys

from resource_scheduler import cleanup_process, json_dumps


def main() -> int:
    parser = argparse.ArgumentParser(description="Terminate a process tree or process group by PID.")
    parser.add_argument("pid", type=int, help="Root process PID or process group leader PID.")
    parser.add_argument("--grace-seconds", type=float, default=5.0, help="Seconds to wait before force kill.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON.")
    args = parser.parse_args()

    try:
        result = cleanup_process(args.pid, grace_seconds=args.grace_seconds)
        print(json_dumps({"ok": True, "cleanup": result}, pretty=args.pretty))
        return 0
    except Exception as exc:
        print(json_dumps({"ok": False, "error": str(exc)}, pretty=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
