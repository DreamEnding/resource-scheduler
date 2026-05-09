#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys

from resource_scheduler import detect_system_resources, json_dumps


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect local CPU, GPU, memory, and disk resources.")
    parser.add_argument("--sample-seconds", type=float, default=0.2, help="CPU sampling interval.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON.")
    args = parser.parse_args()

    try:
        state = detect_system_resources(sample_seconds=args.sample_seconds)
        print(json_dumps({"ok": True, "system_state": state.to_dict()}, pretty=args.pretty))
        return 0
    except Exception as exc:
        print(json_dumps({"ok": False, "error": str(exc)}, pretty=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
