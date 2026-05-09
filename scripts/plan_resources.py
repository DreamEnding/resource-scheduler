#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from resource_scheduler import (
    detect_system_resources,
    infer_requirement,
    json_dumps,
    plan_allocation,
    system_state_from_dict,
)


def _load_state(path: str):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "system_state" in payload:
        payload = payload["system_state"]
    return system_state_from_dict(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a resource allocation plan for a local task.")
    parser.add_argument("--description", required=True, help="Natural-language task description.")
    parser.add_argument("--command", default="", help="Command that will be run.")
    parser.add_argument("--hint", choices=["CPU", "GPU", "IO", "MIXED"], help="Override inferred resource type.")
    parser.add_argument("--task-units", type=int, default=1, help="Number of independent task units.")
    parser.add_argument("--min-gpu-memory-mb", type=float, default=2048.0, help="Minimum free GPU memory per task.")
    parser.add_argument("--reserve-cpu-cores", type=int, default=0, help="CPU cores to leave unused.")
    parser.add_argument("--state-json", help="Optional JSON snapshot from detect_resources.py.")
    parser.add_argument("--include-state", action="store_true", help="Include detected system state in output.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON.")
    args = parser.parse_args()

    try:
        state = _load_state(args.state_json) if args.state_json else detect_system_resources()
        requirement = infer_requirement(
            args.description,
            command=args.command,
            user_hint=args.hint,
            task_units=args.task_units,
        )
        plan = plan_allocation(
            state,
            requirement,
            task_units=args.task_units,
            min_gpu_memory_mb=args.min_gpu_memory_mb,
            reserve_cpu_cores=args.reserve_cpu_cores,
        )
        payload = {"ok": True, "requirement": requirement.to_dict(), "plan": plan.to_dict()}
        if args.include_state:
            payload["system_state"] = state.to_dict()
        print(json_dumps(payload, pretty=args.pretty))
        return 0
    except Exception as exc:
        print(json_dumps({"ok": False, "error": str(exc)}, pretty=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
