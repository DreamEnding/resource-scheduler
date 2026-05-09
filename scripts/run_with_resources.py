#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys

from resource_scheduler import (
    detect_system_resources,
    infer_requirement,
    json_dumps,
    plan_allocation,
    prepare_command,
    run_command,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one command with a resource-aware allocation.")
    parser.add_argument("--description", required=True, help="Natural-language task description.")
    parser.add_argument("--command", required=True, help="Shell command to run.")
    parser.add_argument("--hint", choices=["CPU", "GPU", "IO", "MIXED"], help="Override inferred resource type.")
    parser.add_argument("--task-units", type=int, default=1, help="Number of independent task units for planning.")
    parser.add_argument("--allocation-index", type=int, default=0, help="Which planned allocation to use.")
    parser.add_argument("--timeout-seconds", type=float, default=None, help="Terminate command after this many seconds.")
    parser.add_argument("--min-gpu-memory-mb", type=float, default=2048.0, help="Minimum free GPU memory per task.")
    parser.add_argument("--reserve-cpu-cores", type=int, default=0, help="CPU cores to leave unused.")
    parser.add_argument("--no-taskset", action="store_true", help="Do not use taskset even when available.")
    parser.add_argument("--dry-run", action="store_true", help="Only print the prepared command and allocation.")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON.")
    args = parser.parse_args()

    try:
        state = detect_system_resources()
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
        if not plan.allocations:
            raise RuntimeError("No resource allocation was produced.")
        if args.allocation_index < 0 or args.allocation_index >= len(plan.allocations):
            raise IndexError(f"allocation index {args.allocation_index} is out of range")
        allocation = plan.allocations[args.allocation_index]

        if args.dry_run:
            prepared = prepare_command(args.command, allocation, use_taskset=not args.no_taskset)
            print(
                json_dumps(
                    {
                        "ok": True,
                        "dry_run": True,
                        "plan": plan.to_dict(),
                        "allocation": allocation.to_dict(),
                        "prepared_command": prepared.to_dict(),
                    },
                    pretty=args.pretty,
                )
            )
            return 0

        result = run_command(
            args.command,
            allocation,
            timeout_seconds=args.timeout_seconds,
            use_taskset=not args.no_taskset,
        )
        print(
            json_dumps(
                {
                    "ok": result.ok,
                    "plan": plan.to_dict(),
                    "allocation": allocation.to_dict(),
                    "run": result.to_dict(),
                },
                pretty=args.pretty,
            )
        )
        return 0 if result.ok else 1
    except Exception as exc:
        print(json_dumps({"ok": False, "error": str(exc)}, pretty=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
