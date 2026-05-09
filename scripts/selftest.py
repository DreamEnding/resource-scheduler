#!/usr/bin/env python3
from __future__ import annotations

import shlex
import sys

from resource_scheduler import (
    infer_requirement,
    json_dumps,
    parse_cpu_list,
    plan_allocation,
    run_command,
    system_state_from_dict,
)


def _fake_state():
    return system_state_from_dict(
        {
            "cpu": {
                "physical_cores": 2,
                "logical_cores": 4,
                "current_usage_percent": 5.0,
                "per_cpu_usage_percent": [5.0, 5.0, 5.0, 5.0],
                "load_average": [0.1, 0.1, 0.1],
                "numa_nodes": [{"id": 0, "cpu_ids": [0, 1, 2, 3]}],
                "model": "selftest",
            },
            "gpus": [],
            "memory": {"total_gb": 8, "available_gb": 6, "used_percent": 25},
            "disks": [{"mountpoint": "/", "total_gb": 100, "free_gb": 50, "used_percent": 50}],
            "platform": sys.platform,
            "timestamp": "2026-05-09T00:00:00+00:00",
            "warnings": [],
        }
    )


def main() -> int:
    checks: list[str] = []
    if parse_cpu_list("0-1,3") != [0, 1, 3]:
        raise AssertionError("CPU list parser failed")
    checks.append("parse_cpu_list")

    requirement = infer_requirement("run cuda training", command="python train.py")
    plan = plan_allocation(_fake_state(), requirement, task_units=1)
    if plan.fallback_resource != "CPU":
        raise AssertionError("GPU fallback planning failed")
    checks.append("gpu_fallback_plan")

    allocation = plan.allocations[0]
    command = f"{shlex.quote(sys.executable)} -c \"print('resource-scheduler-selftest')\""
    result = run_command(command, allocation, timeout_seconds=10, use_taskset=False)
    if not result.ok or "resource-scheduler-selftest" not in result.stdout:
        raise AssertionError("resource-aware command run failed")
    checks.append("run_command")

    print(json_dumps({"ok": True, "checks": checks, "run": result.to_dict()}, pretty=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
