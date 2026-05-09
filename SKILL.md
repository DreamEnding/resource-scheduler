---
name: resource-scheduler
description: Inspect local CPU, GPU, memory, disk, and load state; infer resource needs; plan CPU/GPU/IO allocation; run heavy local commands with resource-aware environment variables, CPU affinity, GPU isolation, timeout cleanup, and JSON logs. Use when Codex needs to schedule compute-heavy local work, batch jobs, model training/inference, compilation, data processing, video/image processing, or cleanup of stuck resource-consuming processes.
---

# Resource Scheduler

Use this skill to make local command execution resource-aware instead of guessing CPU/GPU usage. Prefer the bundled scripts for detection, planning, execution, and cleanup because they are deterministic and emit JSON.

## Workflow

1. Confirm the user has provided a command or a clear task. If the command is destructive, privileged, or irreversible, ask before running it.
2. Detect the machine state:

   ```bash
   python scripts/detect_resources.py --pretty
   ```

3. Infer and plan before executing. Include `--task-units` when the task has independent files, parameter sets, shards, or jobs:

   ```bash
   python scripts/plan_resources.py \
     --description "train a PyTorch model" \
     --command "python train.py" \
     --task-units 1 \
     --pretty
   ```

4. Review the plan. If it chose GPU but no suitable GPU exists, either accept CPU fallback or ask the user whether to wait, reduce memory use, or run CPU-only.
5. Run with an explicit timeout for long jobs:

   ```bash
   python scripts/run_with_resources.py \
     --description "compile project" \
     --command "make -j" \
     --timeout-seconds 3600 \
     --pretty
   ```

6. If a process must be cleaned up, terminate its tree/process group by PID:

   ```bash
   python scripts/cleanup_processes.py <pid> --pretty
   ```

## Decision Rules

- For ambiguous tasks, infer from both description and command. Ask only when GPU dependency, task count, or memory budget would materially change the plan.
- Use CPU planning for compilation, numeric processing without GPU signals, and generic parallel work.
- Use GPU planning for CUDA, PyTorch, TensorFlow, JAX, TorchRun, DeepSpeed, image/video GPU inference, and explicit GPU hints.
- Use I/O planning for downloads, rsync/scp, archive extraction, bulk copies, and compression-heavy pipelines.
- Do not blindly split a single monolithic simulation or training run. Set thread/GPU environment variables unless the task exposes independent units.

## References

- Read `references/scheduling-policy.md` when choosing task units, CPU/GPU allocation, NUMA behavior, or fallback policy.
- Read `references/monitoring-and-failures.md` when running long jobs, handling OOM/timeouts, or cleaning up stuck processes.
- Read `references/command-patterns.md` for concrete command examples.

## Script Summary

- `scripts/detect_resources.py`: emits a JSON `system_state`.
- `scripts/plan_resources.py`: emits inferred requirements and allocation plan.
- `scripts/run_with_resources.py`: detects, plans, prepares, and runs one command.
- `scripts/cleanup_processes.py`: terminates a process tree or process group.
- `scripts/selftest.py`: validates the scripts without external test tools.
