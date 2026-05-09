# Monitoring and Failure Handling

## Before Running

Use `plan_resources.py` first for heavy work. For risky commands, run `run_with_resources.py --dry-run` and inspect the prepared command, environment variables, and warnings.

Prefer explicit timeouts:

```bash
python scripts/run_with_resources.py \
  --description "heavy CPU processing" \
  --command "python process.py" \
  --timeout-seconds 7200 \
  --pretty
```

## During Execution

`run_with_resources.py` captures stdout, stderr, return code, duration, timeout status, environment updates, and warnings as JSON. It starts a process group on POSIX systems so timeout cleanup can terminate children.

For long interactive monitoring outside the script, use system tools appropriate to the host:

```bash
top
free -h
df -h
nvidia-smi
rocm-smi
```

## Failure Classes

- OOM, CUDA OOM, or allocator failure: reduce task units, reduce batch size, increase `--min-gpu-memory-mb`, or use CPU fallback.
- GPU unavailable: rerun planning, select a lower-memory task, wait, or force `--hint CPU`.
- Timeout: inspect partial stdout/stderr, increase timeout only if progress is visible.
- Low GPU utilization: check data loading, disk/network bottlenecks, and CPU preprocessing.
- High memory pressure: lower concurrency before retrying.

## Cleanup

Use cleanup only for PIDs you intend to terminate:

```bash
python scripts/cleanup_processes.py <pid> --grace-seconds 5 --pretty
```

The cleanup script uses `psutil` when installed to terminate child processes recursively. Without `psutil`, POSIX cleanup targets a process group.

## Retry Policy

Retry resource failures at most three times. Change exactly one resource parameter per retry, such as task units, GPU memory threshold, batch size, or timeout. Do not repeat the same failing run unchanged.
