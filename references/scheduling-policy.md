# Scheduling Policy

## CPU Work

Use physical cores for CPU-bound work when known. Logical cores can help I/O-heavy or lightly threaded workloads, but they should not be the default for numeric kernels. The scripts set:

```bash
OMP_NUM_THREADS=<cores>
MKL_NUM_THREADS=<cores>
OPENBLAS_NUM_THREADS=<cores>
NUMEXPR_NUM_THREADS=<cores>
CUDA_VISIBLE_DEVICES=""
```

For one CPU-bound command, allocate the available physical core set. For independent task units, split CPU cores into contiguous chunks and run one unit per allocation. On Linux, `taskset` is used when available; otherwise the command runs without affinity and the JSON output includes a warning.

## GPU Work

Select GPUs with enough free memory and avoid devices at very high utilization. Isolate each allocation with:

```bash
CUDA_VISIBLE_DEVICES=<gpu-id>
```

For batchable work, create up to one allocation per suitable GPU. For distributed training that already supports multiple GPUs, prefer the user's framework launcher, such as `torchrun`, and pass visible GPUs deliberately. Do not launch multiple processes on one GPU unless the user has confirmed the per-process memory budget.

## Mixed CPU/GPU Work

Reserve CPU cores for data loading and preprocessing, but avoid starving the GPU host process. A practical default is 2-8 CPU threads per GPU allocation. For PyTorch data loaders, start with `num_workers = min(8, physical_cores // 2)` and adjust only when monitoring shows data starvation.

## I/O Work

Use modest concurrency because storage and network bandwidth saturate quickly. For downloads, archive extraction, copies, or rsync/scp, prefer a small number of parallel units over using all physical cores.

## Fallbacks

If no GPU meets the memory/utilization threshold, the plan keeps the original GPU requirement but returns CPU allocations with `fallback_resource: "CPU"`. The agent should tell the user this fallback happened before running a long command.

If memory usage is above 95%, reduce task units or ask before starting. If disk free space is close to the expected output size, stop and ask for a target path or cleanup decision.
