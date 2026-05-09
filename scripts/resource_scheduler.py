from __future__ import annotations

import csv
import json
import os
import platform as platform_module
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional


def _optional_psutil():
    try:
        import psutil  # type: ignore

        return psutil
    except Exception:
        return None


@dataclass
class NumaNode:
    id: int
    cpu_ids: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CPUInfo:
    physical_cores: int
    logical_cores: int
    current_usage_percent: float
    per_cpu_usage_percent: list[float]
    load_average: list[float]
    numa_nodes: list[NumaNode]
    model: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GPUInfo:
    id: str
    vendor: str
    name: str
    memory_total_mb: Optional[float]
    memory_free_mb: Optional[float]
    utilization_percent: Optional[float]
    temperature_c: Optional[float]
    compute_mode: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryInfo:
    total_gb: float
    available_gb: float
    used_percent: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiskInfo:
    mountpoint: str
    total_gb: float
    free_gb: float
    used_percent: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SystemState:
    cpu: CPUInfo
    gpus: list[GPUInfo]
    memory: MemoryInfo
    disks: list[DiskInfo]
    platform: str
    timestamp: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResourceRequirement:
    primary_resource: str
    estimated_cpu_cores: int
    estimated_gpu_count: int
    estimated_memory_gb: Optional[float]
    estimated_disk_gb: Optional[float]
    parallel_mode: str
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResourceAllocation:
    cpu_cores: list[int]
    gpu_ids: list[str]
    env_vars: dict[str, str]
    concurrency: int
    command_prefix: list[str]
    reason: str
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResourcePlan:
    requirement: ResourceRequirement
    allocations: list[ResourceAllocation]
    fallback_resource: Optional[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreparedCommand:
    command: str
    env_updates: dict[str, str]
    used_taskset: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunResult:
    command: str
    returncode: Optional[int]
    stdout: str
    stderr: str
    timed_out: bool
    duration_seconds: float
    env_updates: dict[str, str]
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ok"] = self.ok
        return data


def parse_cpu_list(value: str) -> list[int]:
    """Parse Linux CPU list syntax such as '0-3,8,10-11'."""
    cpus: list[int] = []
    value = value.strip()
    if not value:
        return cpus
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"Invalid CPU range: {part}")
            cpus.extend(range(start, end + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def _gb(value: float) -> float:
    return round(value / (1024**3), 3)


def _float_or_none(value: str) -> Optional[float]:
    cleaned = re.sub(r"[^0-9.+-]", "", value.strip())
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _read_first_existing(paths: Iterable[Path]) -> Optional[str]:
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if text:
            return text
    return None


def _detect_cpu_model() -> Optional[str]:
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    processor = platform_module.processor()
    return processor or None


def _detect_numa_nodes(logical_cores: int) -> list[NumaNode]:
    nodes: list[NumaNode] = []
    node_root = Path("/sys/devices/system/node")
    if node_root.exists():
        for node_dir in sorted(node_root.glob("node[0-9]*")):
            match = re.fullmatch(r"node(\d+)", node_dir.name)
            if not match:
                continue
            cpulist = _read_first_existing([node_dir / "cpulist"])
            if cpulist:
                try:
                    nodes.append(NumaNode(id=int(match.group(1)), cpu_ids=parse_cpu_list(cpulist)))
                except ValueError:
                    continue
    if not nodes:
        nodes.append(NumaNode(id=0, cpu_ids=list(range(max(1, logical_cores)))))
    return nodes


def detect_cpu(sample_seconds: float = 0.2) -> CPUInfo:
    psutil = _optional_psutil()
    logical = os.cpu_count() or 1
    physical = logical
    current_usage = 0.0
    per_cpu_usage = [0.0] * logical

    if psutil is not None:
        try:
            physical = psutil.cpu_count(logical=False) or logical
            logical = psutil.cpu_count(logical=True) or logical
            current_usage = float(psutil.cpu_percent(interval=sample_seconds))
            per_cpu_usage = [float(value) for value in psutil.cpu_percent(interval=0.0, percpu=True)]
        except Exception:
            physical = min(physical, logical)

    try:
        load_average = [float(value) for value in os.getloadavg()]
    except (AttributeError, OSError):
        load_average = []

    return CPUInfo(
        physical_cores=max(1, int(physical)),
        logical_cores=max(1, int(logical)),
        current_usage_percent=current_usage,
        per_cpu_usage_percent=per_cpu_usage,
        load_average=load_average,
        numa_nodes=_detect_numa_nodes(logical),
        model=_detect_cpu_model(),
    )


def _run_probe(command: list[str], timeout: float = 3.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _detect_nvidia_gpus() -> list[GPUInfo]:
    if shutil.which("nvidia-smi") is None:
        return []
    query = (
        "index,name,memory.total,memory.free,utilization.gpu,temperature.gpu,"
        "compute_mode"
    )
    try:
        result = _run_probe(
            [
                "nvidia-smi",
                f"--query-gpu={query}",
                "--format=csv,noheader,nounits",
            ]
        )
    except Exception:
        return []
    if result.returncode != 0 or not result.stdout.strip():
        return []

    gpus: list[GPUInfo] = []
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) < 6:
            continue
        index, name, total, free, util, temp, *rest = [item.strip() for item in row]
        gpus.append(
            GPUInfo(
                id=index,
                vendor="nvidia",
                name=name,
                memory_total_mb=_float_or_none(total),
                memory_free_mb=_float_or_none(free),
                utilization_percent=_float_or_none(util),
                temperature_c=_float_or_none(temp),
                compute_mode=rest[0] if rest else None,
            )
        )
    return gpus


def _detect_rocm_gpus() -> list[GPUInfo]:
    if shutil.which("rocm-smi") is None:
        return []
    try:
        result = _run_probe(["rocm-smi", "--showproductname", "--showuse", "--showtemp", "--json"])
    except Exception:
        return []
    if result.returncode != 0 or not result.stdout.strip():
        return []
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        return []

    gpus: list[GPUInfo] = []
    if isinstance(payload, dict):
        for key, value in sorted(payload.items()):
            if not isinstance(value, dict):
                continue
            match = re.search(r"(\d+)", key)
            gpu_id = match.group(1) if match else key
            name = str(value.get("Card series") or value.get("GPU ID") or f"AMD GPU {gpu_id}")
            use = _float_or_none(str(value.get("GPU use (%)", "")))
            temp = _float_or_none(str(value.get("Temperature (Sensor edge) (C)", "")))
            gpus.append(
                GPUInfo(
                    id=str(gpu_id),
                    vendor="amd",
                    name=name,
                    memory_total_mb=None,
                    memory_free_mb=None,
                    utilization_percent=use,
                    temperature_c=temp,
                )
            )
    return gpus


def detect_gpus() -> list[GPUInfo]:
    nvidia = _detect_nvidia_gpus()
    if nvidia:
        return nvidia
    return _detect_rocm_gpus()


def _memory_from_proc() -> Optional[MemoryInfo]:
    if not sys.platform.startswith("linux"):
        return None
    values: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            key, raw_value = line.split(":", 1)
            number = _float_or_none(raw_value)
            if number is not None:
                values[key] = number * 1024
    except (OSError, ValueError):
        return None
    total = values.get("MemTotal")
    available = values.get("MemAvailable") or values.get("MemFree")
    if not total or available is None:
        return None
    used_percent = 0.0 if total == 0 else round((1.0 - available / total) * 100.0, 2)
    return MemoryInfo(total_gb=_gb(total), available_gb=_gb(available), used_percent=used_percent)


def detect_memory() -> MemoryInfo:
    psutil = _optional_psutil()
    if psutil is not None:
        try:
            mem = psutil.virtual_memory()
            return MemoryInfo(
                total_gb=_gb(float(mem.total)),
                available_gb=_gb(float(mem.available)),
                used_percent=float(mem.percent),
            )
        except Exception:
            pass
    proc_memory = _memory_from_proc()
    if proc_memory is not None:
        return proc_memory
    total = 0
    if hasattr(os, "sysconf"):
        try:
            total = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        except (OSError, ValueError):
            total = 0
    total_gb = _gb(float(total)) if total else 0.0
    return MemoryInfo(total_gb=total_gb, available_gb=total_gb, used_percent=0.0)


def detect_disks() -> list[DiskInfo]:
    disks: list[DiskInfo] = []
    psutil = _optional_psutil()
    mountpoints: list[str] = []
    if psutil is not None:
        try:
            for partition in psutil.disk_partitions(all=False):
                mountpoints.append(partition.mountpoint)
        except Exception:
            mountpoints = []
    if not mountpoints:
        mountpoints = ["/" if os.name != "nt" else os.path.abspath(os.sep)]

    for mountpoint in sorted(set(mountpoints)):
        try:
            usage = shutil.disk_usage(mountpoint)
        except OSError:
            continue
        used_percent = 0.0 if usage.total == 0 else round((usage.used / usage.total) * 100.0, 2)
        disks.append(
            DiskInfo(
                mountpoint=mountpoint,
                total_gb=_gb(float(usage.total)),
                free_gb=_gb(float(usage.free)),
                used_percent=used_percent,
            )
        )
    return disks


def detect_system_resources(sample_seconds: float = 0.2) -> SystemState:
    warnings: list[str] = []
    cpu = detect_cpu(sample_seconds=sample_seconds)
    gpus = detect_gpus()
    memory = detect_memory()
    disks = detect_disks()

    if not gpus:
        warnings.append("No GPU detected by nvidia-smi or rocm-smi.")
    if memory.available_gb and memory.used_percent >= 95.0:
        warnings.append("Memory usage is above 95%; prefer lower concurrency.")

    return SystemState(
        cpu=cpu,
        gpus=gpus,
        memory=memory,
        disks=disks,
        platform=sys.platform,
        timestamp=datetime.now(timezone.utc).isoformat(),
        warnings=warnings,
    )


GPU_KEYWORDS = {
    "cuda",
    "gpu",
    "nvidia",
    "torch",
    "pytorch",
    "tensorflow",
    "jax",
    "xla",
    "torchrun",
    "deepspeed",
    "accelerate",
    "cudnn",
    "train.py",
    "--gpus",
}

CPU_KEYWORDS = {
    "cpu",
    "multiprocessing",
    "joblib",
    "make -j",
    "xargs -p",
    "xargs -P",
    "parallel",
    "openmp",
    "mkl",
    "openblas",
    "numpy",
    "scipy",
    "compile",
    "build",
}

IO_KEYWORDS = {
    "download",
    "upload",
    "wget",
    "curl",
    "rsync",
    "scp",
    "tar",
    "gzip",
    "gunzip",
    "zip",
    "unzip",
    "copy",
    "cp ",
    "mv ",
}

EXPLICIT_CPU_PATTERNS = [
    re.compile(r"--device(?:=|\s+)cpu\b"),
    re.compile(r"\bdevice\s*=\s*['\"]?cpu['\"]?"),
    re.compile(r"\bcuda_visible_devices\s*=\s*(?:['\"]{2}|-1|none)\b"),
]


def _keyword_hits(text: str, keywords: set[str]) -> list[str]:
    hits: list[str] = []
    for keyword in sorted(keywords):
        if keyword in text:
            hits.append(keyword)
    return hits


def infer_requirement(
    task_description: str,
    command: str = "",
    user_hint: Optional[str] = None,
    task_units: int = 1,
) -> ResourceRequirement:
    text = " ".join(part for part in [task_description, command, user_hint or ""] if part).lower()
    reasons: list[str] = []

    if user_hint:
        hint = user_hint.strip().upper()
        if hint in {"CPU", "GPU", "IO", "MIXED"}:
            reasons.append(f"user hint requested {hint}")
            primary = hint
        else:
            primary = ""
    else:
        primary = ""

    gpu_hits = _keyword_hits(text, GPU_KEYWORDS)
    cpu_hits = _keyword_hits(text, CPU_KEYWORDS)
    io_hits = _keyword_hits(text, IO_KEYWORDS)
    explicit_cpu = any(pattern.search(text) for pattern in EXPLICIT_CPU_PATTERNS)

    if not primary:
        if explicit_cpu:
            primary = "CPU"
            reasons.append("explicit CPU device requested")
        elif gpu_hits:
            primary = "GPU"
            reasons.append("GPU keywords: " + ", ".join(gpu_hits[:5]))
        elif io_hits and not cpu_hits:
            primary = "IO"
            reasons.append("I/O keywords: " + ", ".join(io_hits[:5]))
        else:
            primary = "CPU"
            if cpu_hits:
                reasons.append("CPU keywords: " + ", ".join(cpu_hits[:5]))
            else:
                reasons.append("defaulted to CPU because no GPU/I/O signal was found")

    if primary == "GPU":
        parallel_mode = "gpu_single_or_data_parallel"
        estimated_gpu_count = max(1, min(task_units, 8))
        estimated_cpu_cores = 2
    elif primary == "IO":
        parallel_mode = "io_parallel"
        estimated_gpu_count = 0
        estimated_cpu_cores = max(2, min(task_units or 2, 8))
    else:
        parallel_mode = "cpu_parallel"
        estimated_gpu_count = 0
        estimated_cpu_cores = max(1, task_units)

    return ResourceRequirement(
        primary_resource=primary,
        estimated_cpu_cores=estimated_cpu_cores,
        estimated_gpu_count=estimated_gpu_count,
        estimated_memory_gb=None,
        estimated_disk_gb=None,
        parallel_mode=parallel_mode,
        reasons=reasons,
    )


def _contiguous_chunks(cpu_ids: list[int], count: int) -> list[list[int]]:
    if count <= 0:
        return []
    count = min(count, len(cpu_ids))
    base = max(1, len(cpu_ids) // count)
    chunks: list[list[int]] = []
    cursor = 0
    for index in range(count):
        remaining = len(cpu_ids) - cursor
        remaining_groups = count - index
        size = max(1, remaining // remaining_groups) if remaining_groups else remaining
        if index < count - 1:
            size = min(size, base)
        chunk = cpu_ids[cursor : cursor + size]
        if chunk:
            chunks.append(chunk)
        cursor += size
    return chunks


def _thread_env(thread_count: int, include_cuda_empty: bool = True) -> dict[str, str]:
    thread_text = str(max(1, int(thread_count)))
    env = {
        "OMP_NUM_THREADS": thread_text,
        "MKL_NUM_THREADS": thread_text,
        "OPENBLAS_NUM_THREADS": thread_text,
        "NUMEXPR_NUM_THREADS": thread_text,
    }
    if include_cuda_empty:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _cpu_ids_for_planning(state: SystemState) -> list[int]:
    logical = max(1, state.cpu.logical_cores)
    physical = max(1, min(state.cpu.physical_cores or logical, logical))
    first_node = state.cpu.numa_nodes[0].cpu_ids if state.cpu.numa_nodes else list(range(logical))
    usable_from_node = [cpu for cpu in first_node if 0 <= cpu < logical]
    if len(usable_from_node) >= physical:
        return usable_from_node[:physical]
    return list(range(physical))


def _plan_cpu_allocations(
    state: SystemState,
    task_units: int,
    reason: str,
    reserve_cpu_cores: int,
    io_mode: bool = False,
) -> list[ResourceAllocation]:
    cpu_ids = _cpu_ids_for_planning(state)
    if reserve_cpu_cores > 0 and len(cpu_ids) > reserve_cpu_cores:
        cpu_ids = cpu_ids[: max(1, len(cpu_ids) - reserve_cpu_cores)]

    if io_mode:
        allocation_count = max(1, min(task_units, max(2, min(len(cpu_ids), 8))))
    else:
        allocation_count = max(1, min(task_units, len(cpu_ids)))
    chunks = _contiguous_chunks(cpu_ids, allocation_count)
    allocations: list[ResourceAllocation] = []
    for chunk in chunks:
        allocations.append(
            ResourceAllocation(
                cpu_cores=chunk,
                gpu_ids=[],
                env_vars=_thread_env(len(chunk), include_cuda_empty=True),
                concurrency=1,
                command_prefix=[],
                reason=reason,
                warnings=[],
            )
        )
    return allocations


def _suitable_gpus(state: SystemState, min_gpu_memory_mb: float) -> list[GPUInfo]:
    suitable: list[GPUInfo] = []
    for gpu in state.gpus:
        if gpu.memory_free_mb is not None and gpu.memory_free_mb < min_gpu_memory_mb:
            continue
        if gpu.utilization_percent is not None and gpu.utilization_percent >= 95.0:
            continue
        suitable.append(gpu)
    return suitable


def plan_allocation(
    state: SystemState,
    requirement: ResourceRequirement,
    task_units: int = 1,
    min_gpu_memory_mb: float = 2048.0,
    reserve_cpu_cores: int = 0,
) -> ResourcePlan:
    task_units = max(1, int(task_units))
    warnings = list(state.warnings)
    primary = requirement.primary_resource.upper()

    if primary == "GPU":
        suitable = _suitable_gpus(state, min_gpu_memory_mb=min_gpu_memory_mb)
        if not suitable:
            warning = "No suitable GPU found; falling back to CPU allocation."
            warnings.append(warning)
            allocations = _plan_cpu_allocations(
                state,
                task_units=task_units,
                reason="CPU fallback for GPU requirement",
                reserve_cpu_cores=reserve_cpu_cores,
            )
            for allocation in allocations:
                allocation.warnings.append(warning)
            return ResourcePlan(
                requirement=requirement,
                allocations=allocations,
                fallback_resource="CPU",
                warnings=warnings,
            )

        requested_gpu_count = max(1, requirement.estimated_gpu_count)
        if task_units > 1:
            requested_gpu_count = max(requested_gpu_count, task_units)
        allocation_count = min(task_units, len(suitable), requested_gpu_count)
        cpu_ids = _cpu_ids_for_planning(state)
        if reserve_cpu_cores > 0 and len(cpu_ids) > reserve_cpu_cores:
            cpu_ids = cpu_ids[: max(1, len(cpu_ids) - reserve_cpu_cores)]
        cpu_chunks = _contiguous_chunks(cpu_ids, allocation_count)
        allocations = []
        for index, gpu in enumerate(suitable[:allocation_count]):
            cpu_chunk = cpu_chunks[index] if index < len(cpu_chunks) else []
            thread_count = max(1, min(len(cpu_chunk) or 1, 8))
            env = _thread_env(thread_count, include_cuda_empty=False)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu.id)
            allocations.append(
                ResourceAllocation(
                    cpu_cores=cpu_chunk,
                    gpu_ids=[str(gpu.id)],
                    env_vars=env,
                    concurrency=1,
                    command_prefix=[],
                    reason=f"GPU allocation for {gpu.vendor} device {gpu.id}",
                    warnings=[],
                )
            )
        return ResourcePlan(requirement=requirement, allocations=allocations, fallback_resource=None, warnings=warnings)

    if primary == "IO":
        allocations = _plan_cpu_allocations(
            state,
            task_units=task_units,
            reason="I/O-oriented CPU allocation",
            reserve_cpu_cores=reserve_cpu_cores,
            io_mode=True,
        )
        return ResourcePlan(requirement=requirement, allocations=allocations, fallback_resource=None, warnings=warnings)

    allocations = _plan_cpu_allocations(
        state,
        task_units=task_units,
        reason="CPU allocation",
        reserve_cpu_cores=reserve_cpu_cores,
    )
    return ResourcePlan(requirement=requirement, allocations=allocations, fallback_resource=None, warnings=warnings)


def prepare_command(
    command: str,
    allocation: ResourceAllocation,
    use_taskset: bool = True,
) -> PreparedCommand:
    warnings = list(allocation.warnings)
    prepared = command
    used_taskset = False

    if allocation.cpu_cores and use_taskset:
        if sys.platform.startswith("linux") and shutil.which("taskset") is not None:
            cpu_list = ",".join(str(cpu) for cpu in allocation.cpu_cores)
            prepared = f"taskset -c {cpu_list} {command}"
            used_taskset = True
        else:
            warnings.append("taskset is unavailable; running without CPU affinity.")

    return PreparedCommand(
        command=prepared,
        env_updates=dict(allocation.env_vars),
        used_taskset=used_taskset,
        warnings=warnings,
    )


def _terminate_process_group(process: subprocess.Popen[str], grace_seconds: float = 5.0) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except ProcessLookupError:
        return
    process.wait(timeout=grace_seconds)


def run_command(
    command: str,
    allocation: ResourceAllocation,
    timeout_seconds: Optional[float] = None,
    use_taskset: bool = True,
) -> RunResult:
    prepared = prepare_command(command, allocation, use_taskset=use_taskset)
    env = os.environ.copy()
    env.update(prepared.env_updates)
    start = time.monotonic()
    preexec_fn = os.setsid if os.name != "nt" else None
    process = subprocess.Popen(
        prepared.command,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        preexec_fn=preexec_fn,
    )
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_group(process)
        stdout, stderr = process.communicate()

    duration = round(time.monotonic() - start, 3)
    return RunResult(
        command=prepared.command,
        returncode=process.returncode,
        stdout=stdout or "",
        stderr=stderr or "",
        timed_out=timed_out,
        duration_seconds=duration,
        env_updates=prepared.env_updates,
        warnings=prepared.warnings,
    )


def cleanup_process(pid: int, grace_seconds: float = 5.0) -> dict[str, Any]:
    if pid <= 0:
        raise ValueError("pid must be positive")

    psutil = _optional_psutil()
    if psutil is not None:
        try:
            process = psutil.Process(pid)
            children = process.children(recursive=True)
            targets = children + [process]
            for target in targets:
                try:
                    target.terminate()
                except psutil.NoSuchProcess:
                    pass
            gone, alive = psutil.wait_procs(targets, timeout=grace_seconds)
            for target in alive:
                try:
                    target.kill()
                except psutil.NoSuchProcess:
                    pass
            return {
                "pid": pid,
                "terminated": [proc.pid for proc in gone],
                "killed": [proc.pid for proc in alive],
                "used_psutil": True,
            }
        except psutil.NoSuchProcess:
            return {"pid": pid, "terminated": [], "killed": [], "used_psutil": True, "already_exited": True}

    if os.name == "nt":
        raise RuntimeError("cleanup without psutil is not supported on Windows")
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return {"pid": pid, "terminated": [], "killed": [], "used_psutil": False, "already_exited": True}
    time.sleep(grace_seconds)
    try:
        os.killpg(pid, signal.SIGKILL)
        killed = [pid]
    except ProcessLookupError:
        killed = []
    return {"pid": pid, "terminated": [pid], "killed": killed, "used_psutil": False}


def system_state_from_dict(data: dict[str, Any]) -> SystemState:
    cpu_data = data["cpu"]
    return SystemState(
        cpu=CPUInfo(
            physical_cores=int(cpu_data.get("physical_cores") or 1),
            logical_cores=int(cpu_data.get("logical_cores") or 1),
            current_usage_percent=float(cpu_data.get("current_usage_percent") or 0.0),
            per_cpu_usage_percent=[float(value) for value in cpu_data.get("per_cpu_usage_percent", [])],
            load_average=[float(value) for value in cpu_data.get("load_average", [])],
            numa_nodes=[
                NumaNode(id=int(node.get("id", 0)), cpu_ids=[int(cpu) for cpu in node.get("cpu_ids", [])])
                for node in cpu_data.get("numa_nodes", [])
            ],
            model=cpu_data.get("model"),
        ),
        gpus=[
            GPUInfo(
                id=str(gpu.get("id")),
                vendor=str(gpu.get("vendor") or "unknown"),
                name=str(gpu.get("name") or "unknown"),
                memory_total_mb=gpu.get("memory_total_mb"),
                memory_free_mb=gpu.get("memory_free_mb"),
                utilization_percent=gpu.get("utilization_percent"),
                temperature_c=gpu.get("temperature_c"),
                compute_mode=gpu.get("compute_mode"),
            )
            for gpu in data.get("gpus", [])
        ],
        memory=MemoryInfo(
            total_gb=float(data.get("memory", {}).get("total_gb") or 0.0),
            available_gb=float(data.get("memory", {}).get("available_gb") or 0.0),
            used_percent=float(data.get("memory", {}).get("used_percent") or 0.0),
        ),
        disks=[
            DiskInfo(
                mountpoint=str(disk.get("mountpoint") or ""),
                total_gb=float(disk.get("total_gb") or 0.0),
                free_gb=float(disk.get("free_gb") or 0.0),
                used_percent=float(disk.get("used_percent") or 0.0),
            )
            for disk in data.get("disks", [])
        ],
        platform=str(data.get("platform") or sys.platform),
        timestamp=str(data.get("timestamp") or datetime.now(timezone.utc).isoformat()),
        warnings=[str(warning) for warning in data.get("warnings", [])],
    )


def json_dumps(data: Any, pretty: bool = False) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2 if pretty else None, sort_keys=pretty)
