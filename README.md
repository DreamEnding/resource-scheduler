# Resource Scheduler

检测本地 CPU/GPU/内存/磁盘状态，推断任务资源需求，规划分配，并以资源感知的方式运行命令。适合 AI 训练、批量任务、编译构建等场景。

## 功能

- **资源探测** — 自动识别 CPU（含 NUMA）、NVIDIA/AMD GPU、内存、磁盘
- **智能推断** — 根据任务描述和命令自动判断需要 CPU、GPU 还是 I/O
- **分配规划** — 输出 CPU 亲和性、GPU 隔离、并发度、环境变量
- **安全执行** — 支持超时终止、进程树清理、JSON 日志
- **零依赖运行** — 核心功能仅依赖 Python 标准库，`psutil` 为可选增强

## 快速安装

```bash
# 克隆仓库
git clone https://github.com/DreamEnding/resource-scheduler.git
cd resource-scheduler

# 可选：安装 psutil 以获得更精确的资源数据
pip install psutil

# 自检
python scripts/selftest.py
```

## 快速开始

### 1. 查看机器状态

```bash
python scripts/detect_resources.py --pretty
```

### 2. 为任务生成资源规划

```bash
python scripts/plan_resources.py \
  --description "train a PyTorch model" \
  --command "python train.py" \
  --pretty
```

### 3. 一键运行（探测 + 规划 + 执行）

```bash
python scripts/run_with_resources.py \
  --description "compile project" \
  --command "make -j" \
  --timeout-seconds 3600 \
  --pretty
```

### 4. 清理卡死进程

```bash
python scripts/cleanup_processes.py <PID> --pretty
```

## 脚本说明

| 脚本 | 作用 |
|------|------|
| `detect_resources.py` | 探测并输出当前系统资源 JSON |
| `plan_resources.py` | 根据任务描述推断需求并生成分配方案 |
| `run_with_resources.py` | 探测 → 规划 → 准备环境变量/亲和性 → 运行命令 |
| `cleanup_processes.py` | 终止指定 PID 的进程树或进程组 |
| `selftest.py` | 不依赖外部测试框架的运行时自检 |
| `resource_scheduler.py` | 核心库（可被其他脚本 import） |

## 测试

```bash
# 内置自检
python scripts/selftest.py

# pytest（如有安装）
pytest tests/
```

## 项目结构

```
resource-scheduler/
├── scripts/                # 可执行脚本
│   ├── resource_scheduler.py   # 核心库
│   ├── detect_resources.py
│   ├── plan_resources.py
│   ├── run_with_resources.py
│   ├── cleanup_processes.py
│   └── selftest.py
├── tests/                  # 测试用例
├── references/             # 调度策略与参考文档
├── SKILL.md                # Claude Code Skill 定义
└── README.md
```

## 系统要求

- Python 3.8+
- Linux / Windows / macOS
- NVIDIA GPU 需安装 `nvidia-smi`；AMD GPU 需安装 `rocm-smi`
