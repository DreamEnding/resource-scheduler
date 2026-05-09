# Command Patterns

## Detect Resources

```bash
python scripts/detect_resources.py --pretty
```

## Plan a CPU Build

```bash
python scripts/plan_resources.py \
  --description "compile a large C++ project" \
  --command "make -j" \
  --task-units 1 \
  --pretty
```

## Plan GPU Training

```bash
python scripts/plan_resources.py \
  --description "train a PyTorch model with CUDA" \
  --command "python train.py --device cuda" \
  --min-gpu-memory-mb 16000 \
  --pretty
```

## Dry-Run Before Execution

```bash
python scripts/run_with_resources.py \
  --description "run batch image inference" \
  --command "python infer.py --input images/" \
  --task-units 4 \
  --dry-run \
  --pretty
```

## Run with Timeout

```bash
python scripts/run_with_resources.py \
  --description "CPU data transform" \
  --command "python transform.py --input data.csv --output out.csv" \
  --timeout-seconds 3600 \
  --pretty
```

## Force CPU Planning

```bash
python scripts/plan_resources.py \
  --description "run training code on CPU only" \
  --command "python train.py --device cpu" \
  --hint CPU \
  --pretty
```
