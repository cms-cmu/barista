# `src/scripts/memory` — Memory Monitoring & Profiling Tools

Utilities for bounding, monitoring, and profiling memory usage during analysis runs.

## Tools Overview

### `memory_limited_run.sh` — Process Memory Guard

Wraps any command and kills it if RSS exceeds `--max-memory * --kill-threshold`:

```bash
src/scripts/memory/memory_limited_run.sh \
    --max-memory 4000 \
    --check-interval 5 \
    --kill-threshold 0.8 \
    --log-file memory_monitor.log \
    -- ./run_container python your_script.py --your-args
```

Options:
- `--max-memory MB` (default: `2000`)
- `--check-interval SEC` (default: `2`)
- `--kill-threshold RATIO` (default: `0.8`)
- `--log-file FILE` (default: `memory_monitor.log`)

### `memory_monitor.py` — Python Memory Monitor

Monitors a command in Python and terminates it if memory exceeds `--max-memory * --kill-threshold`:

```bash
python src/scripts/memory/memory_monitor.py \
    --max-memory 4000 \
    --check-interval 10 \
    --kill-threshold 0.9 \
    --log-file python_memory.log \
    python your_script.py --your-args
```

### `profile_memory_simple.py` — Stage-by-Stage Processor Profiler

Profiles RSS across imports, processor creation, event loading, processing, and garbage collection for a single ROOT file:

```bash
./run_container python src/scripts/memory/profile_memory_simple.py /path/to/input.root
```

### `debug_memory.py` — In-Code `MemoryMonitor`

Provides `MemoryMonitor` checkpoints for debugging awkward-array and object memory growth inside Python processors:

```python
from src.scripts.memory.debug_memory import MemoryMonitor

monitor = MemoryMonitor()
monitor.checkpoint("before_analysis")
# ... analysis code ...
monitor.checkpoint("after_analysis")
monitor.summary()
```

### `memory_test.py` — Automated `mprof` Threshold Check

Runs a Python script under `mprof`, generates a `.dat` trace and `.png` plot, and exits non-zero if peak memory exceeds `--threshold` (± `--tolerance`%):

```bash
./run_container python src/scripts/memory/memory_test.py \
    --threshold 4000 \
    --tolerance 10 \
    --output analysis_test \
    --script coffea4bees/analysis/processors/processor_HH4b.py /path/to/input.root
```

### `perf_profile.py` & `_perf_hook.py` — `perf` / Flamegraph Profiling

Runs a Python script under `perf` (via `--script`) and writes profiling output to `-o` (default `perf_profile`).

## Memory Sizing on `cmslpc`

For interactive nodes (~11 GB RAM):
- 1–2 workers at 4–8 GB each is safe.
- 3+ workers risking >9 GB total can trigger OOM kills.
- Start with `--max-memory 2000`–`4000` MB for local tests and set `workers: 1`, `condor_memory: 8GB`, `maxchunks: 1` when debugging in processor configs.
