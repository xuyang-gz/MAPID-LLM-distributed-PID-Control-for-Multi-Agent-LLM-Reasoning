# Paper experiment coverage

This package now exposes the paper protocol as an expanded run registry rather than a few hand-written commands.

## Paper protocol encoded

- Seeds: `42`, `123`, `456`.
- Backbones: `Qwen3-8B`, `Qwen3-235B-A22B`, `DeepSeek-V3`.
- Benchmarks: `MultiAgentBench`/MAB, `MATH`, `BigCodeBench`.
- MAB scenarios: Coding, Research, Database.
- MAB baseline/method: without MAPID vs MARBLE + MAPID.
- MATH/BigCodeBench MAD plug-in baseline/method: MAD vs MAD + MAPID.
- BigCodeBench Self-Refine plug-in baseline/method: Self-Refine vs Self-Refine + MAPID.

The expanded registry is in `configs/generated/paper_run_registry.jsonl` and `configs/generated/paper_run_registry.csv`. The MAB batch manifest is in `baselines/marble/scripts/experiments/configs/paper_mab_full_matrix_manifest.yaml`.

## Data layout

- `benchmarks/multiagentbench/tasks/{coding,research,database}/*_main.jsonl`: 100 rows per MAB scenario.
- `benchmarks/math/data/`: uploaded MATH problem/solution files and parsed JSONL.
- `benchmarks/bigcodebench/data/v0.1.4`: full BigCodeBench HuggingFace `save_to_disk` cache; metadata reports 1,140 examples for split `v0.1.4`.
- `benchmarks/bigcodebench/data/subsets/`: uploaded easy-20/easy-80 JSONL subsets used for quick tests.
- `benchmarks/bigcodebench/data/tasks/bigcodebench_80`: JSONL task-format subset retained for fast Self-Refine smoke runs. The Self-Refine runner can now also load the full `save_to_disk` directory directly.

## Verification commands

```bash
python scripts/check_datasets.py
python scripts/check_paper_coverage.py
python scripts/run_paper_matrix.py --benchmark math --protocol MAD --limit 3
```

`run_paper_matrix.py` prints commands by default and only executes when `--execute` is supplied.
