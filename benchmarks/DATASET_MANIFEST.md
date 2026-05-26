# Dataset manifest

## MultiAgentBench / MAB

- `benchmarks/multiagentbench/tasks/coding/coding_main.jsonl`: 100 Coding tasks.
- `benchmarks/multiagentbench/tasks/research/research_main.jsonl`: 100 Research tasks.
- `benchmarks/multiagentbench/tasks/database/database_main.jsonl`: 100 Database tasks.
- `benchmarks/multiagentbench/data/`: metadata maps used by MAB/MARBLE.

## MATH

- `benchmarks/math/data/problems.txt` and `benchmarks/math/data/solutions.txt`: uploaded MATH problem/solution source files.
- `benchmarks/math/data/math_dataset.jsonl`: parsed MATH JSONL used by the MAD runner.

## BigCodeBench

- `benchmarks/bigcodebench/data/v0.1.4/`: full HuggingFace `save_to_disk` cache. `dataset_info.json` reports 1,140 examples for split `v0.1.4`.
- `benchmarks/bigcodebench/data/subsets/full_easy80_v0.1.4.jsonl`: uploaded 80-task JSONL subset for fast reproduction/debugging.
- `benchmarks/bigcodebench/data/tasks/bigcodebench_80/bigcodebench_80.jsonl`: Self-Refine-compatible JSONL subset retained for smoke tests. The patched Self-Refine runner also accepts the full `v0.1.4` dataset directory.

Run `python scripts/check_datasets.py` and `python scripts/check_paper_coverage.py` to verify counts and registry coverage.
