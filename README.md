# MAPID-LLM Final Experimental Code Package

This is the fused, anonymized experiment package for the MAPID-LLM paper. It merges the uploaded MultiAgentBench/MARBLE, MAPID-MAD, and MAPID-Self-Refine code bases into a benchmark/baseline/method layout, adds a single experiment registry, and includes the benchmark data available in the uploaded packages.

## Layout

```text
benchmarks/
  multiagentbench/      # MAB benchmark data/tasks: coding, research, database
  math/                 # MATH benchmark data from MAPID-MAD
  bigcodebench/         # BigCodeBench subset, HF shard metadata, Self-Refine task-format data
  DATASET_MANIFEST.md

baselines/
  marble/               # MARBLE / MultiAgentBench protocol code
  mad/                  # MAD baseline/protocol code
  self_refine/          # Self-Refine baseline/protocol code

methods/
  mapid_llm/            # MAPID-LLM method implementation copy
src/mapid_llm/          # Importable shared MAPID-LLM package used by scripts
experiments/            # Convenience wrappers for paper experiment groups
configs/                # Paper experiment registry and PID hyperparameters
scripts/                # Unified runner, dataset check, smoke test, aggregation, sanitization
```

## Included benchmark data

- **MultiAgentBench / MAB**: `benchmarks/multiagentbench/tasks/` with Coding, Research, and Database JSONL task files; MAB metadata maps are in `benchmarks/multiagentbench/data/`.
- **MATH**: `benchmarks/math/data/math_dataset.jsonl` with `105` examples, plus `problems.txt` and `solutions.txt`.
- **BigCodeBench**: `benchmarks/bigcodebench/data/subsets/full_easy80_v0.1.4.jsonl` with `80` examples, the uploaded `v0.1.4` Arrow shard/metadata, and Self-Refine task-format data at `benchmarks/bigcodebench/data/tasks/bigcodebench_80/bigcodebench_80.jsonl`.

Baseline repos also keep compatibility copies under `baselines/*/data` because the upstream runners use relative dataset paths.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create runtime credentials locally only:

```bash
cp .env.example .env
# edit .env locally, or export keys in the shell; do not commit real keys
```

Check included datasets:

```bash
python scripts/check_datasets.py
```

List experiments:

```bash
python scripts/run_experiment.py --list
```

Print a command without running it:

```bash
python scripts/run_experiment.py mad_math_mapid
```

Run a supported dry-run smoke check with no API calls:

```bash
python scripts/smoke_test.py
```

Run an experiment for real by adding `--execute` after setting API keys:

```bash
python scripts/run_experiment.py mad_math_mapid --execute
```

## Main paper experiments

The registry defines the following run ids:

- `mab_deepseek_main`
- `mad_math_baseline`
- `mad_math_mapid`
- `mad_bigcode_baseline`
- `mad_bigcode_mapid`
- `self_refine_bigcode_baseline`
- `self_refine_bigcode_mapid`

To print all commands:

```bash
bash scripts/run_all_paper.sh
```

To execute all commands:

```bash
EXECUTE=1 bash scripts/run_all_paper.sh
```

## Security/anonymization check

Run:

```bash
python scripts/sanitize_check.py .
```

You can additionally scan for literals that must not appear:

```bash
python scripts/sanitize_check.py . --forbidden "literal-that-must-not-appear"
```

No real API key is included. Runtime credentials are read only from environment variables or local `.env` files excluded by `.gitignore`.


## Paper matrix coverage update

The package includes an expanded paper run registry for the three-seed, three-backbone protocol. The registry is stored at:

- `configs/generated/paper_run_registry.jsonl`
- `configs/generated/paper_run_registry.csv`
- `configs/generated/paper_registry_summary.json`

Validate coverage with:

```bash
python scripts/check_datasets.py
python scripts/check_paper_coverage.py
```

Print commands from the expanded registry with:

```bash
python scripts/run_paper_matrix.py --benchmark math --protocol MAD --limit 5
python scripts/run_paper_matrix.py --benchmark bigcodebench --protocol Self-Refine --backbone deepseek --seed 42
```

`run_paper_matrix.py` only prints commands unless `--execute` is supplied.
## Paper experiment alignment

See `docs/PAPER_EXPERIMENT_AUDIT.md` and `configs/generated/paper_run_registry.jsonl`. The current registry contains 201 rows: all main Table-1 groups expanded across 3 backbones × 3 seeds, plus Qwen3-8B Coding control analyses.
