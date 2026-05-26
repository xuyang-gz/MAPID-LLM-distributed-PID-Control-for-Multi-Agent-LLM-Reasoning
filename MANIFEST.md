# Artifact Manifest

Generated final package contents:

- Canonical benchmark datasets:
  - `benchmarks/multiagentbench/`
  - `benchmarks/math/data/`
  - `benchmarks/bigcodebench/data/`
- Baseline/protocol integrations:
  - `baselines/marble/`
  - `baselines/mad/`
  - `baselines/self_refine/`
- MAPID method code:
  - `src/mapid_llm/`
  - `methods/mapid_llm/`
- Experiment registry: `configs/paper_experiments.yaml`
- PID hyperparameters: `configs/control/paper_pid.yaml`
- Reproduction scripts:
  - `scripts/run_experiment.py`
  - `scripts/run_all_paper.sh`
  - `scripts/check_datasets.py`
  - `scripts/aggregate_results.py`
  - `scripts/sanitize_check.py`
  - `scripts/smoke_test.py`
- Third-party licenses: `third_party_licenses/`

Dataset counts from local files:

- MultiAgentBench Coding: `100` examples
- MultiAgentBench Research: `100` examples
- MultiAgentBench Database: `100` examples
- MATH: `105` examples
- BigCodeBench subset: `80` examples
- BigCodeBench Self-Refine task format: `80` examples

No real API key is included. Runtime credentials are read only from environment variables or local `.env` files excluded by `.gitignore`.


## Paper coverage additions

- `configs/paper_matrix.yaml`: structured protocol matrix for seeds, backbones, benchmarks, datasets, and method variants.
- `configs/generated/paper_run_registry.jsonl`: fully expanded runnable registry for the included experiments.
- `configs/generated/paper_run_registry.csv`: spreadsheet-friendly registry.
- `baselines/marble/scripts/experiments/configs/paper_mab_full_matrix_manifest.yaml`: full MAB 54-run manifest.
- `scripts/check_paper_coverage.py`: validates seeds/backbones/data counts/registry counts.
- `scripts/run_paper_matrix.py`: prints or executes registry rows.
## Paper experiment alignment

See `docs/PAPER_EXPERIMENT_AUDIT.md` and `configs/generated/paper_run_registry.jsonl`. The current registry contains 201 rows: all main Table-1 groups expanded across 3 backbones × 3 seeds, plus Qwen3-8B Coding control analyses.
