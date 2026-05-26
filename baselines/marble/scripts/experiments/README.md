## Experiment Utilities

This folder contains a small experiment harness for running multiple MARBLE
configurations and aggregating their outputs into a CSV file.

### Files

- `run_batch.py`: run a manifest of experiments through `marble/main.py`
- `summarize_results.py`: summarize JSONL outputs into a flat CSV
- `aggregate_mab_results.py`: aggregate MAB main results into Task Score,
  Coordination Score, scenario summary, per-seed tables, and optional DOCX
- `analyze_pid_trace.py`: analyze PID telemetry for convergence and consensus proxies
- `configs/coding_baseline.yaml`: coding baseline without PID
- `configs/coding_pid.yaml`: centralized PID-enabled coding run
- `configs/coding_decentralized_pid.yaml`: decentralized reference-sync PID run
- `configs/coding_experiment_manifest.yaml`: example batch manifest
- `configs/coding_ablation_manifest.yaml`: example PID ablation manifest
- `configs/database_baseline.yaml`: database baseline without PID
- `configs/database_pid.yaml`: centralized PID-enabled database run
- `configs/database_decentralized_pid.yaml`: decentralized reference-sync database run
- `configs/database_experiment_manifest.yaml`: database batch manifest
- `configs/research_experiment_manifest.yaml`: research batch manifest
- `configs/mab_deepseek_main_manifest.yaml`: DeepSeek-only MAB main experiment
  manifest covering Coding / Research / Database, baseline / MAPID-LLM, and
  seeds 42 / 123 / 456

### Example

```bash
python scripts/experiments/run_batch.py ^
  --manifest scripts/experiments/configs/coding_experiment_manifest.yaml ^
  --batch_name coding_compare
```

This will create:

- result/experiments/coding_compare/configs/
- result/experiments/coding_compare/outputs/
- result/experiments/coding_compare/logs/
- result/experiments/coding_compare/summary.csv

Database experiments use the same harness:

```bash
python scripts/experiments/run_batch.py ^
  --manifest scripts/experiments/configs/database_experiment_manifest.yaml ^
  --batch_name database_compare
```

If PID is enabled for a run, the batch script will also create:

- per-run `*_pid_round_metrics.csv`
- per-run `*_pid_analysis.json`

DeepSeek-only MAB main experiment:

```bash
python scripts/experiments/run_batch.py ^
  --manifest scripts/experiments/configs/mab_deepseek_main_manifest.yaml ^
  --batch_name mab_deepseek_main
```

Aggregate the final paper tables:

```bash
python scripts/experiments/aggregate_mab_results.py ^
  --summary_csv result/experiments/mab_deepseek_main/summary.csv ^
  --output_dir result/experiments/mab_deepseek_main/tables ^
  --output_docx result/experiments/mab_deepseek_main/mab_main_tables.docx
```
