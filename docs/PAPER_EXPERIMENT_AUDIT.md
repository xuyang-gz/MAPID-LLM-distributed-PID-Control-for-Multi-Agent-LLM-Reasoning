# Paper experiment alignment audit

This package is aligned to the MAPID-LLM paper experiment section and appendix.

## Paper-level requirements covered

- Benchmarks: MultiAgentBench, MATH, BigCodeBench.
- Backbones: Qwen3-8B, Qwen3-235B-A22B, DeepSeek-V3.
- Seeds: 42, 123, 456.
- MultiAgentBench scenarios: Coding, Research, Database; metrics: Task Score and Coordination Score.
- MATH metric: final answer accuracy.
- BigCodeBench metric: Pass@1.
- Main comparisons:
- without MAPID vs MARBLE + MAPID on MultiAgentBench.
  - w/o MAPID multi-agent vs Full MAPID on MATH and BigCodeBench.
  - MAD vs MAD + MAPID on MATH and BigCodeBench.
  - Self-Refine vs Self-Refine + MAPID on MATH and BigCodeBench.
- Control analyses on Qwen3-8B Coding subset:
  - PID ablation: full PID, P only, D only, P+I, P+D, I+D without P.
  - GOOD / neutral / BAD directional control.
  - Fusion coefficient sweep: alpha = 0.2, 0.4, 0.6, 0.8.

## Registry expansion

The expanded paper registry is stored in:

- `configs/generated/paper_run_registry.jsonl`
- `configs/generated/paper_run_registry.csv`
- `configs/generated/paper_registry_summary.json`

Expected row counts:

| Benchmark | Protocol | Rows |
|---|---:|---:|
| MultiAgentBench | MARBLE | 54 |
| MATH | Full-MAPID | 18 |
| BigCodeBench | Full-MAPID | 18 |
| MATH | MAD | 18 |
| BigCodeBench | MAD | 18 |
| MATH | Self-Refine | 18 |
| BigCodeBench | Self-Refine | 18 |
| MultiAgentBench | MARBLE-Control | 39 |

Total registry rows: 201.

## PID insertion status

`src/mapid_llm/pid.py` implements the paper PID loop: fused control-space error, anti-windup integral memory, derivative difference, saturated increment, and projection back to the feasible prompt-control box.

MAB/MARBLE uses the closest distributed form: per-agent control state, neighbor control summaries, evaluator-derived references, and prompt directive injection before generation.

MAD and Self-Refine are treated as plug-in inference-time protocols. Their MAPID variants add PID-regulated prompt directives without changing model parameters, logits, hidden states, or benchmark evaluators.

## Repairs made in this version

- Added explicit Full-MAPID runner for MATH and BigCodeBench rather than relying only on MAD rows.
- Added Self-Refine MATH runner because the uploaded Self-Refine package did not include a ready MATH Self-Refine runner.
- Added Qwen3-8B Coding control-analysis manifest covering ablations, GOOD/BAD, and alpha sweep.
- Changed MAB control dimensions from generic actuator names to paper-specific runtime subsets, while preserving compatibility through actuator aliases.
- Strengthened `scripts/check_paper_coverage.py` so it fails if any paper-level group, seed, backbone, dataset, or control-analysis variant is missing.

## Validation commands

```bash
python scripts/check_datasets.py
python scripts/check_paper_coverage.py
PYTHONPATH=src python scripts/smoke_test.py
pytest -q
python scripts/sanitize_check.py . --forbidden "<personal-id>" --forbidden "<personal-name>"
```

The package does not include API keys. Full benchmark reproduction requires the user to set model endpoint credentials and model-name environment variables.
