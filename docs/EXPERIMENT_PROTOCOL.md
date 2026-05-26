# MAPID-LLM Experiment Protocol

This package merges the three uploaded code bases into one reproducible layout and adds a unified runner around the paper experiments.

## Experimental design

The package follows the paper setup:

- **MultiAgentBench**: Coding, Research, and Database scenarios; metrics are Task Score and Coordination Score; baseline is without MAPID and method is MARBLE + MAPID.
- **MATH**: collaborative mathematical reasoning; metric is final-answer accuracy; baseline is a non-MAPID multi-agent/MAD setting and method is MAPID-enabled control.
- **BigCodeBench**: coding benchmark; metric is Pass@1; baselines include MAD and Self-Refine, and the methods are MAD + MAPID and Self-Refine + MAPID.
- **Matched seeds**: 42, 123, and 456.
- **Backbones**: Qwen3-8B, Qwen3-235B-A22B, and DeepSeek-V3, with exact provider names supplied through environment variables.

## Method boundary

MAPID-LLM is implemented as an inference-time control layer. The evaluator produces measurement/reference signals, while PID updates bounded prompt-level controls. It does not train model weights, rewrite hidden states, or place API keys in code. The root package provides the shared controller in `src/mapid_llm/`; benchmark-specific integrations remain under `benchmarks/`.

## Included integrations

| Path | Purpose |
| --- | --- |
| `benchmarks/mab` | MultiAgentBench/MARBLE baseline and MAPID integration |
| `benchmarks/mad` | MAD baseline plus MAPID-controlled MATH and BigCodeBench runners |
| `benchmarks/self_refine` | Self-Refine plus PID-guided BigCodeBench runner |
| `src/mapid_llm` | Shared prompt-control PID utilities and unified command builder |
| `configs/paper_experiments.yaml` | Main experiment registry |
| `configs/control/paper_pid.yaml` | Canonical prompt-control PID hyperparameters |

## API-key handling

No real key is included. Runtime credentials must be set through environment variables such as `OPENAI_API_KEY` or `DEEPSEEK_API_KEY`. Use `.env.example` only as a template.

## Reproduction notes

The root runner prints commands unless `--execute` is passed. This avoids accidental API spend. For official tables, use benchmark-specific aggregators after runs finish, especially `benchmarks/mab/scripts/experiments/aggregate_mab_results.py` and the BigCodeBench evaluator output files.
