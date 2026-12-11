# lora/ — JEV-35B decision-head artifacts and law training data

The large weights (GGUF/HF checkpoints) are **not** committed here; what ships is the
small JSON/JSONL side of the weight-level expert route, so `tools/jev_decide.py` and the
data pipeline can be exercised and audited without a model download.

| file | what it is |
|---|---|
| `jev35b_decision_head.json` | the merged decision head of JEV-35B: verbalizer token ids, per-slot bias (`"merged": true`); the shape `tools/jev_decide.py` reads from `<model-dir>/adapter_vllm/decision_head.json` |
| `jev35b_calibration.json` | per-kind temperatures for the decision read-out (`calibration.json`) |
| `law_decisions.jsonl` | rejection-sampled law decision cases (civil / criminal / mixed / negotiate), written by `tools/law_decisions.py` |
| `law_decisions_aug.jsonl` | augmented variant of the above (paraphrased states) |
| `law_eval.jsonl` | held-out evaluation cases for the law decision expert |
| `law_hard.jsonl` | adversarial/hard subset kept for diagnostics |

Regenerate the case files with `tools/law_decisions.py` (needs a chat endpoint and the
chat gateway with the two law KBs active — see `docs/getting-started.md`). Training a
LoRA adapter and converting it to GGUF is done outside this repo with the usual llama.cpp
tooling; the resulting adapter mounts at runtime through llama-server's `/lora-adapters`.
