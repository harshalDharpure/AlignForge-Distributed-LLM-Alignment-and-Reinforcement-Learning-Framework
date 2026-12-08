# AlignForge

AlignForge is an early research prototype, not a completed LLM alignment platform. It provides executable preference validation, family-level partitioning, stable reward and DPO objectives, GAE, and a one-step contextual bandit with reward-model, DPO, and on-policy PPO optimization. The bandit has two fixed candidate responses; it is not a language model, has no token generation, and cannot demonstrate language-model alignment.

## Run

Requires Python 3.10 or newer. The toy workflow has no third-party dependencies.

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests -v
python -m alignforge.cli prepare configs/toy.jsonl --output artifacts/data.json
python -m alignforge.cli experiment artifacts/data.json --output artifacts/run.json --seed 42
python -m alignforge.cli evaluate artifacts/run.json --split test
```

Alternatively install with `python -m pip install -e .` and use `alignforge`. Input is UTF-8 JSONL with nonempty `prompt`, `chosen`, `rejected`, and `family` strings. Assign related prompts to the same family before splitting; exact prompt cross-split collisions are rejected. Source SHA-256 and seed are recorded. A family identifier is not proof of absence of semantic contamination. Audit reports exact duplicate and reverse-label counts and character-length difference; it does not deduplicate or resolve conflicts. Provenance fields are retained but not validated.

The experiment trains on the training partition and prints validation metrics; the separate evaluate command reads the saved checkpoint and defaults to test. The checkpoint is a JSON record of weights and data, not a resumable optimizer state. Do not tune on test metrics. `configs/toy.jsonl` is synthetic and intentionally includes answer labels in response text. Its results are a smoke test, not evidence of correctness, generalization, or safety. PPO optimizes the learned reward and is not independently evaluated for quality. See [implementation status](reports/STATUS.md) and [math](docs/MATH.md).

## Experimental transformer workflows

Install the optional ML dependencies in a suitable environment, for example `python -m pip install -e ".[ml,test]"`. Prepare JSON data with the command above, then run:

```powershell
python -m alignforge.hf_cli reward --data artifacts/data.json --model YOUR_HF_MODEL_OR_LOCAL_PATH --output artifacts/hf-reward
python -m alignforge.hf_cli dpo --data artifacts/data.json --model YOUR_HF_CAUSAL_MODEL_OR_LOCAL_PATH --output artifacts/hf-dpo
```

The model and tokenizer must be locally accessible or downloadable with applicable licenses. The reward workflow pools the final non-padding hidden state. DPO uses a frozen copy of the initial causal policy and response-only token log probabilities. Both run validation after each epoch and save weights, optimizer state, tokenizer, and metrics. Loading the saved state for inference or resumption is not yet implemented. These early workflows do not include adapter training, scalable backends, caching, or token-level PPO. The toy input is intentionally unsuitable for measuring model quality.
