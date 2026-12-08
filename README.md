# AlignForge

![AlignForge banner: preference learning, made visible](docs/assets/alignforge-banner.svg)

**A hands-on guide to preference learning and alignment algorithms.**

[![Tests](https://github.com/harshalDharpure/AlignForge-Distributed-LLM-Alignment-and-Reinforcement-Learning-Framework/actions/workflows/tests.yml/badge.svg)](https://github.com/harshalDharpure/AlignForge-Distributed-LLM-Alignment-and-Reinforcement-Learning-Framework/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Status](https://img.shields.io/badge/status-research%20prototype-f59e0b)
![Scope](https://img.shields.io/badge/scope-educational-6d28d9)

[Get started](#run-the-toy-workflow) | [Architecture](#architecture-and-data-flow) | [Algorithms](#how-the-algorithms-work) | [Interview guide](docs/INTERVIEW_GUIDE.md) | [Implementation status](reports/STATUS.md)

**AlignForge is an educational alignment research prototype** for studying how preference data, reward models, Direct Preference Optimization (DPO), and Proximal Policy Optimization (PPO) fit together. It contains a working toy alignment workflow and experimental Hugging Face transformer reward and DPO workflows.

> **Status:** This is not yet a complete distributed LLM alignment framework. Token-level language-model PPO, distributed training, independent safety evaluation, and checkpoint resumption are not implemented. See [implementation status](reports/STATUS.md). The repository name describes the broader goal, not the current capabilities.

## What problem does it explore?

A language model trained to predict text is not automatically trained to follow a user's preferences. Alignment methods use additional feedback to change model behavior. A common pipeline starts with a pretrained or supervised fine-tuned (SFT) model, collects examples where one response is preferred over another, and uses those examples either to train a reward model for reinforcement learning or directly optimize the policy with DPO.

AlignForge makes the mathematics and data flow inspectable on a small scale. It is intended for learning, experimentation, and building toward a more complete research platform—not for deploying an aligned model or claiming that an AI system is safe.

## What actually works?

| Component | Status | Current implementation | Evidence and limits |
| --- | --- | --- | --- |
| Preference preparation | **Implemented** | JSONL validation, exact-duplicate and reverse-label audit, family-level split, source hash | Exact checks cannot identify semantic duplicates or guarantee clean data. |
| Toy reward model | **Implemented** | Linear reward trained with the Bradley–Terry pairwise loss | Uses hand-designed text features, not a transformer. |
| Toy DPO | **Implemented** | Offline preference optimization against a uniform reference policy | A two-action bandit, not language generation. |
| Toy PPO | **Implemented** | Online one-step contextual bandit with sampled actions, learned reward, reference KL penalty, clipping and a scalar value baseline | No token-level trajectories, multi-step critic, or distributed rollouts. |
| Transformer reward | **Experimental** | Transformer backbone plus scalar head on the last non-padding token | Tiny randomly initialized GPT-2 smoke test; not validated on real datasets. |
| Transformer DPO | **Experimental** | Response-only log probabilities, frozen initial reference, validation, gradient clipping and saved state | Full-model experimental training; no adapter path, cache, or resume interface. |
| Tests | **Implemented** | Numerical, masking, data, toy training and offline tiny-model integration tests | 13 passed in the documented local environment; no external-framework equivalence test. |

**Not implemented:** language-model PPO, GRPO and other advanced methods, Ray/vLLM/FSDP/DeepSpeed integrations, distributed coordination, robust independent evaluation, reference caching, model export and training resumption. Do not present these as completed work. The intended full lifecycle and experiments remain future work.

## Architecture and data flow

```mermaid
flowchart TD
    A["Preference JSONL<br/>prompt | chosen | rejected | family"] --> B["Validate + audit<br/>duplicates | contradictions | length"]
    B --> C["Split by prompt family<br/>record source hash"]
    C --> TR["Training split"]
    C --> VA["Validation split"]
    C --> TE["Test split"]
    TR --> T["Toy workflows<br/>reward | DPO | one-step PPO"]
    TR --> H["Experimental transformer workflows<br/>reward | DPO"]
    VA --> T
    VA --> H
    T --> J["Toy JSON checkpoint + metrics"]
    H --> S["Model and optimizer state + metrics"]
    J --> E["Toy held-out evaluation"]
    TE --> E
    classDef data fill:#e0f2fe,stroke:#0284c7,color:#082f49;
    classDef train fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef output fill:#dcfce7,stroke:#16a34a,color:#052e16;
    class A,B,C,TR,VA,TE data;
    class T,H train;
    class J,S,E output;
```

**How to read it:** blue nodes prepare and partition data; purple nodes train models; green nodes represent saved outputs and toy evaluation. The transformer path does not currently provide a test-evaluation or checkpoint-restoration command.

The toy PPO policy selects between two supplied candidate responses. Its reward comes from the toy reward model; it does not generate text. The transformer DPO and reward workflows are separate from the toy PPO workflow. The latter is **not** a transformer PPO pipeline.

### Repository map

| Path | Purpose |
| --- | --- |
| `src/alignforge/data.py` | Validate preferences, audit simple issues, split families, and save JSON. |
| `src/alignforge/math.py` | Stable scalar objectives, PPO clipping, GAE, and softmax. |
| `src/alignforge/toy.py` | Feature-based reward model, DPO and one-step PPO. |
| `src/alignforge/hf_training.py` | Experimental PyTorch/Transformers reward and DPO training. |
| `src/alignforge/cli.py`, `hf_cli.py` | Toy and transformer command-line entry points. |
| `configs/toy.jsonl` | Synthetic input for smoke testing only. |
| `tests/` | Unit and offline tiny-model integration tests. |
| `docs/MATH.md` | Short mathematical reference. |
| `docs/INTERVIEW_GUIDE.md` | Detailed walkthrough, honest talking points and interview questions. |
| `reports/STATUS.md` | Verified implementation status and outstanding gaps. |

## Run the toy workflow

Requires Python 3.10 or newer. The toy workflow uses only the Python standard library. From the project root on PowerShell:

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests -v
python -m alignforge.cli prepare configs/toy.jsonl --output artifacts/data.json
python -m alignforge.cli experiment artifacts/data.json --output artifacts/run.json --seed 42
python -m alignforge.cli evaluate artifacts/run.json --split test
```

The preparation command validates rows, audits simple data problems, splits families and records the input SHA-256. The experiment fits toy models using the training split and prints validation metrics. Evaluation loads the saved JSON checkpoint and evaluates the requested partition. Choose hyperparameters using validation data; keep the test split untouched until final assessment.

Input is UTF-8 JSONL. Each row needs four nonempty strings:

```json
{"family":"math-1","prompt":"What is 1 + 1?","chosen":"2","rejected":"3","source":"example"}
```

Related prompts should share a `family`. The splitter rejects identical normalized prompts if they land in different partitions, but it cannot detect paraphrases or prove that the family labels are correct. Duplicate and contradiction counts are reported, not automatically fixed. Additional fields such as `source` are preserved but not validated.

## Run the transformer workflows

Install the optional ML dependencies in an environment appropriate for your CPU/GPU. Use only models and datasets whose licenses permit your intended use:

```powershell
python -m pip install -e ".[ml,test]"
python -m alignforge.hf_cli reward --data artifacts/data.json --model YOUR_HF_MODEL_OR_LOCAL_PATH --output artifacts/hf-reward
python -m alignforge.hf_cli dpo --data artifacts/data.json --model YOUR_HF_CAUSAL_MODEL_OR_LOCAL_PATH --output artifacts/hf-dpo
```

The tokenizer must supply a padding token or EOS token. Prompt and response are encoded separately so the response boundary is explicit; the code rejects sequences over `--max-length` rather than silently truncating them. Model/tokenizer compatibility and chat formatting must be checked for your chosen model. The reward model uses the last non-padding hidden state and a scalar head. DPO compares response-only sequence log probabilities with a frozen initial policy. Both report validation metrics and save model and optimizer states, tokenizer files, and metadata. **There is currently no supported command to restore, resume, or export these transformer checkpoints.**

## How the algorithms work

### Reward and DPO: from preference pairs to a learning signal

```mermaid
flowchart LR
    P["Prompt + chosen / rejected"] --> RM["Reward model<br/>score both responses"]
    RM --> BT["Bradley-Terry loss<br/>increase preferred margin"]
    P --> POL["Policy response log probabilities"]
    P --> REF["Frozen reference<br/>response log probabilities"]
    POL --> DPO["DPO loss<br/>compare relative margins"]
    REF --> DPO
    BT --> U1["Update reward model"]
    DPO --> U2["Update policy only"]
    classDef input fill:#e0f2fe,stroke:#0284c7,color:#082f49;
    classDef model fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef result fill:#dcfce7,stroke:#16a34a,color:#052e16;
    class P input;
    class RM,POL,REF model;
    class BT,DPO,U1,U2 result;
```

Reward-model training and DPO are **separate paths** in the current transformer implementation; DPO does not use the learned reward model.

### Toy PPO: a single online update cycle

```mermaid
flowchart LR
    Q["Prompt + two candidates"] --> OLD["Sample from old toy policy"]
    OLD --> RW["Frozen learned reward<br/>minus sampled reference penalty"]
    RW --> ADV["Advantage = shaped reward<br/>minus scalar baseline"]
    ADV --> CLIP["Clipped PPO objective<br/>multiple update epochs"]
    CLIP --> NEW["Updated toy policy"]
    NEW -. "next batch" .-> OLD
    classDef step fill:#fff7ed,stroke:#ea580c,color:#431407;
    class Q,OLD,RW,ADV,CLIP,NEW step;
```

The loop illustrates the feedback cycle; it selects among provided candidates and does not generate language-model tokens.

### Reward modeling: Bradley–Terry preference loss

For prompt `x` and two responses `y_chosen` and `y_rejected`, a reward model assigns scalar scores. Bradley–Terry models the probability that the chosen answer is preferred as `sigmoid(r_chosen - r_rejected)`. The loss is:

```text
L_reward = -log sigmoid(r_chosen - r_rejected)
```

Minimizing this loss increases the score difference in the preferred direction. Reward scores are relative signals learned from the dataset; they are not a guarantee of truth, safety, or human approval. A reward model can exploit superficial features, which is why independent evaluation matters.

### DPO: offline preference optimization

DPO learns from fixed chosen/rejected pairs. Let `pi` be the policy and `ref` the frozen reference. This project implements:

```text
margin = (log pi(chosen) - log pi(rejected))
       - (log ref(chosen) - log ref(rejected))
L_DPO = -log sigmoid(beta * margin)
```

The transformer workflow sums next-token log probabilities over **response tokens only**. The reference comparison anchors the update to the initial policy. When policy and reference are identical, the margin is zero and the loss is approximately `log(2) = 0.6931`. This does not mean the model is good; it is a useful numerical check. DPO is **offline**: the training loop uses existing pairs and does not collect new feedback from generated responses.

### PPO: online reinforcement learning in the toy environment

The toy policy samples one of two candidate responses, receives a learned reward with a reference-policy KL penalty, and updates over several epochs using a clipped importance ratio:

```text
ratio = pi_current(action) / pi_old(action)
objective = min(ratio * advantage, clip(ratio, 1-epsilon, 1+epsilon) * advantage)
```

An advantage measures how much better an action's reward is than the baseline. Clipping removes incentives for some large changes to the policy on the sampled batch. Positive and negative advantages clip on different sides, and the tests cover both. This loop is **online** because it samples actions from its current policy; it is a one-step bandit, not token-level PPO for an LLM.

`math.py` separately implements generalized advantage estimation (GAE). Terminal masks prevent bootstrapping into the next episode. GAE is not needed by the one-step toy loop. See [the mathematical notes](docs/MATH.md).

## Results and verification

> **Reading the test badge:** the GitHub Actions workflow installs the base package and runs the test suite. Transformer tests may be skipped in that environment when optional ML dependencies are absent. The local 13-test result below used the optional ML dependencies.

On the documented Windows CPU environment, Python 3.13, PyTorch 2.15.0, and Transformers 5.27.0, **13 tests passed**. The offline integration test creates a tiny randomly initialized GPT-2 model, runs reward and DPO training, and reads saved checkpoint metadata. It does not prove that real pretrained models work correctly, restore a checkpoint for inference, or establish alignment quality.

The committed toy run uses six training, two validation and two test examples. On those two test examples, the recorded reward pairwise accuracy was 1.0; chosen-action probability was 0.50 for the uniform baseline, approximately 0.942 for DPO and 0.988 for PPO. **These numbers are not meaningful performance claims:** the examples explicitly contain the words `correct` and `wrong`, and the toy features count those words. They demonstrate that the software runs and can exploit an obvious shortcut, not that it understands arithmetic or generalizes.

The independent evaluation, multiple seeds, real model benchmarks, safety tests, statistical confidence intervals and compute comparisons needed for a research claim have not been performed.

## Prepare for an interview

Start with the [interview guide](docs/INTERVIEW_GUIDE.md): it includes a one-minute explanation, a deeper walkthrough, 25 practice questions with answers, and questions to ask your interviewer. Use the diagrams above to explain the flow, then run the toy workflow and trace the corresponding code. No guide can predict every question: practice the underlying concepts and be ready to explain the project's limitations.

## How to explain this in an interview

> “I built an alignment research prototype to understand preference-based optimization end to end. I implemented preference validation and prompt-family splitting, a Bradley–Terry reward objective, DPO with response-only log probabilities and a frozen reference, and an educational one-step PPO bandit. I also added small transformer reward and DPO training paths and tested them with a locally created tiny model. The main engineering lesson was to distinguish an executable smoke test from evidence of alignment: the toy data leaks labels, the held-out set is tiny, and distributed training and token-level PPO remain future work.”

Be precise about contributions you personally made. Explain design decisions, failure modes, and what you would validate next; do not describe unfinished distributed functionality or synthetic results as demonstrated achievements. For a deeper walkthrough and practice questions, read [the interview guide](docs/INTERVIEW_GUIDE.md).

## Research references

- [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741)
- [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347)
- [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
- [InstructGPT](https://arxiv.org/abs/2203.02155)
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760)

These are conceptual references; this prototype has not been numerically validated against an external reference implementation.
