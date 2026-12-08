# AlignForge interview guide

This guide helps you explain the project accurately. Adapt the wording to the work you actually performed and understand each claim before using it. A clear discussion of limitations is stronger than claiming a feature that is not in the repository.

## A one-minute explanation

“AlignForge is a small alignment research prototype. It starts with preference pairs, validates them and splits them by prompt family to reduce leakage. It includes a pairwise reward objective, offline DPO with a frozen reference, and an online PPO example in a two-action contextual bandit. I also added experimental transformer reward and DPO training and tests using a tiny randomly initialized model. The toy results are deliberately not a benchmark because the labels leak into the response text. The next steps are real data, independent evaluation, token-level PPO, resumable checkpoints and distributed execution.”

## A deeper walkthrough

1. **Motivation.** Next-token prediction does not directly encode user preferences. Preference optimization provides a way to express that one response is better than another, subject to the quality of the labels and dataset.
2. **Data.** Each record contains a prompt, chosen response, rejected response and prompt family. The pipeline checks required fields and rejects identical answers. It counts exact duplicates and reversed comparisons, splits by family using a seed, checks exact cross-split prompt collisions and records a SHA-256 digest. Family labels must themselves be reliable; paraphrase contamination can still occur.
3. **Reward model.** Pairwise scores feed a Bradley–Terry loss. The toy version learns linear weights over handcrafted features. The transformer version takes the last non-padding hidden state and applies a scalar head. The pairwise loss only constrains score differences; a constant shift to all rewards leaves preferences unchanged.
4. **DPO.** The policy learns from fixed preference pairs. The transformer implementation sums log probabilities over response tokens, computes the chosen/rejected difference and subtracts the same difference from a frozen reference. The sigmoid loss pushes the relative margin in the preferred direction. The reference anchors the comparison, and beta scales the margin inside the objective.
5. **PPO.** The toy agent samples a candidate from its current policy, obtains a learned reward adjusted by a sampled policy/reference log-ratio penalty and updates from the batch using the PPO clipped objective. A scalar baseline estimates expected reward. This is a one-step bandit, so it is much simpler than autoregressive LLM PPO.
6. **Verification.** Unit tests check stable objectives, expected initial DPO loss, clipping directions, terminal masking, response masks, data contamination and toy training. An integration test constructs a tiny random GPT-2 model locally, runs reward and DPO training and reads checkpoint metadata. Passing tests verifies selected behaviors, not alignment quality.
7. **Limitations.** The synthetic examples expose labels through `correct` and `wrong`; there are only two test rows. There is no independent evaluation, actual model checkpoint restoration, token-level PPO or distributed rollout system. The correct claim is a working research prototype and smoke-tested training paths.

## Practice questions and answers

### 1. What is alignment?

Alignment is the effort to make model behavior better match specified human or task preferences. This project studies a narrow technical part: learning from pairwise preferences. It does not establish that a system is safe or generally aligned.

### 2. Why use preference pairs instead of absolute scores?

Comparing two responses can be easier and more consistent for an annotator than assigning an absolute number. Pairwise learning focuses on relative order. It also loses absolute information and may inherit inconsistencies, biases and ambiguity in the labels.

### 3. What is the Bradley–Terry model?

It represents the probability that one response wins as the sigmoid of the difference between their scores. The negative log likelihood rewards a positive margin for the chosen response. Because only differences matter, adding the same constant to both scores changes nothing.

### 4. How is the transformer reward extracted?

The implementation gets the backbone's final hidden states, selects the final non-padding token for each right-padded sequence, and applies a learned linear scalar head. Padding masks prevent selecting a padding position. This pooling choice is simple but should be validated for each model architecture and data format.

### 5. What is DPO?

Direct Preference Optimization is an offline objective that increases the policy's relative preference for the chosen answer compared with the rejected answer, measured against a reference policy. It avoids explicitly training a reward model for the update. Its results still depend on the preference dataset and evaluation methodology.

### 6. Why freeze the reference policy?

The reference supplies a fixed comparison point. If it changed alongside the policy, the interpretation and implemented objective would change. In this prototype the reference is a deep copy of the starting model, set to evaluation mode with gradients disabled.

### 7. Why is the initial DPO loss approximately 0.693?

When policy and reference are identical, their chosen/rejected log-probability differences cancel, making the margin zero. `-log(sigmoid(0)) = log(2)`. It is a sanity check on the objective, not a model-quality metric.

### 8. Why mask prompt tokens in DPO?

The objective should compare the likelihood of each response conditioned on the prompt, rather than include prompt-token likelihood in the sequence score. The implementation shifts logits and token IDs for next-token prediction and sums only positions marked as response tokens, including EOS when available.

### 9. Does better DPO preference margin guarantee higher chosen likelihood?

No. The chosen/rejected log-probability difference can improve because rejected likelihood drops faster, even if chosen likelihood also drops. Monitor both absolute chosen likelihood and the relative margin when diagnosing training.

### 10. How is PPO different from DPO?

Here DPO optimizes a fixed preference dataset offline. The toy PPO loop samples actions from its current policy and uses reward feedback online. Full language-model PPO would require generated token trajectories, response masks, token-level log probabilities, a value function, and careful reward and KL handling; those are not implemented here.

### 11. What is an advantage?

An advantage estimates how much better an action performed compared with a baseline. The toy loop uses reward minus a scalar value estimate. A better baseline can reduce policy-gradient variance, but an inaccurate baseline can make learning inefficient.

### 12. What does PPO clipping do?

It constrains the surrogate objective's incentive for some large changes in the ratio between current and old policy probabilities. With positive advantage, upward movement beyond the upper clip is flattened; with negative advantage, downward movement beyond the lower clip is flattened. It is not an absolute guarantee that the overall policy KL remains below a fixed bound.

### 13. Why use a KL penalty?

A KL-related penalty discourages the policy from moving too far from a reference and can reduce extreme reward exploitation. Its coefficient trades off reward improvement against deviation; choosing it requires validation. The toy loop uses a sampled log policy/reference ratio in reward shaping rather than a full LLM KL implementation.

### 14. What is GAE and why mask terminals?

GAE combines temporal-difference errors across time with a decay factor to trade off bias and variance. A terminal mask prevents values and later advantages from leaking into a completed episode. The repository implements GAE as a utility; the one-step toy PPO loop does not use it.

### 15. What is reward hacking?

A policy can discover shortcuts that raise its learned reward without improving the actual task. For example, a reward model biased toward longer responses might encourage unnecessary verbosity. Independent task metrics and human or separately validated preferences are needed to detect it; this project has not yet implemented that evaluation.

### 16. What is wrong with the provided toy dataset?

The response strings literally contain `correct` and `wrong`, and the feature function counts those words. The model can classify labels without doing arithmetic. The test set has only two rows, so reported scores are smoke-test outputs rather than evidence of generalization.

### 17. Why split by prompt family?

Related prompts in train and test can make evaluation look better than generalization to genuinely new prompt families. Family-based splitting reduces this risk when family annotations are accurate. The current exact-match check cannot catch semantic paraphrases, and more robust contamination checks remain future work.

### 18. What is held out, and what is used for tuning?

The experiment fits models on the training split and reports validation metrics. The separate evaluation command can report test metrics. In a real experiment, make adaptive decisions using training and validation only, then evaluate the untouched test set after selecting the approach. Repeatedly inspecting the test set would compromise that separation.

### 19. How are numerical stability and gradients tested?

The scalar math uses stable softplus and sigmoid formulations. Tests check extreme inputs, the `log(2)` initial losses, and the reward objective's gradient signs. PyTorch tests also verify response-token masks and padding. These are targeted checks; the implementation has not yet been compared against an established library across a broad set of cases.

### 20. How does checkpointing work?

The toy workflow writes JSON containing data and learned parameters, and its evaluation command reads that record. Transformer training writes a PyTorch state dictionary, optimizer state, tokenizer and metadata. The integration test reads the state and checks its kind, but there is no supported transformer restore or resume command yet.

### 21. What was tested with transformers?

An offline integration test builds a very small randomly initialized GPT-2 model and tokenizer, runs one reward and one DPO training job, checks finite validation losses and reads saved metadata. This is an integration smoke test, not a real-data model benchmark or a guarantee that every pretrained architecture is compatible.

### 22. Is the project distributed?

No. The project name and original goal include distributed alignment, but Ray, vLLM, FSDP, DeepSpeed and distributed workers are not integrated or tested. A future design would need policy versioning, bounded queues, staleness limits, worker failure handling and separated rollout/update timing.

### 23. What would you build next?

First implement and test model restoration and deterministic resume; next implement token-level PPO with response masks, a value head, frozen reference and reward model, GAE and controlled checkpointing. Then add independent evaluation on properly licensed, family-separated datasets and compare to trusted implementations. Only after the local workflow is correct should distributed rollouts and their staleness controls be added.

### 24. How would you evaluate a real alignment experiment?

Use a documented, licensed dataset and matched starting models, training budgets and seeds. Report held-out preference accuracy, task correctness and general-capability regression, safety and verbosity with independent measures. Randomize answer order for judges, audit their biases, use confidence intervals and reserve a final test set. Report compute and unsuccessful results as well as wins.

### 25. What should you say about the current results?

State the exact setup and its limits: two synthetic test examples with obvious label leakage and hand-designed features. The outputs show that the workflow executes; they do not demonstrate arithmetic skill, human preference improvement, safety or research performance.

## Questions to ask an interviewer

- How does your team distinguish a reward-model improvement from independent task improvement?
- How do you control prompt leakage, judge bias and distribution shift in your evaluation sets?
- What trade-offs do you see between online rollout cost and offline preference optimization?

## A five-minute walkthrough you can practice

**Minute 1 - problem and scope.** “The project explores how preference data can be used to steer model behavior. It currently includes toy reward, DPO, and PPO workflows plus experimental transformer reward and DPO training. Distributed training and language-model PPO are future work.”

**Minute 2 - data and leakage.** Show `configs/toy.jsonl` and `data.py`. Explain the required fields, family split and source hash. Point out that exact checks do not detect paraphrases, and that the demonstration data leaks the words `correct` and `wrong`.

**Minute 3 - reward and DPO.** Show `reward_objective`, `sequence_logps`, and `dpo_objective` in `hf_training.py`. Explain that reward modeling scores both answers; DPO instead compares response-only policy and frozen-reference log-probability margins. Explain why identical policy and reference give `log(2)`.

**Minute 4 - online PPO.** Open `toy.py` and trace action sampling, reward shaping, the scalar baseline and the clipped ratio. Make clear that the agent picks one of two supplied answers; it does not generate tokens. Explain why the signs of advantages change which side is clipped.

**Minute 5 - verification and next steps.** Show `tests/test_torch.py` and `tests/test_hf_integration.py`. Explain the local tiny random-model smoke test and why it is not a benchmark. Propose checkpoint restoration, token-level PPO and independent evaluation before scaling out.

## A live demonstration

Run the four toy commands in the README, then open `artifacts/run.json` and identify the seed, source hash, weights and validation metrics. Explain that the synthetic test results are not evidence of accuracy on real tasks. If optional dependencies are installed, run `python -m unittest discover -s tests -v` and identify the tiny-model integration test. Be explicit about any skipped tests in the environment you use.

## Questions for deeper discussion

### 26. Why does the DPO reference comparison use differences of log probabilities?

The policy's chosen-versus-rejected log-probability difference represents relative preference. Subtracting the reference's corresponding difference measures the change in relative preference from the starting model. The implemented objective applies a sigmoid to that adjusted margin. It does not enforce a hard KL bound or guarantee improvement on unseen tasks.

### 27. Why can pooling the last non-padding token fail?

Different architectures and tokenizers may use different special tokens, padding conventions or attention patterns. A last-token representation is a practical choice, but it should be validated for the selected architecture and data format. The current code assumes right padding and uses the attention mask to identify the final real token.

### 28. What is the role of beta in this implementation?

Beta multiplies the policy-versus-reference preference margin inside the DPO loss. It changes the loss's sensitivity to the margin and affects optimization dynamics. It should be chosen on validation data; the project has not run a systematic beta sweep.

### 29. Why does the transformer training loop disable dropout?

Both the trainable model and frozen reference are evaluated without dropout so their log probabilities are comparable and deterministic for a given batch. Gradients are still enabled for the trainable model during updates; evaluation mode is not the same as disabling autograd.

### 30. What does the source hash provide?

It identifies the exact bytes of the input file used in preparation, making it easier to detect a changed dataset. It does not prove that data is correct, licensed, free from contamination, or representative.

### 31. How would you resume training safely?

Load the original model architecture and tokenizer, restore model and optimizer state, record and restore random-number generator states and data order, and validate that the dataset and configuration match. Test that a resumed run matches an uninterrupted run within the relevant determinism limits. The current transformer workflow saves some state but does not implement this process.

### 32. What does the GitHub Actions badge prove?

It links to the status of the repository's configured CI workflow. The current workflow installs only the base package, so optional PyTorch/Transformers tests may be skipped. Inspect the workflow log and skipped-test count before claiming those tests passed in CI.

### 33. How would you make a fair PPO-versus-DPO comparison?

Start from the same checkpoint and use clearly defined, appropriately separated data and evaluation sets. Record policy updates, samples, wall-clock time, hardware and compute budget; use multiple seeds where feasible. Evaluate both with independent task and preference measures, report uncertainty, and avoid tuning on the final test set. This comparison has not yet been performed here.

### 34. What is the difference between a saved checkpoint and a deployable model?

A checkpoint may contain tensors and optimizer state sufficient for a future restoration routine. A deployable model also needs a tested loading path, compatible architecture and tokenizer, inference configuration, documented provenance and validation. This project has no supported transformer checkpoint restoration or export interface.

### 35. How would you avoid overstating your contribution?

Describe the exact code and tests, distinguish toy demonstrations from real model results, and say which components were experimental or unfinished. Attribute work accurately and avoid claiming numerical improvement, human preference wins or distributed performance without supporting experiments.
