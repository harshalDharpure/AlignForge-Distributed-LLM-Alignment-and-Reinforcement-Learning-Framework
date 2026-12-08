# Mathematical notes

Bradley–Terry assigns P(c > r) = sigmoid(r(c)-r(r)); negative log likelihood is softplus(r(r)-r(c)). Its derivative with respect to the margin is -sigmoid(-margin), so an incorrectly ranked pair receives a stronger corrective gradient. The example reward is linear in six fixed features and is trained by this gradient, not a transformer.

DPO uses -log sigmoid(beta * [(log pi(c)-log pi(r)) - (log ref(c)-log ref(r))]). Equal policy and reference give log(2). In the bandit both actions share a prompt and the reference is uniform, so the difference in policy log probabilities is the difference in their linear logits. It is offline optimization of fixed preferences, not online reinforcement learning.

PPO uses min(ratio * A, clip(ratio, 1-epsilon, 1+epsilon) * A). For positive advantages the upper boundary clips; for negative advantages the lower boundary clips. The bandit samples actions from a frozen old policy per batch, scores them with a frozen learned reward and a sampled log policy/reference penalty, then applies multiple epochs. Its critic is a scalar baseline. This is a one-step online environment: it does not implement token-level LM trajectories. GAE is provided separately and is not needed for the one-step loop. For longer trajectories GAE computes delta_t = r_t + gamma*(1-done_t)*V_{t+1} - V_t and A_t = delta_t + gamma*lambda*(1-done_t)*A_{t+1}; terminal masks prevent bootstrap across episodes.

References: [PPO](https://arxiv.org/abs/1707.06347), [GAE](https://arxiv.org/abs/1506.02438), [DPO](https://arxiv.org/abs/2305.18290), [reward overoptimization](https://arxiv.org/abs/2210.10760). These implementations have not been compared numerically against an external framework.
