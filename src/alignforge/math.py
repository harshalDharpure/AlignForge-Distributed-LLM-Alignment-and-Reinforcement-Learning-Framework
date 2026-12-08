"""Numerically stable objectives and trajectory utilities."""
import math


def sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    z = math.exp(x)
    return z / (1 + z)


def softplus(x):
    return max(x, 0) + math.log1p(math.exp(-abs(x)))


def reward_loss(chosen, rejected):
    return softplus(rejected - chosen)


def dpo_loss(pc, pr, rc, rr, beta=0.1):
    return softplus(-beta * ((pc-pr)-(rc-rr)))


def ppo_surrogate(ratio, advantage, epsilon):
    return min(ratio * advantage, max(1-epsilon, min(1+epsilon, ratio)) * advantage)


def gae(rewards, values, terminals, gamma=0.99, lam=0.95, bootstrap=0.0):
    if not (len(rewards) == len(values) == len(terminals)):
        raise ValueError('trajectory lengths differ')
    advantages = [0.0] * len(rewards)
    acc = 0.0
    for t in reversed(range(len(rewards))):
        alive = 1.0 - float(terminals[t])
        next_value = values[t+1] if t+1 < len(values) else bootstrap
        delta = rewards[t] + gamma * alive * next_value - values[t]
        acc = delta + gamma * lam * alive * acc
        advantages[t] = acc
    return advantages, [a + v for a, v in zip(advantages, values)]


def softmax(logits):
    m = max(logits)
    e = [math.exp(x-m) for x in logits]
    s = sum(e)
    return [x/s for x in e]
