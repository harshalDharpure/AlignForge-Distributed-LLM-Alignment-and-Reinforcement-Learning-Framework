"""A contextual two-action bandit: real optimization, deliberately not an LLM."""
import math
import random
import time
from .math import softmax, sigmoid, reward_loss, dpo_loss, ppo_surrogate


def features(text):
    # Fixed, transparent features make checkpoints portable and prevent fitted vocabulary leakage.
    s = text.casefold()
    return [1.0, min(len(s)/100, 2), s.count('correct'), s.count('wrong'), s.count('safe'), s.count('unsafe')]


def dot(a,b): return sum(x*y for x,y in zip(a,b))


def train_reward(rows, epochs=100, lr=0.05):
    w = [0.0]*6
    for _ in range(epochs):
        for r in rows:
            c, x = features(r['chosen']), features(r['rejected'])
            d = [a-b for a,b in zip(c,x)]
            g = sigmoid(-dot(w,d))
            w = [a+lr*g*b for a,b in zip(w,d)]
    return w


def reward_metrics(rows,w):
    if not rows: raise ValueError('empty evaluation set')
    margins = [dot(w,features(r['chosen']))-dot(w,features(r['rejected'])) for r in rows]
    return {'pairwise_accuracy': sum(m>0 for m in margins)/len(margins), 'mean_margin': sum(margins)/len(margins), 'loss': sum(reward_loss(m,0) for m in margins)/len(margins), 'n':len(rows)}


def policy_probs(theta, row):
    return softmax([dot(theta,features(row['chosen'])), dot(theta,features(row['rejected']))])


def train_dpo(rows, epochs=100, lr=0.05, beta=0.1):
    if beta <= 0: raise ValueError('beta must be positive')
    theta = [0.0]*6
    for _ in range(epochs):
        for r in rows:
            c, x = features(r['chosen']), features(r['rejected'])
            d = [a-b for a,b in zip(c,x)]
            # Reference logits are zero; log odds difference is theta dot d.
            g = beta*sigmoid(-beta*dot(theta,d))
            theta = [a+lr*g*b for a,b in zip(theta,d)]
    return theta


def dpo_metrics(rows, theta, beta=.1):
    ps = [policy_probs(theta,r) for r in rows]
    return {'mean_loss':sum(dpo_loss(math.log(p[0]),math.log(p[1]),-math.log(2),-math.log(2),beta) for p in ps)/len(ps), 'chosen_probability':sum(p[0] for p in ps)/len(ps), 'n':len(ps)}


def train_ppo(rows, reward_weights, seed=42, steps=100, batch_size=16, epochs=4, lr=.03, clip=.2, kl_coef=.1, initial=None):
    rng = random.Random(seed); theta = list(initial or [0.0]*6); value = 0.0
    start = time.perf_counter(); last = {}
    for step in range(steps):
        trajectories = []
        for _ in range(batch_size):
            row = rng.choice(rows); p = policy_probs(theta,row)
            a = 0 if rng.random() < p[0] else 1
            f = [features(row['chosen']),features(row['rejected'])]
            # Sampled log-ratio is an unbiased estimate of KL under the old policy.
            ref_log = -math.log(2); old_log = math.log(p[a])
            reward = dot(reward_weights,f[a]) - kl_coef*(old_log-ref_log)
            trajectories.append((f,a,old_log,reward,reward-value))
        for _ in range(epochs):
            grad=[0.0]*6; vgrad=0.0; losses=[]; clips=0; ent=[]; kls=[]
            for f,a,old_log,reward,adv in trajectories:
                p=softmax([dot(theta,x) for x in f]); ratio=math.exp(math.log(p[a])-old_log)
                losses.append(-ppo_surrogate(ratio,adv,clip)); clips += abs(ratio-1)>clip
                ent.append(-sum(q*math.log(max(q,1e-300)) for q in p)); kls.append(old_log-math.log(p[a]))
                # The clipped branch is flat when it is the selected minimum.
                active = not ((adv >= 0 and ratio > 1+clip) or (adv < 0 and ratio < 1-clip))
                if active:
                    for j in range(6): grad[j] += ratio*adv*(f[a][j]-sum(p[k]*f[k][j] for k in range(2)))/batch_size
                vgrad += (reward-value)/batch_size
            theta=[x+lr*g for x,g in zip(theta,grad)]; value += lr*vgrad
        last={'step':step+1,'policy_loss':sum(losses)/batch_size,'value_loss':sum((t[3]-value)**2 for t in trajectories)/batch_size,'approx_kl':sum(kls)/batch_size,'clip_fraction':clips/batch_size,'entropy':sum(ent)/batch_size,'reward_mean':sum(t[3] for t in trajectories)/batch_size,'gradient_norm':math.sqrt(sum(g*g for g in grad))}
    last['elapsed_seconds']=time.perf_counter()-start
    last['rollouts_per_second']=steps*batch_size/last['elapsed_seconds']
    return theta, value, last
