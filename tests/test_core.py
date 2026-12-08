import math
import unittest
from alignforge.math import sigmoid, reward_loss, dpo_loss, ppo_surrogate, gae
from alignforge.data import split, audit
from alignforge.toy import train_reward, train_dpo, train_ppo, reward_metrics, dpo_metrics

class Objectives(unittest.TestCase):
    def test_stability(self):
        self.assertEqual(sigmoid(-1000),0.0)
        self.assertAlmostEqual(reward_loss(0,0),math.log(2))
        self.assertTrue(math.isfinite(reward_loss(-1000,1000)))
    def test_dpo_initial(self): self.assertAlmostEqual(dpo_loss(-2,-3,-2,-3),math.log(2))
    def test_ppo_clipping(self):
        self.assertAlmostEqual(ppo_surrogate(1.5,1,.2),1.2)
        self.assertAlmostEqual(ppo_surrogate(.5,-1,.2),-.8)
        self.assertAlmostEqual(ppo_surrogate(.5,1,.2),.5)
        self.assertAlmostEqual(ppo_surrogate(1.5,-1,.2),-1.5)
    def test_gae_terminals(self):
        a,r=gae([1,2],[.5,.7],[True,True],bootstrap=999)
        self.assertAlmostEqual(a[0],.5); self.assertAlmostEqual(a[1],1.3)
        self.assertEqual(r,[1,2])
    def test_gae_zero(self): self.assertEqual(gae([0,0],[0,0],[False,True]),([0,0],[0,0]))
    def test_data_and_training(self):
        rows=[{'family':str(i),'prompt':str(i),'chosen':'correct','rejected':'wrong'} for i in range(10)]
        parts=split(rows); self.assertEqual(sum(map(len,parts.values())),10)
        w=train_reward(parts['train']); self.assertEqual(reward_metrics(parts['validation'],w)['pairwise_accuracy'],1)
        d=train_dpo(parts['train']); self.assertGreater(dpo_metrics(parts['validation'],d)['chosen_probability'],.5)
        pp,_,_=train_ppo(parts['train'],w,steps=30); self.assertGreater(dpo_metrics(parts['validation'],pp)['chosen_probability'],.5)
    def test_contamination(self):
        rows=[{'family':str(i),'prompt':'same','chosen':'a','rejected':'b'} for i in range(5)]
        with self.assertRaises(ValueError): split(rows)
    def test_contradiction(self):
        rows=[{'prompt':'x','chosen':'a','rejected':'b'},{'prompt':'x','chosen':'b','rejected':'a'}]
        self.assertEqual(audit(rows)['contradictions'],1)
if __name__ == '__main__': unittest.main()
