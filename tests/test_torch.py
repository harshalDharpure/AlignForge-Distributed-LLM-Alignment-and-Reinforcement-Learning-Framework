import math
import unittest
try:
    import torch
    from alignforge.hf_training import dpo_objective, reward_objective, sequence_logps, batch_sequences
except ImportError:
    torch=None

@unittest.skipIf(torch is None, 'PyTorch not installed')
class TorchObjectives(unittest.TestCase):
    def test_equal_reference(self):
        x=torch.tensor([-1.,-2.]); y=torch.tensor([-3.,-4.])
        self.assertAlmostEqual(dpo_objective(x,y,x,y,.1).item(),math.log(2),places=6)
    def test_reward_gradient(self):
        x=torch.tensor([0.],requires_grad=True); y=torch.tensor([0.],requires_grad=True)
        loss=reward_objective(x,y); loss.backward()
        self.assertAlmostEqual(x.grad.item(),-.5); self.assertAlmostEqual(y.grad.item(),.5)
    def test_response_mask(self):
        class Out: pass
        class Uniform:
            def __call__(self,input_ids,attention_mask):
                out=Out(); out.logits=torch.zeros((*input_ids.shape,5)); return out
        ids=torch.tensor([[1,2,3,4]]); mask=torch.ones_like(ids); response=torch.tensor([[0,0,1,1]])
        self.assertAlmostEqual(sequence_logps(Uniform(),ids,mask,response).item(),-2*math.log(5),places=6)
    def test_boundary_and_padding(self):
        class Tok:
            bos_token_id=1; eos_token_id=2; pad_token_id=0
            def encode(self,s,add_special_tokens=False): return [3]*len(s)
        ids,mask,response=batch_sequences(Tok(),[('x','y'),('xx','yy')],20,'cpu')
        self.assertEqual(mask.tolist(),[[1,1,1,1,0,0],[1,1,1,1,1,1]])
        self.assertEqual(response.tolist(),[[0,0,1,1,0,0],[0,0,0,1,1,1]])
        with self.assertRaises(ValueError): batch_sequences(Tok(),[('xxxx','yyyy')],4,'cpu')
