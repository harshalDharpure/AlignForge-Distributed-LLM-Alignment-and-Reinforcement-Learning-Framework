"""Offline integration smoke test with randomly initialized tiny GPT-2."""
import json
import tempfile
import unittest
from pathlib import Path
try:
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers
    from alignforge.hf_training import train
except ImportError:
    torch=None

@unittest.skipIf(torch is None, 'ML dependencies unavailable')
class LocalModelIntegration(unittest.TestCase):
    def test_reward_and_dpo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); modeldir=root/'base'; modeldir.mkdir()
            vocab={'[PAD]':0,'[BOS]':1,'[EOS]':2,'[UNK]':3,'question':4,'good':5,'bad':6}
            tok=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]')); tok.pre_tokenizer=pre_tokenizers.Whitespace()
            hf=PreTrainedTokenizerFast(tokenizer_object=tok,pad_token='[PAD]',bos_token='[BOS]',eos_token='[EOS]',unk_token='[UNK]')
            hf.save_pretrained(modeldir)
            model=GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab),n_positions=16,n_embd=8,n_layer=1,n_head=1,bos_token_id=1,eos_token_id=2,pad_token_id=0))
            model.save_pretrained(modeldir)
            row={'prompt':'question','chosen':'good','rejected':'bad','family':'a'}
            data=root/'data.json'; data.write_text(json.dumps({'splits':{'train':[row,row],'validation':[row]}}),encoding='utf-8')
            for kind in ('reward','dpo'):
                out=root/kind
                result=train(kind,str(data),str(modeldir),str(out),epochs=1,batch_size=2,max_length=16)
                self.assertTrue((out/'state.pt').exists())
                self.assertTrue(torch.isfinite(torch.tensor(result['history'][0]['validation']['loss'])))
                state=torch.load(out/'state.pt',map_location='cpu',weights_only=True)
                self.assertEqual(state['kind'],kind)
