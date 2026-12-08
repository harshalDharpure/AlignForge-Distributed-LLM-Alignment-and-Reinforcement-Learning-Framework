"""Small-scale Hugging Face reward and DPO training.

Tokenization deliberately encodes prompt and response separately, making the
response boundary explicit. Inputs exceeding max_length are rejected, never
silently truncated into a different preference.
"""
import copy
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def encode_pair(tokenizer, prompt, response, max_length):
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    response_ids = tokenizer.encode(response, add_special_tokens=False)
    if tokenizer.bos_token_id is not None:
        prompt_ids = [tokenizer.bos_token_id] + prompt_ids
    if not prompt_ids:
        raise ValueError('prompt must have at least one token or a BOS token')
    if tokenizer.eos_token_id is not None:
        response_ids = response_ids + [tokenizer.eos_token_id]
    if not response_ids or len(prompt_ids)+len(response_ids) > max_length:
        raise ValueError('empty response or sequence exceeds max_length')
    return prompt_ids+response_ids, len(prompt_ids)


def batch_sequences(tokenizer, pairs, max_length, device):
    enc = [encode_pair(tokenizer, p, r, max_length) for p,r in pairs]
    width = max(len(x) for x,_ in enc)
    pad = tokenizer.pad_token_id
    if pad is None:
        raise ValueError('tokenizer requires a pad token')
    ids = torch.full((len(enc),width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids); response_mask = torch.zeros_like(ids)
    for i,(seq,boundary) in enumerate(enc):
        ids[i,:len(seq)] = torch.tensor(seq,device=device)
        mask[i,:len(seq)] = 1; response_mask[i,boundary:len(seq)] = 1
    return ids,mask,response_mask


def sequence_logps(model, ids, attention_mask, response_mask):
    logits = model(input_ids=ids, attention_mask=attention_mask).logits[:, :-1, :]
    token_logps = F.log_softmax(logits.float(), dim=-1).gather(-1, ids[:,1:].unsqueeze(-1)).squeeze(-1)
    return (token_logps * response_mask[:,1:]).sum(-1)


def dpo_objective(pc, pr, rc, rr, beta):
    return -F.logsigmoid(beta*((pc-pr)-(rc-rr))).mean()


class RewardModel(nn.Module):
    def __init__(self, backbone):
        super().__init__(); self.backbone=backbone
        config=backbone.config
        dim=getattr(config,'hidden_size',None) or getattr(config,'n_embd',None)
        if not dim: raise ValueError('unknown backbone hidden size')
        self.head=nn.Linear(dim,1)
    def forward(self, ids, mask):
        hidden=self.backbone(input_ids=ids,attention_mask=mask,output_hidden_states=True).hidden_states[-1]
        # Right padding is required by batch_sequences.
        last=mask.sum(-1).long()-1
        return self.head(hidden[torch.arange(ids.size(0),device=ids.device),last]).squeeze(-1)


def reward_objective(chosen, rejected):
    return -F.logsigmoid(chosen-rejected).mean()


def _pairs(rows, key): return [(r['prompt'],r[key]) for r in rows]


def _chunks(rows, n):
    for i in range(0,len(rows),n): yield rows[i:i+n]


def _load_parts(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    parts=data['splits']
    if not parts.get('train') or not parts.get('validation'): raise ValueError('train and validation splits required')
    return data,parts


def train(kind, data_path, model_name, output, epochs=1, lr=1e-5, batch_size=2, max_length=512, beta=.1, seed=42):
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    if epochs < 1 or batch_size < 1 or lr <= 0 or beta <= 0: raise ValueError('invalid training configuration')
    torch.manual_seed(seed)
    data,parts=_load_parts(data_path)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer=AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None: raise ValueError('tokenizer needs a pad or EOS token')
        tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side='right'
    if kind=='reward':
        model=RewardModel(AutoModel.from_pretrained(model_name)).to(device); ref=None
    elif kind=='dpo':
        model=AutoModelForCausalLM.from_pretrained(model_name).to(device)
        ref=copy.deepcopy(model).eval()
        for p in ref.parameters(): p.requires_grad_(False)
    else: raise ValueError('kind must be reward or dpo')
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    def calculate(rows,training):
        model.eval()  # Disable dropout so policy/reference log probabilities are comparable.
        total=0.; count=0; wins=0
        for batch in _chunks(rows,batch_size):
            c=batch_sequences(tokenizer,_pairs(batch,'chosen'),max_length,device)
            r=batch_sequences(tokenizer,_pairs(batch,'rejected'),max_length,device)
            with torch.set_grad_enabled(training):
                if kind=='reward':
                    pc=model(c[0],c[1]); pr=model(r[0],r[1]); loss=reward_objective(pc,pr)
                    wins += (pc>pr).sum().item()
                else:
                    pc=sequence_logps(model,*c); pr=sequence_logps(model,*r)
                    with torch.no_grad(): rc=sequence_logps(ref,*c); rr=sequence_logps(ref,*r)
                    loss=dpo_objective(pc,pr,rc,rr,beta)
                    wins += ((pc-pr)>(rc-rr)).sum().item()
                if training:
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            total+=loss.item()*len(batch); count+=len(batch)
        return {'loss':total/count,'pairwise_accuracy' if kind=='reward' else 'relative_margin_win_rate':wins/count,'n':count}
    history=[]
    for epoch in range(epochs):
        train_metrics=calculate(parts['train'],True); val_metrics=calculate(parts['validation'],False)
        history.append({'epoch':epoch+1,'train':train_metrics,'validation':val_metrics})
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    # Save model and optimizer states to permit future resume support, but do not claim a resume interface.
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epochs,'base_model':model_name,'kind':kind},out/'state.pt')
    tokenizer.save_pretrained(out/'tokenizer')
    metadata={'kind':kind,'base_model':model_name,'source_sha256':data.get('source_sha256'),'seed':seed,'device':str(device),'history':history,'beta':beta,'max_length':max_length}
    (out/'metrics.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return metadata

