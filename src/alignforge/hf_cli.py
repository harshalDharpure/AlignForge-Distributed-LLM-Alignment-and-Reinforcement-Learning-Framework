import argparse
import json
from .hf_training import train

def main():
    p=argparse.ArgumentParser(description='Train a Hugging Face reward model or DPO policy')
    p.add_argument('kind',choices=['reward','dpo']); p.add_argument('--data',required=True); p.add_argument('--model',required=True); p.add_argument('--output',required=True)
    p.add_argument('--epochs',type=int,default=1); p.add_argument('--lr',type=float,default=1e-5); p.add_argument('--batch-size',type=int,default=2); p.add_argument('--max-length',type=int,default=512); p.add_argument('--beta',type=float,default=.1); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); print(json.dumps(train(a.kind,a.data,a.model,a.output,a.epochs,a.lr,a.batch_size,a.max_length,a.beta,a.seed),indent=2))
if __name__=='__main__': main()
