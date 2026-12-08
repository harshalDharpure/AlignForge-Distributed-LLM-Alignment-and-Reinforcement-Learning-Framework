import argparse
import json
from pathlib import Path
from .data import load, split, audit, save_json, digest
from .toy import train_reward, reward_metrics, train_dpo, dpo_metrics, train_ppo


def main():
    p=argparse.ArgumentParser(prog='alignforge', description='Inspect and run the toy alignment workflow')
    s=p.add_subparsers(dest='command',required=True)
    prep=s.add_parser('prepare'); prep.add_argument('data'); prep.add_argument('--output',default='artifacts/data.json'); prep.add_argument('--seed',type=int,default=42)
    run=s.add_parser('experiment'); run.add_argument('data'); run.add_argument('--output',default='artifacts/run.json'); run.add_argument('--seed',type=int,default=42); run.add_argument('--steps',type=int,default=100)
    ev=s.add_parser('evaluate'); ev.add_argument('checkpoint'); ev.add_argument('--split',choices=['validation','test'],default='test')
    args=p.parse_args()
    if args.command == 'prepare':
        rows=load(args.data); parts=split(rows,args.seed)
        obj={'schema_version':1,'source_sha256':digest(args.data),'seed':args.seed,'audit':audit(rows),'splits':parts}
        save_json(args.output,obj); print(json.dumps({'output':args.output,'audit':obj['audit'],'split_sizes':{k:len(v) for k,v in parts.items()}},indent=2))
    elif args.command == 'experiment':
        data=json.loads(Path(args.data).read_text(encoding='utf-8')); parts=data['splits']; train=parts['train']; val=parts['validation']
        w=train_reward(train); d=train_dpo(train); pp,v,metrics=train_ppo(train,w,seed=args.seed,steps=args.steps)
        obj={'schema_version':1,'kind':'toy_contextual_bandit','source_sha256':data['source_sha256'],'seed':args.seed,'data':data,'reward_weights':w,'dpo_weights':d,'ppo_weights':pp,'ppo_value':v,'ppo_training':metrics,'validation':{'reward':reward_metrics(val,w),'baseline':dpo_metrics(val,[0.0]*6),'dpo':dpo_metrics(val,d),'ppo':dpo_metrics(val,pp)}}
        save_json(args.output,obj); print(json.dumps(obj['validation'],indent=2)); print('checkpoint:',args.output)
    else:
        c=json.loads(Path(args.checkpoint).read_text(encoding='utf-8')); rows=c['data']['splits'][args.split]
        result={'split':args.split,'reward':reward_metrics(rows,c['reward_weights']),'baseline':dpo_metrics(rows,[0.0]*6),'dpo':dpo_metrics(rows,c['dpo_weights']),'ppo':dpo_metrics(rows,c['ppo_weights'])}
        print(json.dumps(result,indent=2))

if __name__ == '__main__': main()
