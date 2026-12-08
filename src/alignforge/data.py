"""Validated JSONL preferences and deterministic family-level splitting."""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def load(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if not line.strip(): continue
            r = json.loads(line)
            for key in ('prompt', 'chosen', 'rejected', 'family'):
                if not isinstance(r.get(key), str) or not r[key].strip():
                    raise ValueError(f'line {n}: {key} must be a nonempty string')
            if r['chosen'] == r['rejected']:
                raise ValueError(f'line {n}: identical responses')
            rows.append(r)
    if not rows: raise ValueError('empty dataset')
    return rows


def audit(rows):
    seen = set(); duplicates = 0; contradictions = 0
    for r in rows:
        key = (r['prompt'], r['chosen'], r['rejected'])
        duplicates += key in seen
        contradictions += (key[0], key[2], key[1]) in seen
        seen.add(key)
    return {'rows': len(rows), 'exact_duplicates': duplicates, 'contradictions': contradictions,
            'mean_length_difference': sum(len(r['chosen'])-len(r['rejected']) for r in rows)/len(rows)}


def split(rows, seed=42):
    families = sorted({r['family'] for r in rows})
    if len(families) < 3: raise ValueError('at least three prompt families are required')
    random.Random(seed).shuffle(families)
    n = len(families); ntest = max(1, n//5); nval = max(1, n//5)
    assignment = {f: ('test' if i < ntest else 'validation' if i < ntest+nval else 'train') for i, f in enumerate(families)}
    out = defaultdict(list)
    for row in rows: out[assignment[row['family']]].append(row)
    # Identical prompts must never cross partitions even if mislabeled as different families.
    partitions = {}
    for part, items in out.items():
        for r in items:
            p = r['prompt'].strip().casefold()
            if p in partitions and partitions[p] != part: raise ValueError('prompt contamination across families')
            partitions[p] = part
    return dict(out)


def save_json(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
