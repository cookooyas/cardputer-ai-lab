"""Download dialogue-only corpora and create disjoint JSONL splits."""
import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVERYDAY = 'HuggingFaceTB/everyday-conversations-llama3.1-2k'
SMOL = 'HuggingFaceTB/smol-smoltalk'


def normalize(text):
    text = text.translate(str.maketrans({'‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '-'}))
    text = unicodedata.normalize('NFKD', text.lower()).encode('ascii', 'ignore').decode('ascii')
    return ' '.join(''.join(c if 32 <= ord(c) <= 126 else ' ' for c in text).split())


def download(repo, filename, offline):
    from huggingface_hub import hf_hub_download
    local = ROOT / 'datasets/dialogue_raw' / repo.split('/')[-1]
    return Path(hf_hub_download(repo_id=repo, repo_type='dataset', filename=filename,
                               local_dir=str(local), local_files_only=offline))


def iter_dialogues(path, smol=False):
    import pyarrow.parquet as pq
    columns = ['messages', 'source'] if smol else ['messages']
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
        for row in batch.to_pylist():
            # Avoid long specialist tasks and system-prompt dependent examples.
            if smol and row['source'] != 'smol-magpie-ultra-short':
                continue
            messages = row['messages']
            if not messages or any(m.get('role') not in ('user', 'assistant') for m in messages):
                continue
            pairs = []
            for i in range(0, len(messages)-1, 2):
                u, a = messages[i:i+2]
                if u.get('role') != 'user' or a.get('role') != 'assistant':
                    break
                if not isinstance(u.get('content'), str) or not isinstance(a.get('content'), str):
                    break
                q, r = normalize(u['content']), normalize(a['content'])
                # Keep short complete turns, never invent endings by truncation.
                if not (1 <= len(q) <= 180 and 1 <= len(r) <= 320):
                    break
                if smol and re.search(r'\b(write|tell|create|generate|continue)\b.{0,40}\b(story|poem|fiction|fairy tale)\b', q):
                    break
                if smol and ('```' in q or '```' in r):
                    break
                pairs.append([q,r])
            if pairs:
                yield pairs


def collect(iterable, seen, limit=None):
    result = []
    for dialogue in iterable:
        keys = [tuple(p) for p in dialogue]
        # Entire dialogues are kept together, and exact pairs never cross splits.
        if any(k in seen for k in keys) or len(set(keys)) != len(keys):
            continue
        seen.update(keys)
        result.append(dialogue)
        if limit is not None and len(result) >= limit:
            break
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--extra', type=int, default=10000, help='Maximum extra Smol-SmolTalk train dialogues')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path, default=ROOT/'datasets/dialogue')
    args = p.parse_args()
    if args.extra < 0: p.error('--extra must be nonnegative')
    seen = set()
    paths = {}
    def get(repo, filename):
        path = download(repo,filename,args.offline)
        paths[repo+'/'+filename] = str(path)
        print('Source:',path,flush=True)
        return path
    test = collect(iter_dialogues(get(EVERYDAY,'data/test_sft-00000-of-00001.parquet')),seen)
    train = collect(iter_dialogues(get(EVERYDAY,'data/train_sft-00000-of-00001.parquet')),seen)
    rng = random.Random(args.seed)
    rng.shuffle(train)
    n = max(1, round(len(train)*0.1))
    val, train = train[:n], train[n:]
    everyday_count = len(train)
    extra = []
    if args.extra:
        # One shard first; additional shards only if needed. Do not mix source test into training.
        for i in range(4):
            file = f'data/train-{i:05d}-of-00004.parquet'
            extra.extend(collect(iter_dialogues(get(SMOL,file),True),seen,args.extra-len(extra)))
            print(f'Extra accepted: {len(extra)}/{args.extra}',flush=True)
            if len(extra) >= args.extra: break
        # Add a separately sourced held-out set; train/val already excluded exact duplicate pairs.
        test.extend(collect(iter_dialogues(get(SMOL,'data/test-00000-of-00001.parquet'),True),seen,300))
    rng.shuffle(extra)
    if len(extra)>=10:
        k=max(1,round(len(extra)*0.05))
        val.extend(extra[:k]); extra=extra[k:]
    train.extend(extra); rng.shuffle(train)
    splits = {'train':train,'validation':val,'test':test}
    if any(not v for v in splits.values()): raise ValueError('Empty split after filtering')
    args.output.mkdir(parents=True,exist_ok=True)
    for name, rows in splits.items():
        path = args.output/(name+'.jsonl'); tmp=path.with_suffix('.tmp')
        with tmp.open('w',encoding='utf-8') as f:
            for turns in rows: f.write(json.dumps({'turns':turns},ensure_ascii=True)+'\n')
        tmp.replace(path)
        print(f'{name}: {len(rows)} dialogues | {sum(map(len,rows))} pairs',flush=True)
    (args.output/'metadata.json').write_text(json.dumps(dict(sources=[EVERYDAY]+([SMOL] if args.extra else []),
        seed=args.seed, everyday_train=everyday_count, extra_train=len(extra), paths=paths,
        filtering='short complete user/assistant turns; exact pair dedup; source/length heuristic',
        counts={k:len(v) for k,v in splits.items()}),indent=2),encoding='utf-8')

if __name__=='__main__': main()
