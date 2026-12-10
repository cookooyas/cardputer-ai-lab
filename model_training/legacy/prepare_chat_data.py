"""Prepare short English multi-turn dialogs from cached HF Parquet files."""

# Legacy entry point: shared engine modules remain in model_training/.
import sys as _legacy_sys
from pathlib import Path as _LegacyPath
_legacy_sys.path.insert(1, str(_LegacyPath(__file__).resolve().parents[1]))

import argparse
import json
import random
from pathlib import Path
from prepare_tinystories import normalize_text

ROOT = Path(__file__).resolve().parents[2]
REPO = 'HuggingFaceTB/everyday-conversations-llama3.1-2k'
FILES = {s: f'data/{s}_sft-00000-of-00001.parquet' for s in ('train','test')}


def read_dialogs(path):
    import pyarrow.parquet as pq
    result = []
    for batch in pq.ParquetFile(path).iter_batches(columns=['messages']):
        for messages in batch.column(0).to_pylist():
            if not isinstance(messages, list):
                continue
            pairs = []
            user = None
            for m in messages:
                if not isinstance(m, dict) or not isinstance(m.get('content'), str):
                    user = None
                    continue
                text = normalize_text(m['content'])
                if m.get('role') == 'user':
                    user = text
                elif m.get('role') == 'assistant':
                    if user and text:
                        pairs.append([user, text])
                    user = None
                else:
                    user = None
            if pairs:
                result.append(pairs)
    return result


def dedup_dialogs(dialogs, seen):
    out = []
    for d in dialogs:
        key = tuple(map(tuple, d))
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=ROOT/'datasets/chat')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    from huggingface_hub import hf_hub_download
    raw = ROOT/'datasets/chat_raw'
    paths = {}
    for split, filename in FILES.items():
        local = raw/filename
        paths[split] = local if local.is_file() else Path(hf_hub_download(
            repo_id=REPO, repo_type='dataset', filename=filename,
            local_dir=str(raw), local_files_only=args.offline))
    seen = set()
    test = dedup_dialogs(read_dialogs(paths['test']), seen)
    train = dedup_dialogs(read_dialogs(paths['train']), seen)
    random.Random(args.seed).shuffle(train)
    n = max(1, round(len(train)*0.1))
    splits = {'train':train[n:], 'validation':train[:n], 'test':test}
    if any(not d for d in splits.values()):
        raise ValueError('Empty dialogue split')
    args.output.mkdir(parents=True, exist_ok=True)
    for name, dialogs in splits.items():
        dest = args.output/(name+'.jsonl')
        tmp = dest.with_suffix('.tmp')
        with tmp.open('w', encoding='utf-8') as f:
            for turns in dialogs:
                f.write(json.dumps({'turns':turns}, ensure_ascii=True)+'\n')
        tmp.replace(dest)
        print(f'{name}: {len(dialogs)} conversations, {sum(map(len, dialogs))} pairs')
    (args.output/'metadata.json').write_text(json.dumps(dict(source=REPO, license='Apache-2.0', seed=args.seed, files=FILES, split='whole conversations; validation held out from train_sft'), indent=2), encoding='utf-8')

if __name__ == '__main__':
    main()
