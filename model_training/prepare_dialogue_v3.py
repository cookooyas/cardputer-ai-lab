"""Build dialogue-only V3. Uses existing Cardputer BPE and JSONL schema.
No remote inference, no model training, no mutation of previous data.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import tempfile

from dialogue_tokenizer import DialogueTokenizer
from prepare_dialogue_data import normalize

ROOT = Path(__file__).resolve().parents[1]
SODA = 'allenai/soda'
EVERYDAY = 'AIMadeSimpleResearch/simple-everyday-conversations'
FILES = {SODA: {'train': 'train.parquet', 'validation': 'valid.parquet', 'test': 'test.parquet'},
         EVERYDAY: {'train': 'data/train-00000-of-00001.parquet',
                    'validation': 'data/validation-00000-of-00001.parquet'}}
LICENSES = {SODA: 'CC-BY-4.0', EVERYDAY: 'Apache-2.0'}
SPLITS = ('test', 'validation', 'train')


def dump(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=True), encoding='utf-8')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def stable(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], 'big')


def cache_sources(cache, offline):
    from huggingface_hub import HfApi, hf_hub_download
    cache.mkdir(parents=True, exist_ok=True)
    lock = cache / 'sources.json'
    if lock.exists():
        manifest = json.loads(lock.read_text(encoding='utf-8'))
    else:
        if offline: raise ValueError('Offline mode requires cache/sources.json from a prior download')
        manifest = {}
        for repo, files in FILES.items():
            info = HfApi().dataset_info(repo)
            names = {s.rfilename for s in info.siblings}
            if not info.sha or not set(files.values()) <= names:
                raise ValueError(f'Unexpected remote files in {repo}: {sorted(names)}')
            manifest[repo] = {'revision': info.sha, 'files': files, 'license': LICENSES[repo]}
        dump(lock, manifest)
    paths = {}
    for repo, files in FILES.items():
        entry = manifest[repo]
        if entry['files'] != files: raise ValueError('Source manifest file layout mismatch')
        local = cache / repo / entry['revision']
        paths[repo] = {}
        for split, filename in files.items():
            target = local / filename
            if not target.is_file():
                if offline: raise FileNotFoundError(target)
                print('Downloading', repo, filename, flush=True)
                target = Path(hf_hub_download(repo_id=repo, repo_type='dataset', filename=filename,
                                               revision=entry['revision'], local_dir=str(local)))
            sha = digest(target)
            hashes = entry.setdefault('sha256', {})
            if filename in hashes and hashes[filename] != sha: raise ValueError(f'Cache checksum mismatch: {target}')
            hashes[filename] = sha
            paths[repo][split] = target
            dump(lock, manifest)
    return paths, manifest


def rows(path, columns, seed):
    import pyarrow.parquet as pq
    file = pq.ParquetFile(path)
    if not set(columns) <= set(file.schema_arrow.names):
        raise ValueError(f'{path}: expected {columns}; found {file.schema_arrow.names}')
    rng = random.Random(seed)
    order = list(range(file.num_row_groups)); rng.shuffle(order)
    for group in order:
        offset = 0
        for batch in file.iter_batches(row_groups=[group], columns=columns, batch_size=1024):
            block = list(enumerate(batch.to_pylist(), offset)); offset += len(block)
            rng.shuffle(block)
            for idx, row in block:
                yield f'{group}:{idx}', row


def soda_pairs(row):
    d, s = row['dialogue'], row['speakers']
    if not isinstance(d, list) or not isinstance(s, list) or len(d) < 2: return None
    # Do not infer roles from a speaker roster; require explicit aligned turns.
    if len(s) != len(d) or any(not isinstance(x,str) or not x for x in s): return None
    if len(set(s)) != 2 or any(s[i] != s[i%2] for i in range(len(s))): return None
    return list(zip(d[::2], d[1::2]))


def everyday_pairs(row):
    m = row['messages']
    if not isinstance(m, list) or len(m) < 2: return None
    if any(not isinstance(x, dict) or x.get('role') != ('user' if i%2 == 0 else 'assistant')
           for i,x in enumerate(m)): return None
    return [(u.get('content'), a.get('content')) for u,a in zip(m[::2], m[1::2])]


# Conservative heuristics; not a factual/safety or English-language classifier.
BAD = re.compile(r'https?://|www\.|```|\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b|<\/?(?:user|assistant|bos|eos)>', re.I)
GENERIC = re.compile(r"^(?:sure[!, .]*|of course[!, .]*|i(?:'d| would) be happy to help[!. ]*|i(?:'m| am) ready to help[!. ]*)$", re.I)


def clean(q, a):
    if not isinstance(q, str) or not isinstance(a, str): return None, 'non_string'
    if BAD.search(q) or BAD.search(a): return None, 'url_email_code_or_role'
    # Reject substantial non-Latin text rather than silently deleting it.
    for t in (q, a):
        letters = [c for c in t if c.isalpha()]
        if letters and sum(c.isascii() for c in letters)/len(letters) < .85: return None, 'non_ascii_letters'
    q,a = normalize(q),normalize(a)
    if not (1 <= len(q) <= 240 and 1 <= len(a) <= 320): return None, 'char_length'
    if not re.search('[a-z0-9]', q) or not re.search('[a-z0-9]', a): return None, 'empty_content'
    if len(q) >= 20 and GENERIC.fullmatch(a): return None, 'generic_reply'
    return (q,a), None


def pair_key(pair):
    # Normalized punctuation/space variants, not semantic or fuzzy deduplication.
    return tuple(' '.join(re.findall(r'[a-z0-9]+', x)) for x in pair)


@dataclass
class Record:
    source: str
    group: str
    origin: str
    turns: list


class Pool:
    def __init__(self):
        self.owners = {}; self.pairs = set(); self.stats = Counter()
        self.data = {s: {k: [] for k in ('soda', 'everyday', 'local')} for s in SPLITS}

    def add(self, split, source, group, origin, raw, limit):
        if self.owners.get(group, split) != split:
            self.stats[f'{split}/{source}/group_overlap'] += 1; return 0
        if not raw:
            self.stats[f'{split}/{source}/bad_dialogue'] += 1; return 0
        kept = 0; segment = []
        def finish():
            if segment:
                self.data[split][source].append(Record(source,group,origin,list(segment)))
                segment.clear()
        for q,a in raw:
            if kept >= limit: break
            p,reason = clean(q,a)
            key = pair_key(p) if p else None
            if p and key in self.pairs: reason='duplicate_pair'; p=None
            if not p:
                self.stats[f'{split}/{source}/{reason}'] += 1; finish(); continue
            self.pairs.add(key); self.owners[group] = split
            segment.append(p); kept += 1
        finish()
        self.stats[f'{split}/{source}/candidate_turns'] += kept
        return kept


def public_pool(pool, paths, split, source, limit, seed):
    if not limit: return
    repo = SODA if source == 'soda' else EVERYDAY
    original = split if repo == SODA or split == 'train' else 'validation'
    cols = ['dialogue','speakers','original_index'] if repo == SODA else ['messages']
    n=0
    for idx,row in rows(paths[repo][original], cols, seed+stable(repo+original)):
        group=f'{repo}:{original}:{idx}'
        if repo == SODA and row['original_index'] is not None:
            group=f'{repo}:atomic:{row["original_index"]}'
        if repo == EVERYDAY and split != 'train':
            # Separate source validation into validation/test by full dialogue ID.
            if ('test' if stable(group+str(seed))%2 else 'validation') != split: continue
        raw = soda_pairs(row) if repo == SODA else everyday_pairs(row)
        n += pool.add(split,source,group,f'{repo}/{original}/{idx}',raw,limit-n)
        if n >= limit: break
    print(f'Candidate pool {split}/{source}: {n:,}/{limit:,} turns',flush=True)


# A small, intentionally capped, original factual supplement. Variants of a fact
# stay in one split. No claims of a large independent knowledge corpus.
FACTS = {
    'color': [('the sky on a clear day','blue'),('fresh grass','green'),('a ripe banana','yellow'),('fresh snow','white'),('coal','black'),('a ripe tomato','red'),('a carrot','orange'),('milk','white'),('a lemon','yellow'),('a purple grape','purple'),('a ripe strawberry','red'),('a ripe orange','orange')],
    'sound': [('dog','bark'),('cat','meow'),('cow','moo'),('duck','quack'),('sheep','bleat'),('horse','neigh'),('pig','oink'),('lion','roar'),('frog','croak'),('owl','hoot'),('bee','buzz'),('wolf','howl')],
    'opposite': [('hot','cold'),('big','small'),('up','down'),('left','right'),('fast','slow'),('open','closed'),('happy','sad'),('light','dark'),('old','young'),('wet','dry'),('near','far'),('full','empty'),('early','late'),('clean','dirty'),('hard','soft'),('long','short'),('high','low'),('inside','outside'),('front','back'),('day','night')],
    'general': [('what do plants need to grow?','plants need light, water, and nutrients.'),('what do fish use to breathe underwater?','most fish use gills.'),('what is python?','python is a programming language.'),('how many days are in a week?','there are seven days in a week.'),('how many months are in a year?','there are twelve months in a year.'),('what planet do we live on?','we live on earth.'),('what is the largest ocean?','the pacific ocean is the largest.'),('what do bees make?','bees make honey.'),('what is frozen water called?','frozen water is called ice.'),('what does a thermometer measure?','it measures temperature.'),('what is a triangle?','a triangle has three sides.'),('what is a square?','a square has four equal sides and four right angles.')]
}


def local_groups():
    for topic, facts in FACTS.items():
        for x,y in facts:
            if topic=='color': pairs=[(f'what color is {x}?',f'{x} is usually {y}.'),(f'can you tell me the color of {x}?',f'it is usually {y}.')]
            elif topic=='sound': pairs=[(f'what sound does a {x} make?',f'a {x} can {y}.'),(f'how does a {x} sound?',f'it can {y}.')]
            elif topic=='opposite': pairs=[(f'what is the opposite of {x}?',f'the opposite of {x} is {y}.'),(f'give me an antonym for {x}.',f'{y}.')]
            else: pairs=[(x,y)]
            yield f'local:{topic}:{x}', [[p] for p in pairs]
    for op in ('plus','minus','times'):
        for a in range(11):
            for b in range(11):
                if op=='minus' and a<b: continue
                if op!='minus' and a>b: continue
                result = a+b if op=='plus' else a-b if op=='minus' else a*b
                pairs=[(f'what is {a} {op} {b}?',f'the answer is {result}.'),(f'calculate {a} {op} {b}.',f'{result}.')]
                yield f'local:math:{op}:{a}:{b}', [[p] for p in pairs]
    # Explicit assistant identity belongs only in training, not a held-out test.
    yield 'local:identity', [[('what is your name?','my name is cardputer.')],[('who are you?','i am cardputer, a small language model.')],[('are you a person?','no, i am a language model.')],[('what should i call you?','you can call me cardputer.')]]


def local_pool(pool, split, seed):
    for group, dialogs in local_groups():
        k=stable(group+str(seed))%100
        assigned='train' if group=='local:identity' or k>=20 else 'test' if k<10 else 'validation'
        if assigned != split: continue
        for i, d in enumerate(dialogs): pool.add(split,'local',group,f'{group}:{i}',d,len(d))


def count(records): return sum(len(r.turns) for r in records)


def fit_records(records, tok, context, stats, label):
    result=[]
    for r in records:
        segment=[]
        for q,a in r.turns:
            # Exact rule used by train_dialogue_numpy.examples: 3 role/end tokens;
            # BOS is added before shifting input/target, so current <= context.
            if len(tok.encode(q))+len(tok.encode(a))+3 > context:
                stats[label+'/token_length'] += 1
                if segment: result.append(Record(r.source,r.group,r.origin,segment)); segment=[]
            else: segment.append((q,a))
        if segment: result.append(Record(r.source,r.group,r.origin,segment))
    return result


def take(records, n):
    result=[]; rem=[]; left=n
    for r in records:
        if left<=0: rem.append(r); continue
        if len(r.turns)<=left: result.append(r); left-=len(r.turns)
        else:
            result.append(Record(r.source,r.group,r.origin,r.turns[:left])); rem.append(Record(r.source,r.group,r.origin,r.turns[left:])); left=0
    return result,rem


def select(pool,tok,args):
    selected={}
    for split,target in [('test',args.test),('validation',args.validation),('train',args.train)]:
        rng=random.Random(args.seed+stable(split)); fitting={}
        for source, records in pool.data[split].items():
            fitting[source]=fit_records(records,tok,args.context,pool.stats,f'{split}/{source}')
            rng.shuffle(fitting[source])
        result=[]
        # Aim for 30% assistant conversations and up to 3% original facts;
        # fill any shortage with SODA, then remaining everyday examples.
        for source,quota in [('local',max(1,int(target*.03))),('everyday',round(target*.30)),('soda',target)]:
            chosen,fitting[source]=take(fitting[source],min(quota,target-count(result)))
            result.extend(chosen)
        if count(result)<target:
            chosen,_=take(fitting['everyday'],target-count(result)); result.extend(chosen)
        if count(result)!=target: raise ValueError(f'{split}: only {count(result):,}/{target:,} fitting turns. Increase --pool-factor, or lower target; no output published.')
        rng.shuffle(result); selected[split]=result
        print(f'{split}: {count(result):,} usable turns / {len(result):,} segments',flush=True)
    return selected


def verify_and_write(selected,tok,args,manifest,stats):
    all_pairs=set(); all_groups={}; report={}; out=args.output
    if out.exists(): raise FileExistsError(f'Output already exists: {out}; use a new --output')
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=out.name+'.staging-',dir=out.parent))
    try:
        for split,records in selected.items():
            source=Counter(); lengths=[]; replies=Counter(); questions=Counter(); answer_tokens=0; full_tokens=0
            with (stage/(split+'.jsonl')).open('w',encoding='utf-8') as f:
                for r in records:
                    if all_groups.setdefault(r.group,split)!=split: raise AssertionError('group leakage')
                    source[r.source]+=len(r.turns)
                    for q,a in r.turns:
                        k=pair_key((q,a))
                        if k in all_pairs: raise AssertionError('duplicate pair')
                        all_pairs.add(k)
                        qids,aids=tok.encode(q),tok.encode(a)
                        if tok.decode(qids)!=q or tok.decode(aids)!=a: raise AssertionError('BPE roundtrip')
                        n=len(qids)+len(aids)+3
                        if n>args.context: raise AssertionError('context overflow')
                        lengths.append(n); answer_tokens+=len(aids)+1; full_tokens+=n; replies[a]+=1; questions[q]+=1
                    f.write(json.dumps({'turns':r.turns,'source':r.source,'group':r.group,'origin':r.origin},ensure_ascii=True)+'\n')
            lengths.sort()
            report[split]=dict(turns=len(lengths),segments=len(records),source_turns=dict(source),
                answer_tokens=answer_tokens,full_current_turn_tokens=full_tokens,
                mean_turn_tokens=round(sum(lengths)/len(lengths),2),p95_turn_tokens=lengths[math.ceil(.95*len(lengths))-1],
                max_turn_tokens=max(lengths),top_answers=replies.most_common(15),top_questions=questions.most_common(15),distinct_questions=len(questions),distinct_answers=len(replies),sha256=digest(stage/(split+'.jsonl')))
        # Stratified human review samples; not intended as independent evaluation data.
        with (stage/'audit_samples.jsonl').open('w',encoding='utf-8') as f:
            for split,records in selected.items():
                rng=random.Random(args.seed+stable('audit:'+split))
                for source in ('soda','everyday','local'):
                    candidates=[r for r in records if r.source==source]
                    for r in rng.sample(candidates,min(30,len(candidates))):
                        f.write(json.dumps({'split':split,'source':source,'origin':r.origin,'turns':r.turns},ensure_ascii=True)+'\n')
        dump(stage/'tokenizer.json',tok.metadata())
        dump(stage/'metadata.json',dict(format='cardputer-dialogue-v3',seed=args.seed,context=args.context,
            vocab_size=len(tok.vocab),tokenizer_sha256=digest(stage/'tokenizer.json'),sources=manifest,
            splits=report,filter_counts=dict(stats),sampling='seeded row-group/batch shuffle, source quotas with disclosed fallback; not globally uniform',
            tokenizer_training='training candidate pool only, excluding all held-out candidate groups/pairs; sampled before final token-length selection',
            limitations='heuristic normalization/filtering, punctuation-level dedup only; social dialogues role-mapped, not verified factual/assistant behavior; local facts small and templated'))
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True); raise
    print(json.dumps(report,indent=2),flush=True)
    print('Published:',out,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=int,default=120000); p.add_argument('--validation',type=int,default=2000); p.add_argument('--test',type=int,default=2000)
    p.add_argument('--context',type=int,default=128); p.add_argument('--vocab-size',type=int,default=1024)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--pool-factor',type=float,default=2.0)
    p.add_argument('--tokenizer-turns',type=int,default=40000)
    p.add_argument('--cache',type=Path,default=ROOT/'datasets/dialogue_v3_raw'); p.add_argument('--output',type=Path,default=ROOT/'datasets/dialogue_v3')
    p.add_argument('--offline',action='store_true'); args=p.parse_args()
    if min(args.train,args.validation,args.test,args.tokenizer_turns)<1 or args.context<16 or args.vocab_size<73 or not math.isfinite(args.pool_factor) or args.pool_factor<1: p.error('Invalid configuration')
    if args.output.exists(): p.error('Output exists; choose a new path')
    paths,manifest=cache_sources(args.cache,args.offline); pool=Pool()
    for split,target in [('test',args.test),('validation',args.validation),('train',args.train)]:
        local_pool(pool,split,args.seed)
        public_pool(pool,paths,split,'everyday',math.ceil(target*.40*args.pool_factor),args.seed)
        public_pool(pool,paths,split,'soda',math.ceil(target*args.pool_factor),args.seed)
    # All held-out candidate groups and pairs were registered before training.
    sample_rng=random.Random(args.seed); pairs=[p for records in pool.data['train'].values() for r in records for p in r.turns]
    if not pairs: raise ValueError('No training candidates')
    sample_rng.shuffle(pairs); pairs=pairs[:args.tokenizer_turns]
    print(f'BPE training on {len(pairs):,} train-only candidate turns',flush=True)
    tok=DialogueTokenizer.train((text for pair in pairs for text in pair),args.vocab_size)
    if len(tok.vocab)!=args.vocab_size: print(f'Warning: BPE actual size {len(tok.vocab)}',flush=True)
    selected=select(pool,tok,args); verify_and_write(selected,tok,args,manifest,pool.stats)


if __name__=='__main__': main()
