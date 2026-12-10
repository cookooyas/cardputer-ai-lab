"""Build a proportional subset of V3, train with the existing engine, then evaluate.
No downloads or changes to V3. Run from the repository root.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

TRAINING = Path(__file__).resolve().parents[1]
ROOT = TRAINING.parent
sys.path.insert(0, str(TRAINING))
from dialogue_tokenizer import DialogueTokenizer


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def parameter_count(dim, hidden, layers, vocab):
    return layers*(4*dim*dim+2*dim*hidden+hidden+5*dim)+vocab*(2*dim+1)


def verify_dataset(root):
    m=read_json(root/'metadata.json')
    if m['format']!='cardputer-dialogue-v3':
        raise ValueError('Expected V3 dataset format')
    if sha(root/'tokenizer.json')!=m['tokenizer_sha256']:
        raise ValueError('Tokenizer checksum mismatch')
    for name in ('train','validation','test'):
        if sha(root/(name+'.jsonl'))!=m['splits'][name]['sha256']:
            raise ValueError('Dataset checksum mismatch: '+name)
    return m


def quotas(counts, total):
    n=sum(counts.values())
    if not 0<total<=n: raise ValueError('Invalid subset size')
    # Largest remainder, exact total, deterministic tie-break.
    out={k:v*total//n for k,v in counts.items()}
    for k in sorted(counts,key=lambda k:(-(counts[k]*total%n),k))[:total-sum(out.values())]:
        out[k]+=1
    return out


def subset(rows, total, seed):
    groups=defaultdict(list); counts=Counter()
    for row in rows:
        groups[row['source']].append(row); counts[row['source']]+=len(row['turns'])
    targets=quotas(counts,total); rng=random.Random(seed); out=[]
    for source in sorted(groups):
        pool=groups[source]; rng.shuffle(pool); remain=targets[source]
        for row in pool:
            if not remain: break
            # Preserve whole segments where possible, only trim last segment's tail.
            turns=row['turns'][:remain]
            out.append(dict(row,turns=turns)); remain-=len(turns)
        if remain: raise AssertionError('Source quota unmet')
    rng.shuffle(out)
    return out


def stats(rows,tok,context):
    lengths=[]; answers=0; sources=Counter(); questions=Counter(); replies=Counter()
    for row in rows:
        sources[row['source']]+=len(row['turns'])
        for q,a in row['turns']:
            qids,aids=tok.encode(q),tok.encode(a)
            if tok.decode(qids)!=q or tok.decode(aids)!=a: raise ValueError('BPE roundtrip failure')
            n=len(qids)+len(aids)+3
            if n>context: raise ValueError('Context overflow')
            lengths.append(n); answers+=len(aids)+1; questions[q]+=1; replies[a]+=1
    lengths.sort()
    if not lengths: raise ValueError('Empty subset')
    return dict(turns=len(lengths),segments=len(rows),source_turns=dict(sources),answer_tokens=answers,
                full_current_turn_tokens=sum(lengths),mean_turn_tokens=round(sum(lengths)/len(lengths),2),
                p95_turn_tokens=lengths[math.ceil(.95*len(lengths))-1],max_turn_tokens=lengths[-1],
                distinct_questions=len(questions),distinct_answers=len(replies),top_questions=questions.most_common(15),top_answers=replies.most_common(15))


def prepare(source,out,total,seed):
    source=source.resolve(); out=out.resolve()
    if source==out or source in out.parents or out in source.parents:
        raise ValueError('Use an independent output directory')
    m=verify_dataset(source)
    provenance=dict(parent_train_sha256=m['splits']['train']['sha256'],parent_manifest_sha256=sha(source/'metadata.json'),
                    turns=total,seed=seed,sampling='source-proportional randomized segments, final segment prefix only')
    if out.exists():
        existing=verify_dataset(out)
        if existing.get('quick_subset')!=provenance: raise ValueError('Existing subset differs; use another --data-dir')
        for name in ('validation','test'):
            if existing['splits'][name]['sha256']!=m['splits'][name]['sha256']: raise ValueError('Held-out mismatch')
        if existing['tokenizer_sha256']!=m['tokenizer_sha256']: raise ValueError('Tokenizer mismatch')
        return existing
    rows=[json.loads(line) for line in (source/'train.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    if sum(len(r['turns']) for r in rows)!=m['splits']['train']['turns']: raise ValueError('Train count mismatch')
    chosen=subset(rows,total,seed); tok=DialogueTokenizer(**read_json(source/'tokenizer.json'))
    report=stats(chosen,tok,m['context'])
    if report['turns']!=total: raise AssertionError('Subset count mismatch')
    out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.quick-',dir=out.parent))
    try:
        for name in ('validation.jsonl','test.jsonl','tokenizer.json'):
            shutil.copyfile(source/name,stage/name)
        with (stage/'train.jsonl').open('w',encoding='utf-8',newline='\n') as f:
            for row in chosen: f.write(json.dumps(row,ensure_ascii=True)+'\n')
        report['sha256']=sha(stage/'train.jsonl')
        m['splits']['train']=report; m['quick_subset']=provenance
        m['sampling']=provenance['sampling']; m['tokenizer_training']='Frozen parent V3 tokenizer (may include unselected parent training text, no held-out text by parent design)'
        m.pop('filter_counts',None) # Parent filtering counts are not subset counts.
        write_json(stage/'metadata.json',m)
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True); raise
    return read_json(out/'metadata.json')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'datasets/dialogue_v3')
    p.add_argument('--data-dir',type=Path,default=ROOT/'datasets/dialogue_quick')
    p.add_argument('--run-dir',type=Path,default=ROOT/'model_artifacts/dialogue_quick')
    p.add_argument('--eval-dir',type=Path,default=ROOT/'model_artifacts/dialogue_quick_eval')
    p.add_argument('--epochs',type=int,default=3,help='Total epochs, including completed epochs on resume')
    p.add_argument('--train',type=int,default=12650)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--assistant-only',action='store_true')
    a=p.parse_args()
    if a.epochs<1 or a.train<1 or not math.isfinite(a.lr) or a.lr<.00005: p.error('Invalid epochs/train/lr')
    run=a.run_dir.resolve(); original=ROOT/'model_artifacts/dialogue_bpe_v3'
    if run==original or original in run.parents or run in original.parents: p.error('Use a separate quick run directory')
    if not a.prepare_only and run.exists() and any(run.iterdir()) and not a.resume: p.error('Run exists; choose --resume or another --run-dir')
    if a.resume and not (run/'latest.npz').is_file(): p.error('No latest checkpoint for resume')
    m=prepare(a.source,a.data_dir,a.train,a.seed)
    if (m['context'],m['vocab_size'])!=(128,1024): p.error('Quick profile requires V3 context=128/vocab=1024')
    params=parameter_count(32,64,2,1024); t=m['splits']['train']
    print(json.dumps(t,indent=2),flush=True)
    print(f'Quick profile: {params:,} parameters | {t["turns"]:,} turns | {t["full_current_turn_tokens"]/params:.3f} current-turn tokens/parameter',flush=True)
    if a.prepare_only: return
    cmd=[sys.executable,str(TRAINING/'train_dialogue_v3.py'),'--data-dir',str(a.data_dir.resolve()),'--run-dir',str(run),
         '--epochs',str(a.epochs),'--dim','32','--hidden','64','--heads','4','--layers','2','--context','128','--vocab-size','1024',
         '--lr',str(a.lr),'--seed',str(a.seed),'--save-every','1']
    if a.assistant_only: cmd+=['--assistant-only']
    if a.resume: cmd+=['--resume']
    subprocess.run(cmd,cwd=ROOT,check=True)
    checkpoints=sorted((run/'checkpoints').glob('epoch*.npz'))
    if not checkpoints: raise RuntimeError('No completed epoch checkpoints')
    subprocess.run([sys.executable,str(TRAINING/'evaluation/evaluate_dialogue.py'),'--data-dir',str(a.data_dir.resolve()),
                    '--output-dir',str(a.eval_dir.resolve()),'--checkpoint',*map(str,checkpoints)],cwd=ROOT,check=True)


if __name__=='__main__': main()
