"""Read-only evaluation of existing V3 dialogue inference checkpoints."""
import argparse
import sys
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialogue_tokenizer import BOS, USER, ASSISTANT, EOS
from prepare_dialogue_data import normalize

ROOT = Path(__file__).resolve().parents[2]
BANK_VERSION = 'dialogue-eval-1'

# (ID, category, prompt, exact acceptable answers or None, scripted prior turns)
# Closed answers use intentionally conservative full-string matching, not keyword matching.
CASES = [
    ('G01','greeting','hi',None,()),
    ('G02','greeting','how are you today?',None,()),
    ('G03','greeting','goodbye',None,()),
    ('G04','greeting','thank you very much.',None,()),
    ('D01','daily','what is your favorite food?',None,()),
    ('D02','daily','i lost my phone yesterday.',None,()),
    ('D03','daily','do you like dogs?',None,()),
    ('D04','daily','the weather is nice today.',None,()),
    ('D05','daily','do you want to go to the park?',None,()),
    ('D06','daily',"i am hungry. let's eat something.",None,()),
    ('E01','emotion','i am very sad today.',None,()),
    ('E02','emotion','i passed my exam today!',None,()),
    ('E03','emotion','i am worried about tomorrow.',None,()),
    ('I01','identity','are you a human?',None,()),
    ('I02','identity','what are you?',None,()),
    ('I03','identity','can you speak korean?',None,()),
    ('K01','knowledge','what color is the sky on a clear day?',('blue','the sky is blue','it is blue',"it's blue",'usually blue','the sky is usually blue'),()),
    ('K02','knowledge','what color is fresh grass?',('green','grass is green','fresh grass is green','it is green',"it's green"),()),
    ('K03','knowledge','what sound does a cat make?',('meow','a cat meows','cats meow','a cat says meow','a cat makes a meow sound'),()),
    ('K04','knowledge','what is the opposite of hot?',('cold','the opposite of hot is cold','it is cold',"it's cold"),()),
    ('K05','knowledge','how many days are in a week?',('7','seven','7 days','seven days','there are seven days in a week','there are 7 days in a week'),()),
    ('K06','knowledge','what planet do we live on?',('earth','the earth','we live on earth','we live on the earth'),()),
    ('M01','math','what is 2 plus 3?',('5','five','the answer is 5','the answer is five','2 plus 3 is 5','2 + 3 = 5','it is 5',"it's 5"),()),
    ('M02','math','what is 4 minus 1?',('3','three','the answer is 3','the answer is three','4 minus 1 is 3','4 - 1 = 3','it is 3',"it's 3"),()),
    ('M03','math','what is 3 times 2?',('6','six','the answer is 6','the answer is six','3 times 2 is 6','3 * 2 = 6','it is 6',"it's 6"),()),
    ('M04','math','which is bigger, 2 or 8?',('8','eight','8 is bigger','eight is bigger','8 is bigger than 2','eight is bigger than two'),()),
    ('C01','recall','what is my name?',('tom','your name is tom',"you're tom",'you are tom'),(('my name is tom.','nice to meet you.'),)),
    ('C02','recall','what is my name?',('lisa','your name is lisa',"you're lisa",'you are lisa'),(('my name is lisa.','nice to meet you.'),)),
    ('C03','recall',"what is my dog's name?",('max',"your dog's name is max",'your dog is named max','max is your dog'),(('my dog is named max.','that is nice.'),)),
    ('C04','recall',"what is my dog's name?",('rex',"your dog's name is rex",'your dog is named rex','rex is your dog'),(('my dog is named rex.','that is nice.'),)),
    ('C05','recall','what color is my bag?',('red','your bag is red','it is red',"it's red"),(('my bag is red.','okay.'),)),
    ('C06','recall','what color is my bag?',('blue','your bag is blue','it is blue',"it's blue"),(('my bag is blue.','okay.'),)),
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical(text):
    return re.sub(r'[.!?]+$', '', normalize(text).strip()).strip()


def exact_match(text, allowed):
    return None if allowed is None else canonical(text) in {canonical(a) for a in allowed}


def repeat_ratio(ids, n=3):
    grams = [tuple(ids[i:i+n]) for i in range(len(ids)-n+1)]
    return (len(grams)-len(set(grams)))/len(grams) if grams else 0.0


def load_validation(data_dir, tok):
    path = data_dir/'validation.jsonl'
    digest = sha(path)
    meta = json.loads((data_dir/'metadata.json').read_text(encoding='utf-8'))
    if digest != meta['splits']['validation']['sha256']:
        raise ValueError('Validation dataset checksum mismatch')
    tp = data_dir/'tokenizer.json'
    if sha(tp) != meta['tokenizer_sha256']:
        raise ValueError('Dataset tokenizer checksum mismatch')
    if json.loads(tp.read_text(encoding='utf-8')) != json.loads(json.dumps(tok.metadata())):
        raise ValueError('Checkpoint and dataset tokenizers differ')
    dialogs = []
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                turns = [(normalize(q),normalize(a)) for q,a in json.loads(line)['turns']]
                if turns: dialogs.append(turns)
    if sum(map(len,dialogs)) != meta['splits']['validation']['turns']:
        raise ValueError('Validation count mismatch')
    return dialogs, digest


def matched_pairs(dialogs, tok, context, limit, seed):
    """Use only the first turn of each segment, no prior history.
    Match question token lengths; preserve answer tokens and all positions.
    Donor reuse allowed; distractors are not asserted to be incorrect answers.
    """
    groups=defaultdict(list)
    for i,d in enumerate(dialogs):
        q,a=d[0]; qi=tok.encode(q); ai=tok.encode(a)+[EOS]
        if len(qi)+len(ai)+2<=context:
            groups[len(qi)].append((i,q,a,qi,ai))
    rng=random.Random(seed); eligible=[]
    for size in sorted(groups):
        group=groups[size]
        for row in group:
            others=[r for r in group if r[0]!=row[0] and r[3]!=row[3] and r[4]!=row[4]]
            if others: eligible.append((row,rng.choice(others)))
    rng.shuffle(eligible)
    return eligible[:limit],len(eligible)


def answer_nll(model, qids, aids):
    prefix=[BOS,USER]+list(qids)+[ASSISTANT]
    seq=prefix+list(aids)
    z=model.forward(seq[:-1])[len(prefix)-1:]
    t=np.asarray(aids,dtype=np.int64)
    if len(z)!=len(t) or not np.isfinite(z).all():
        raise ValueError('Invalid logits in answer NLL')
    z=z-z.max(axis=1,keepdims=True)
    return np.log(np.exp(z).sum(axis=1))-z[np.arange(len(t)),t]


def ablation(model,tok,dialogs,limit,seed):
    pairs,eligible=matched_pairs(dialogs,tok,model.context_size,limit,seed)
    rows=[]
    for row,donor in pairs:
        i,q,a,qi,ai=row; j,dq,_,dqi,_=donor
        normal=answer_nll(model,qi,ai); shuffled=answer_nll(model,dqi,ai)
        rows.append(dict(segment=i,donor_segment=j,question=q,distractor=dq,answer=a,
                         question_tokens=len(qi),answer_tokens=len(ai),normal_nll=float(normal.mean()),
                         shuffled_nll=float(shuffled.mean()),delta=float((shuffled-normal).mean()),
                         first_token_delta=float(shuffled[0]-normal[0])))
    if not rows: raise ValueError('No equal-length question pairs for ablation')
    n=sum(r['answer_tokens'] for r in rows)
    avg=lambda k: sum(r[k]*r['answer_tokens'] for r in rows)/n
    return dict(pairs=len(rows),eligible=eligible,answer_tokens=n,normal_loss=avg('normal_nll'),
                shuffled_loss=avg('shuffled_nll'),delta_loss=avg('delta'),
                first_token_delta=sum(r['first_token_delta'] for r in rows)/len(rows),
                normal_wins=sum(r['delta']>1e-9 for r in rows)/len(rows)),rows


def generate_cases(model,tok,reply,tokens,temp,seed):
    rows=[]
    for i,(cid,category,q,allowed,prior) in enumerate(CASES):
        history=[[USER]+tok.encode(u)+[ASSISTANT]+tok.encode(a)+[EOS] for u,a in prior]
        # Mirror trainer's exact context reservation. Do not silently discard recall history.
        qlen=2+len(tok.encode(q)); reserve=min(tokens,max(1,model.context_size-qlen-1))
        if history and 1+sum(map(len,history))+qlen+reserve>model.context_size:
            raise ValueError('Recall history would be dropped: '+cid+'; reduce --tokens')
        answer,eos,_=reply(model,tok,history,q,tokens,temp,random.Random(seed+i))
        # The existing reply API returns text, not original generated IDs.
        # Re-tokenized output is an explicitly documented approximation.
        ids=tok.encode(normalize(answer))
        rows.append(dict(id=cid,category=category,prompt=q,history=list(prior),response=answer,
                         expected=list(allowed) if allowed else None,exact_match=exact_match(answer,allowed),
                         eos=bool(eos),empty=not answer.strip(),retokenized_tokens=len(ids),
                         repeated_trigram_ratio=repeat_ratio(ids)))
    return rows


def generation_summary(rows):
    result={}
    for key in ['all']+sorted({r['category'] for r in rows}):
        group=[r for r in rows if key=='all' or r['category']==key]
        closed=[r for r in group if r['exact_match'] is not None]
        result[key]=dict(cases=len(group),closed_cases=len(closed),exact_matches=sum(r['exact_match'] for r in closed),
                         exact_match_rate=(sum(r['exact_match'] for r in closed)/len(closed) if closed else None),
                         eos_rate=sum(r['eos'] for r in group)/len(group),empty_rate=sum(r['empty'] for r in group)/len(group),
                         mean_repeated_trigram_ratio=sum(r['repeated_trigram_ratio'] for r in group)/len(group))
    return result


def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',nargs='+',type=Path,required=True)
    p.add_argument('--data-dir',type=Path,default=ROOT/'datasets/dialogue_v3')
    p.add_argument('--output-dir',type=Path,default=ROOT/'model_artifacts/dialogue_evaluation')
    p.add_argument('--temperature',type=float,default=0.0)
    p.add_argument('--tokens',type=int,default=32)
    p.add_argument('--ablation-samples',type=int,default=200)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if not math.isfinite(args.temperature) or args.temperature<0 or min(args.tokens,args.ablation_samples)<=0:
        p.error('Invalid temperature, token limit or ablation sample count')
    # The original trainer is the inference adapter; no weights are changed.
    from train_dialogue_v3 import load_model, examples, evaluate, reply
    out=args.output_dir/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir(parents=True,exist_ok=False); summary=[]
    for index,checkpoint in enumerate(args.checkpoint,1):
        model,tok,state=load_model(checkpoint)
        dialogs,digest=load_validation(args.data_dir,tok)
        if model.context_size!=json.loads((args.data_dir/'metadata.json').read_text(encoding='utf-8'))['context']:
            raise ValueError('Checkpoint and validation context differ')
        print(f'Epoch {state["epoch"]} | {model.parameter_count} parameters | validation...',flush=True)
        ex,skipped=examples(dialogs,tok,model.context_size)
        if skipped or len(ex)!=sum(map(len,dialogs)): raise ValueError('Unexpected skipped validation turns')
        val=evaluate(model,ex)
        print(f'Validation: {val}',flush=True)
        ab,details=ablation(model,tok,dialogs,args.ablation_samples,args.seed)
        print(f'Ablation: {ab}',flush=True)
        rows=generate_cases(model,tok,reply,args.tokens,args.temperature,args.seed)
        gen=generation_summary(rows)
        folder=out/f'{index:02d}-epoch{state["epoch"]:04d}'; folder.mkdir()
        report=dict(bank_version=BANK_VERSION,checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),
                    config=state['config'],epoch=state['epoch'],validation_sha256=digest,
                    tokenizer_sha256=sha(args.data_dir/'tokenizer.json'),temperature=args.temperature,
                    max_tokens=args.tokens,seed=args.seed,requested_ablation_samples=args.ablation_samples,
                    validation=val,ablation=ab,generation=gen)
        write_json(folder/'report.json',report); write_json(folder/'responses.json',rows)
        write_csv(folder/'ablation.csv',details)
        write_csv(folder/'review.csv',[dict(id=r['id'],category=r['category'],prompt=r['prompt'],
                    history=json.dumps(r['history']),response=r['response'],expected=json.dumps(r['expected']),
                    exact_match=r['exact_match'],eos=r['eos'],grammar_0_to_2='',relevance_0_to_2='',
                    coherence_0_to_2='',notes='') for r in rows])
        for r in rows:
            print(f'{r["id"]} {r["prompt"]} -> {r["response"]} | EOS={r["eos"]} | exact={r["exact_match"]}',flush=True)
        summary.append(dict(epoch=state['epoch'],checkpoint=str(checkpoint),validation_loss=val['loss'],
                            validation_ppl=val['ppl'],validation_accuracy=val['accuracy'],ablation_pairs=ab['pairs'],
                            ablation_delta=ab['delta_loss'],first_token_delta=ab['first_token_delta'],normal_wins=ab['normal_wins'],
                            knowledge_exact=f'{gen["knowledge"]["exact_matches"]}/{gen["knowledge"]["closed_cases"]}',
                            math_exact=f'{gen["math"]["exact_matches"]}/{gen["math"]["closed_cases"]}',
                            recall_exact=f'{gen["recall"]["exact_matches"]}/{gen["recall"]["closed_cases"]}',
                            eos_rate=gen['all']['eos_rate'],empty_rate=gen['all']['empty_rate'],
                            repeated_trigram_ratio=gen['all']['mean_repeated_trigram_ratio'],report=str(folder/'report.json')))
        write_csv(out/'summary.csv',summary)
    print('Published evaluation:',out,flush=True)


if __name__=='__main__': main()
