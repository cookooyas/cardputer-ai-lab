"""Assistant-only SFT and interactive chat for existing transformer-v1 checkpoints."""

# Legacy entry point: shared engine modules remain in model_training/.
import sys as _legacy_sys
from pathlib import Path as _LegacyPath
_legacy_sys.path.insert(1, str(_LegacyPath(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import random
from pathlib import Path
import numpy as np
from numpy_transformer import NumpyTransformer, NumpyAdam
from train_tinystories import load_checkpoint
from train_tinystories_numpy import atomic_write
from prepare_tinystories import normalize_text
from sampling import get_probabilities, sample_token

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT/'model_artifacts/chat_numpy_medium'
DEFAULT_BASE = ROOT/'model_artifacts/tinystories_numpy_medium/best.json'


def make_prompt(history, user, context, reserve=32):
    current = '\nuser: '+user+'\nassistant: '
    if len(current) > context-reserve:
        raise ValueError(f'User message too long (max {context-reserve-19} characters)')
    # Include only complete recent exchanges, newest first.
    for q, a in reversed(history):
        turn = '\nuser: '+q+'\nassistant: '+a
        if len(turn)+len(current) > context-reserve:
            break
        current = turn+current
    return current


def examples(dialogs, tokenizer, context, excluded_pairs=None):
    out = []
    used = set()
    excluded_pairs = excluded_pairs or set()
    reserve = min(32, context//4)
    for dialog in dialogs:
        history = []
        for q, a in dialog:
            pair = (q,a)
            try:
                prompt = make_prompt(history, q, context, reserve)
            except ValueError:
                history.append(pair)
                continue
            # No fabricated EOS on truncated answers. Exclude long answers.
            if pair not in excluded_pairs and pair not in used and 0 < len(a) <= 160:
                ids = np.asarray(tokenizer.encode(prompt+a+'\n'), dtype=np.int64)
                # Target indices begin at the first answer character. Chunk
                # supervised targets, retaining as much left context as fits.
                first = len(prompt)
                for start in range(first, len(ids), reserve):
                    end = min(start+reserve, len(ids))
                    left = max(0, end-1-context)
                    x, y = ids[left:end-1], ids[left+1:end]
                    mask = np.arange(left+1, end) >= start
                    assert mask.any() and len(x)<=context
                    out.append((x,y,mask))
                used.add(pair)
            history.append(pair)
    return out, used


def read_dialogs(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line)['turns'] for line in f if line.strip()]


def evaluate(model, data):
    loss = correct = count = 0
    for x,y,mask in data:
        z = model.forward(x)[mask]
        t = y[mask]
        z = z-z.max(axis=1, keepdims=True)
        loss += float((np.log(np.exp(z).sum(axis=1))-z[np.arange(len(t)),t]).sum())
        correct += int((z.argmax(axis=1)==t).sum())
        count += len(t)
    if not count:
        raise ValueError('No supervised tokens')
    return dict(loss=loss/count, perplexity=math.exp(loss/count), accuracy=correct/count, tokens=count)


def reply(model, tokenizer, history, user, tokens, temperature, rng):
    ids = tokenizer.encode(make_prompt(history,user,model.context_size,min(32,model.context_size//4)))
    eos = tokenizer.encode('\n')[0]
    result = []
    for _ in range(tokens):
        logits = model.forward(ids[-model.context_size:])[-1].tolist()
        t = sample_token(get_probabilities(logits,temperature),rng)
        if t == eos:
            return tokenizer.decode(result), True
        result.append(t)
        ids.append(t)
    return tokenizer.decode(result), False


def export(path, model, data, epoch, metrics):
    obj = dict(format='transformer-v1', config=data['config'], vocab=data['vocab'],
               epochs=epoch, metrics=metrics, chat_format='user-assistant-char-v1',
               parameters={k:v.tolist() for k,v in model.params.items()})
    atomic_write(path, lambda f: json.dump(obj,f,allow_nan=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, default=DEFAULT_BASE)
    p.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    p.add_argument('--data-dir', type=Path, default=ROOT/'datasets/chat')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--chat', action='store_true')
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--patience',type=int,default=3)
    p.add_argument('--lr',type=float,default=0.0003)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--temperature',type=float,default=0.5)
    p.add_argument('--tokens',type=int,default=120)
    args = p.parse_args()
    if min(args.epochs,args.patience,args.tokens)<=0 or not math.isfinite(args.temperature) or args.temperature<0:
        p.error('Invalid arguments')
    rng = random.Random(args.seed)
    if args.chat:
        ref,tok,data = load_checkpoint(args.checkpoint or args.run_dir/'best.json')
        model = NumpyTransformer(ref)
        print('Interactive chat | /new resets history | /exit quits')
        history=[]
        while True:
            try:
                raw=input('you: ').strip()
            except (EOFError,KeyboardInterrupt):
                break
            if raw=='/exit': break
            if raw=='/new': history=[]; continue
            user=normalize_text(raw)
            if not user: continue
            try:
                text,eos=reply(model,tok,history,user,args.tokens,args.temperature,rng)
            except ValueError as e:
                print(e); continue
            print('ai: '+text, flush=True)
            if not eos: print('[token limit reached]')
            if text: history.append((user,text))
            history=history[-8:]
        return
    if args.checkpoint: p.error('--checkpoint requires --chat')
    if (args.run_dir/'best.json').exists():
        p.error('Run already exists; choose a new --run-dir (exact resume not implemented)')
    ref,tok,data=load_checkpoint(args.base)
    model=NumpyTransformer(ref)
    if model.context_size<64: p.error('Chat experiment requires context >= 64')
    opt=NumpyAdam(model,args.lr)
    # Holdout dialogues are split first; remove exact pairs across splits too.
    test,test_pairs=examples(read_dialogs(args.data_dir/'test.jsonl'),tok,model.context_size)
    val,val_pairs=examples(read_dialogs(args.data_dir/'validation.jsonl'),tok,model.context_size,test_pairs)
    train,train_pairs=examples(read_dialogs(args.data_dir/'train.jsonl'),tok,model.context_size,test_pairs|val_pairs)
    for name,ex,pairs in [('train',train,train_pairs),('validation',val,val_pairs),('test',test,test_pairs)]:
        print(f'{name}: {len(pairs)} pairs | {len(ex)} windows | {sum(int(m.sum()) for _,_,m in ex)} supervised tokens')
        if not ex: raise ValueError('Empty filtered split: '+name)
    args.run_dir.mkdir(parents=True,exist_ok=True)
    baseline=evaluate(model,val)
    print(f'Base epoch {data["epochs"]} | parameters {model.parameter_count} | initial val {baseline["loss"]:.6f}')
    best=math.inf
    stale=0
    history=[]
    for epoch in range(1,args.epochs+1):
        rng.shuffle(train)
        total=count=0
        for i,(x,y,mask) in enumerate(train,1):
            loss,grads=model.loss_and_gradients(x,y,mask)
            opt.step(grads)
            n=int(mask.sum()); total+=loss*n; count+=n
            if i%500==0 or i==len(train): print(f'Epoch {epoch} | {i}/{len(train)} | running masked loss {total/count:.6f}',flush=True)
        metrics=evaluate(model,val)
        row=dict(epoch=epoch,train_running_loss=total/count,val_loss=metrics['loss'],val_ppl=metrics['perplexity'],val_accuracy=metrics['accuracy'])
        history.append(row)
        print(row,flush=True)
        export(args.run_dir/'checkpoints'/f'epoch{epoch:04d}.json',model,data,epoch,dict(validation=metrics,base_epoch=data['epochs']))
        if metrics['loss']<best:
            best=metrics['loss']; stale=0
            export(args.run_dir/'best.json',model,data,epoch,dict(validation=metrics,base_epoch=data['epochs']))
        else: stale+=1
        def csv_write(f):
            w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerows(history)
        atomic_write(args.run_dir/'history.csv',csv_write)
        text,eos=reply(model,tok,[],'hello',args.tokens,args.temperature,random.Random(args.seed))
        print('Sample: hello -> '+text, '| EOS:',eos,flush=True)
        if stale>=args.patience: break
    ref,_,data=load_checkpoint(args.run_dir/'best.json')
    print('Best SFT epoch:',data['epochs'],'| Test:',evaluate(NumpyTransformer(ref),test))

if __name__=='__main__':
    main()
