"""From-scratch dialogue-only BPE Transformer, with exact epoch-boundary resume."""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from transformer_model import TransformerLanguageModel
from numpy_transformer import NumpyTransformer, NumpyAdam
from dialogue_tokenizer import DialogueTokenizer, BOS, USER, ASSISTANT, EOS
from prepare_dialogue_data import normalize

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=dict(dim=128,hidden=256,heads=4,layers=4,context=128,vocab_size=1024,seed=42,
             lr=0.0003,min_lr=0.00005,patience=10,lr_patience=4,assistant_only=False)
FORMAT='dialogue-bpe-v1'


def atomic(path, writer, binary=False):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb' if binary else 'w', **({} if binary else {'encoding':'utf-8','newline':''})) as f:
        writer(f)
    tmp.replace(path)


def read_data(root):
    splits={}; hashes={}; seen=set()
    for name in ('train','validation','test'):
        raw=(root/(name+'.jsonl')).read_bytes(); hashes[name]=hashlib.sha256(raw).hexdigest()
        dialogs=[]
        for line in raw.decode('utf-8').splitlines():
            if not line.strip(): continue
            turns=json.loads(line)['turns']; pairs=[]
            for q,a in turns:
                key=(normalize(q),normalize(a))
                if not all(key) or key in seen: raise ValueError('Empty or repeated dialogue pair: '+name)
                seen.add(key); pairs.append(key)
            if pairs: dialogs.append(pairs)
        if not dialogs: raise ValueError('Empty split: '+name)
        splits[name]=dialogs
    return splits,hashes


def config(s,tok):
    return dict(vocab_size=len(tok.vocab),embedding_dim=s['dim'],hidden_dim=s['hidden'],num_heads=s['heads'],
                num_layers=s['layers'],context_size=s['context'],seed=s['seed'])


def build(cfg):
    return NumpyTransformer(TransformerLanguageModel(**cfg))


def examples(dialogs,tok,context):
    result=[]; skipped=0
    for dialog in dialogs:
        history=[]
        for q,a in dialog:
            question=[USER]+tok.encode(q)+[ASSISTANT]; answer=tok.encode(a)+[EOS]
            current=question+answer
            if len(current)>context:
                skipped+=1; history=[]; continue
            prior=[]
            for turn in reversed(history):
                if len(prior)+len(turn)+len(current)>context: break
                prior=turn+prior
            seq=np.asarray([BOS]+prior+current,dtype=np.int64)
            target_pos=np.arange(1,len(seq))
            # Supervise only the current turn, not repeatedly on historical turns.
            full=target_pos>=1+len(prior)
            assistant=target_pos>=1+len(prior)+len(question)
            result.append((seq[:-1],seq[1:],full,assistant))
            history.append(current)
    return result,skipped


def evaluate(model, data, assistant=True):
    total=0.; count=correct=0
    for x,y,full,answer in data:
        mask=answer if assistant else full
        z=model.forward(x)[mask]; t=y[mask]
        z=z-z.max(axis=1,keepdims=True)
        total+=float((np.log(np.exp(z).sum(axis=1))-z[np.arange(len(t)),t]).sum())
        correct+=int((z.argmax(axis=1)==t).sum()); count+=len(t)
    if not count or not math.isfinite(total): raise ValueError('Invalid evaluation')
    return dict(loss=total/count,ppl=math.exp(total/count),accuracy=correct/count,tokens=count)


def reply(model,tok,history,user,tokens,temp,rng):
    context=model.context_size
    q=[USER]+tok.encode(user)+[ASSISTANT]
    if len(q)+1>=context: raise ValueError('Message too long for context')
    # Reserve room for generation; retain only complete recent turns.
    reserve=min(tokens,max(1,context-len(q)-1))
    previous=[]
    for turn in reversed(history):
        if 1+len(turn)+len(previous)+len(q)+reserve>context: break
        previous=turn+previous
    ids=[BOS]+previous+q; generated=[]; eos=False
    for _ in range(min(tokens,context-len(ids))):
        logits=model.forward(ids)[-1].copy()
        # BOS, USER and ASSISTANT are protocol markers, never response text.
        candidates=np.arange(EOS,len(tok.vocab)); z=logits[candidates]
        if not np.isfinite(z).all(): raise ValueError('Non-finite logits')
        if temp==0: t=int(candidates[z.argmax()])
        else:
            prob=np.exp((z-z.max())/temp); prob/=prob.sum()
            t=int(rng.choices(candidates.tolist(),weights=prob.tolist(),k=1)[0])
        if t==EOS: eos=True; break
        generated.append(t); ids.append(t)
    # No artificial EOS is claimed; a truncated reply is not added to history.
    return tok.decode(generated),eos,q+generated+[EOS] if eos else None


def save_npz(path,meta,arrays):
    atomic(path,lambda f:np.savez(f,meta=np.array(json.dumps(meta,allow_nan=False)),**arrays),True)


def metadata(path):
    with np.load(path,allow_pickle=False) as z: return json.loads(z['meta'].item())


def export(path,state,params,epoch,metrics):
    meta=dict(format=FORMAT,kind='inference',config=state['config'],tokenizer=state['tokenizer'],
              epoch=epoch,metrics=metrics)
    save_npz(path,meta,{'p/'+k:v for k,v in params.items()})


def copy_arrays(z,prefix,params):
    for k,a in params.items():
        saved=z[prefix+'/'+k]
        if a.shape!=saved.shape or a.dtype!=saved.dtype or not np.isfinite(saved).all():
            raise ValueError('Invalid checkpoint: '+prefix+'/'+k)
        a[:]=saved


def load_model(path):
    state=metadata(path)
    if state['format']!=FORMAT or state['kind']!='inference': raise ValueError('Not a dialogue inference checkpoint')
    tok=DialogueTokenizer(**state['tokenizer']); model=build(state['config'])
    with np.load(path,allow_pickle=False) as z: copy_arrays(z,'p',model.params)
    return model,tok,state


def save_latest(path,state,model,opt,best,rng):
    state.update(rng=rng.getstate(),steps=opt.step_count,lr=opt.lr)
    arrays={prefix+'/'+k:v for prefix,src in [('p',model.params),('m',opt.m),('v',opt.v),('best',best)] for k,v in src.items()}
    save_npz(path,state,arrays)


def restore(path,state,model,opt):
    best={k:np.empty_like(a) for k,a in model.params.items()}
    with np.load(path,allow_pickle=False) as z:
        for prefix,params in [('p',model.params),('m',opt.m),('v',opt.v),('best',best)]: copy_arrays(z,prefix,params)
    if any((v<0).any() for v in opt.v.values()): raise ValueError('Invalid Adam variance')
    opt.step_count=state['steps']; opt.lr=state['lr']
    version,inner,gauss=state['rng']; rng=random.Random(); rng.setstate((version,tuple(inner),gauss))
    return best,rng


def publish(run,state,model,best,save_every):
    export(run/'best.npz',state,best,state['best_epoch'],state['best_metrics'])
    epoch=state['epoch']
    if epoch>0 and save_every and epoch%save_every==0:
        export(run/'checkpoints'/f'epoch{epoch:04d}.npz',state,model.params,epoch,state['history'][-1])
    if state['history']:
        def write(f):
            w=csv.DictWriter(f,fieldnames=list(state['history'][0])); w.writeheader(); w.writerows(state['history'])
        atomic(run/'history.csv',write)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,default=ROOT/'datasets/dialogue_v3')
    p.add_argument('--run-dir',type=Path,default=ROOT/'model_artifacts/dialogue_bpe_v3')
    p.add_argument('--epochs',type=int,default=5)
    for key,value in DEFAULT.items():
        if key=='assistant_only': p.add_argument('--assistant-only',action='store_true',default=None)
        else: p.add_argument('--'+key.replace('_','-'),type=type(value),default=None)
    modes=p.add_mutually_exclusive_group(); modes.add_argument('--resume',action='store_true'); modes.add_argument('--chat',action='store_true')
    p.add_argument('--checkpoint',type=Path); p.add_argument('--save-every',type=int,default=1)
    p.add_argument('--tokens',type=int,default=48); p.add_argument('--temperature',type=float,default=0.6)
    p.add_argument('--log-every',type=int,default=500); p.add_argument('--sample-seed',type=int,default=42)
    args=p.parse_args()
    if min(args.epochs,args.tokens,args.log_every)<=0 or args.save_every<0 or not math.isfinite(args.temperature) or args.temperature<0: p.error('Invalid arguments')
    if args.chat:
        model,tok,state=load_model(args.checkpoint or args.run_dir/'best.npz')
        print(f'Loaded epoch {state["epoch"]} | Parameters {model.parameter_count} | Vocabulary {len(tok.vocab)}')
        print('English chat | /new resets history | /exit quits')
        history=[]; rng=random.Random(args.sample_seed)
        while True:
            try: raw=input('you: ').strip()
            except (EOFError,KeyboardInterrupt): break
            if raw=='/exit': break
            if raw=='/new': history=[]; continue
            q=normalize(raw)
            if not q: continue
            try: text,eos,turn=reply(model,tok,history,q,args.tokens,args.temperature,rng)
            except ValueError as e: print(e); continue
            print('ai: '+text,flush=True)
            if turn is not None: history.append(turn); history=history[-8:]
            else: print('[context or token limit; incomplete turn not retained]')
        return
    if args.checkpoint: p.error('--checkpoint is for --chat only; no pretrained weights are loaded')
    run=args.run_dir; latest=run/'latest.npz'
    data,hashes=read_data(args.data_dir)
    dataset_meta=json.loads((args.data_dir/'metadata.json').read_text(encoding='utf-8'))
    tokenizer_bytes=(args.data_dir/'tokenizer.json').read_bytes()
    hashes['tokenizer']=hashlib.sha256(tokenizer_bytes).hexdigest()
    if dataset_meta['format']!='cardputer-dialogue-v3' or hashes['tokenizer']!=dataset_meta['tokenizer_sha256']:
        raise ValueError('Dataset manifest or tokenizer checksum mismatch')
    for name in data:
        if hashes[name]!=dataset_meta['splits'][name]['sha256']:
            raise ValueError('Dataset checksum mismatch: '+name)
    if args.resume:
        state=metadata(latest)
        if state['format']!=FORMAT or state['kind']!='training' or state['hashes']!=hashes: raise ValueError('Resume format or dataset mismatch')
        s=state['settings']
        for k in DEFAULT:
            v=getattr(args,k)
            if v is not None and v!=s[k]: p.error('Cannot change '+k+' on resume')
        tok=DialogueTokenizer(**state['tokenizer'])
    else:
        if run.exists() and any(run.iterdir()): p.error('Run directory not empty; choose a new directory or --resume')
        s={k:DEFAULT[k] if getattr(args,k) is None else getattr(args,k) for k in DEFAULT}
        if min(s[k] for k in ('dim','hidden','heads','layers','context','vocab_size','patience','lr_patience'))<=0 or s['context']<16 or s['dim']%2 or s['dim']%s['heads'] or not (0<s['min_lr']<=s['lr']<math.inf): p.error('Invalid model configuration')
        if s['context']!=dataset_meta['context'] or s['vocab_size']!=dataset_meta['vocab_size']:
            p.error('Model context/vocab must match the prepared dataset; use matching options')
        tok=DialogueTokenizer(**json.loads(tokenizer_bytes))
        if len(tok.vocab)!=s['vocab_size']: raise ValueError('Tokenizer size mismatch')
        state=dict(format=FORMAT,kind='training',settings=s,config=config(s,tok),tokenizer=tok.metadata(),hashes=hashes,
                   epoch=0,best_epoch=0,best_metrics=None,stale=0,lr_stale=0,history=[],stopped=False)
    ex={}
    for name,dialogs in data.items():
        ex[name],skipped=examples(dialogs,tok,s['context'])
        if not ex[name] or skipped or len(ex[name])!=dataset_meta['splits'][name]['turns']:
            raise ValueError('Prepared dataset count/length mismatch: '+name)
        print(f'{name}: {len(ex[name])} turns | skipped {skipped} | answer tokens {sum(int(a.sum()) for _,_,_,a in ex[name])}',flush=True)
    model=build(state['config']); opt=NumpyAdam(model,s['lr'])
    print(f'Parameters: {model.parameter_count} | BPE vocabulary: {len(tok.vocab)} | Context: {model.context_size}',flush=True)
    if args.resume:
        best,rng=restore(latest,state,model,opt)
        print(f'Resumed epoch {state["epoch"]} | Adam steps {opt.step_count}',flush=True)
        publish(run,state,model,best,args.save_every)
    else:
        rng=random.Random(s['seed']); best={k:v.copy() for k,v in model.params.items()}
        print('Training from random weights; no TinyStories data or weights loaded.',flush=True)
        state['best_metrics']=evaluate(model,ex['validation'])
        save_latest(latest,state,model,opt,best,rng); publish(run,state,model,best,args.save_every)
    # Recreate order from the stable example list every epoch, so RNG restoration is sufficient.
    for epoch in range(state['epoch']+1,args.epochs+1):
        if state['stopped']: print('Early stopping already reached'); break
        order=list(range(len(ex['train']))); rng.shuffle(order)
        total=0.; count=0; begin=time.perf_counter(); lr_used=opt.lr
        for step,i in enumerate(order,1):
            x,y,full,answer=ex['train'][i]; mask=answer if s['assistant_only'] else full
            loss,grads=model.loss_and_gradients(x,y,mask); opt.step(grads)
            n=int(mask.sum()); total+=loss*n; count+=n
            if step%args.log_every==0 or step==len(order):
                print(f'Epoch {epoch} | {step}/{len(order)} | loss {total/count:.6f} | {count/max(time.perf_counter()-begin,1e-9):.1f} supervised tokens/s',flush=True)
        train_eval=evaluate(model,ex['train'][:min(256,len(ex['train']))])
        val=evaluate(model,ex['validation']); state['epoch']=epoch
        if val['loss']<state['best_metrics']['loss']:
            state.update(best_epoch=epoch,best_metrics=val,stale=0,lr_stale=0)
            best={k:v.copy() for k,v in model.params.items()}
        else:
            state['stale']+=1; state['lr_stale']+=1
            if state['lr_stale']>=s['lr_patience']:
                opt.lr=max(s['min_lr'],opt.lr*0.5); state['lr_stale']=0
        state['stopped']=state['stale']>=s['patience']
        row=dict(epoch=epoch,train_running_loss=total/count,train_answer_loss=train_eval['loss'],val_answer_loss=val['loss'],val_answer_ppl=val['ppl'],
                 val_answer_accuracy=val['accuracy'],lr_used=lr_used,lr_next=opt.lr,steps=opt.step_count,seconds=time.perf_counter()-begin)
        state['history'].append(row); print(row,flush=True)
        save_latest(latest,state,model,opt,best,rng); publish(run,state,model,best,args.save_every)
        text,eos,_=reply(model,tok,[],'hello',args.tokens,args.temperature,random.Random(args.sample_seed))
        print('Sample: hello -> '+text+' | EOS: '+str(eos),flush=True)
        if state['stopped']: print('Early stopping'); break
    # Reserve test for a completed or early-stopped run. Avoid repeatedly tuning against it.
    for k in model.params: model.params[k][:]=best[k]
    print('Best epoch:',state['best_epoch'],'| Test:',evaluate(model,ex['test']),flush=True)

if __name__=='__main__': main()
