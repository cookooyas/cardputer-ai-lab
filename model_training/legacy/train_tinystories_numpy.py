"""Train the manually differentiated NumPy Transformer; resume at epoch boundaries."""

# Legacy entry point: shared engine modules remain in model_training/.
import sys as _legacy_sys
from pathlib import Path as _LegacyPath
_legacy_sys.path.insert(1, str(_LegacyPath(__file__).resolve().parents[1]))

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
from character_tokenizer import CharacterTokenizer
from transformer_model import TransformerLanguageModel
from numpy_transformer import NumpyTransformer, NumpyAdam
from prepare_tinystories import VOCAB
from train_tinystories import load_checkpoint
from sampling import get_probabilities, sample_token

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = dict(dim=64, heads=4, hidden=128, layers=4, context=128,
                seed=42, lr=0.001, patience=6, lr_patience=2,
                min_lr=0.00005, train_eval_stories=256)
FIELDS = ['epoch', 'train_loss', 'val_loss', 'train_ppl', 'val_ppl',
          'train_acc', 'val_acc', 'lr_used', 'lr_next', 'steps', 'train_tokens', 'seconds']


def atomic_write(path, writer, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    kwargs = {} if binary else dict(encoding='utf-8', newline='')
    with tmp.open('wb' if binary else 'w', **kwargs) as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_data(directory, tokenizer):
    splits, hashes, seen = {}, {}, set()
    for name in ('train', 'validation', 'test'):
        raw = (directory / (name + '.txt')).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        lines = [s.strip() for s in raw.decode('utf-8-sig').splitlines() if s.strip()]
        if not lines:
            raise ValueError(f'Empty split: {name}')
        current = set(lines)
        if len(current) != len(lines) or current & seen:
            raise ValueError(f'Duplicate story in or across splits: {name}')
        seen.update(current)
        splits[name] = [np.asarray(tokenizer.encode('\n' + s + '\n'), dtype=np.int64) for s in lines]
    return splits, hashes


def windows(stories, context, rng=None):
    result = []
    for ids in stories:
        start = 0
        length = context if rng is None else rng.randint(1, context)
        while start < len(ids) - 1:
            stop = min(start + length, len(ids) - 1)
            result.append((ids[start:stop], ids[start+1:stop+1]))
            start = stop
            length = context
    return result


def evaluate(model, examples):
    total, correct, count = 0.0, 0, 0
    for x, y in examples:
        logits = model.forward(x)
        shifted = logits - logits.max(axis=1, keepdims=True)
        losses = np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(y)), y]
        total += float(losses.sum())
        correct += int(np.sum(logits.argmax(axis=1) == y))
        count += len(y)
    loss = total / count
    if not math.isfinite(loss):
        raise RuntimeError('Non-finite evaluation loss')
    return dict(loss=loss, perplexity=math.exp(loss), accuracy=correct/count, tokens=count)


def generate(model, tokenizer, prompt, tokens, temperature, seed):
    prompt = prompt.lower()
    if '\n' in prompt or set(prompt) - set(tokenizer.vocab):
        raise ValueError('Prompt contains unsupported characters')
    ids = tokenizer.encode('\n' + prompt)
    eos = tokenizer.encode('\n')[0]
    rng = random.Random(seed)
    new = []
    for _ in range(tokens):
        logits = model.forward(ids[-model.context_size:])[-1].tolist()
        token = sample_token(get_probabilities(logits, temperature), rng)
        if token == eos:
            break
        ids.append(token)
        new.append(token)
    print(f'Generated Tokens: {len(new)} | EOS: {len(new) < tokens}')
    print(prompt + tokenizer.decode(new), flush=True)


def make_config(settings, vocab_size):
    return dict(vocab_size=vocab_size, embedding_dim=settings['dim'],
                num_heads=settings['heads'], hidden_dim=settings['hidden'],
                num_layers=settings['layers'], context_size=settings['context'],
                seed=settings['seed'])


def save_latest(path, model, opt, best, state):
    arrays = {'meta': np.array(json.dumps(state, allow_nan=False))}
    for prefix, source in [('p', model.params), ('m', opt.m), ('v', opt.v), ('best', best)]:
        arrays.update({prefix + '/' + k: a for k, a in source.items()})
    atomic_write(path, lambda f: np.savez(f, **arrays), binary=True)


def read_meta(path):
    with np.load(path, allow_pickle=False) as z:
        return json.loads(z['meta'].item())


def restore(path, model, opt):
    with np.load(path, allow_pickle=False) as z:
        state = json.loads(z['meta'].item())
        best = {k: np.empty_like(v) for k, v in model.params.items()}
        for prefix, dest in [('p', model.params), ('m', opt.m), ('v', opt.v), ('best', best)]:
            for k, a in dest.items():
                saved = z[prefix + '/' + k]
                if saved.shape != a.shape or saved.dtype != a.dtype or not np.isfinite(saved).all():
                    raise ValueError(f'Invalid checkpoint array: {prefix}/{k}')
                if prefix == 'v' and np.any(saved < 0):
                    raise ValueError(f'Negative Adam variance: {k}')
                a[:] = saved
    opt.step_count = state['steps']
    opt.lr = state['lr']
    rng = random.Random()
    version, inner, gauss = state['rng']
    rng.setstate((version, tuple(inner), gauss))
    return best, state, rng


def export_best(path, best, state):
    checkpoint = dict(format='transformer-v1', config=state['config'], vocab=state['vocab'],
                      epochs=state['best_epoch'], metrics=state['best_metrics'],
                      parameters={k: v.tolist() for k, v in best.items()})
    atomic_write(path, lambda f: json.dump(checkpoint, f, allow_nan=False))


def export_epoch(run_dir, model, state, train, val):
    """Save actual completed epoch weights, not the best weights."""
    epoch = state['epoch']
    path = run_dir / 'checkpoints' / f'epoch{epoch:04d}.json'
    checkpoint = dict(format='transformer-v1', config=state['config'], vocab=state['vocab'],
                      epochs=epoch, metrics=dict(train=train, validation=val),
                      parameters={k: v.tolist() for k, v in model.params.items()})
    atomic_write(path, lambda f: json.dump(checkpoint, f, allow_nan=False))
    print(f'Epoch checkpoint: {path}', flush=True)


def export_resumed_epoch(run_dir, model, state, train_windows, val_windows):
    # Reconstruct metrics from authoritative latest.npz history.
    row = state['history'][-1]
    if row['epoch'] != state['epoch']:
        raise ValueError('Checkpoint history does not match resumed epoch')
    train = dict(loss=row['train_loss'], perplexity=row['train_ppl'], accuracy=row['train_acc'],
                 tokens=sum(len(y) for _, y in train_windows))
    val = dict(loss=row['val_loss'], perplexity=row['val_ppl'], accuracy=row['val_acc'],
               tokens=sum(len(y) for _, y in val_windows))
    export_epoch(run_dir, model, state, train, val)


def export_history(path, state):
    def writer(f):
        out = csv.DictWriter(f, fieldnames=FIELDS)
        out.writeheader()
        out.writerows(state['history'])
    atomic_write(path, writer)


def record(state, epoch, train, val, lr_used, opt, seconds, tokens):
    state['history'].append(dict(epoch=epoch, train_loss=train['loss'], val_loss=val['loss'],
        train_ppl=train['perplexity'], val_ppl=val['perplexity'], train_acc=train['accuracy'],
        val_acc=val['accuracy'], lr_used=lr_used, lr_next=opt.lr,
        steps=opt.step_count, train_tokens=tokens, seconds=seconds))
    print(f'Epoch {epoch:3d} | Train(eval) Loss {train["loss"]:.6f} | Val Loss {val["loss"]:.6f} | '
          f'Val PPL {val["perplexity"]:.4f} | Val Acc {val["accuracy"]*100:.2f}% | '
          f'LR {lr_used:.6g} -> {opt.lr:.6g} | {seconds:.2f}s', flush=True)


def validate_settings(s):
    if min(s[k] for k in ('dim','heads','hidden','layers','context','patience','lr_patience','train_eval_stories')) <= 0:
        raise ValueError('Invalid positive configuration')
    if s['dim'] % 2 or s['dim'] % s['heads']:
        raise ValueError('Embedding dimension must be even and divisible by heads')
    if not (math.isfinite(s['lr']) and math.isfinite(s['min_lr']) and 0 < s['min_lr'] <= s['lr']):
        raise ValueError('Invalid learning rate range')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=ROOT/'datasets/tinystories')
    parser.add_argument('--run-dir', type=Path, default=ROOT/'model_artifacts/tinystories_numpy_medium')
    parser.add_argument('--epochs', type=int, default=20, help='Total epoch limit, including completed epochs')
    for key, default in DEFAULTS.items():
        parser.add_argument('--' + key.replace('_','-'), type=type(default), default=None)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--resume', action='store_true')
    modes.add_argument('--generate-only', action='store_true')
    parser.add_argument('--prompt', default='once upon a time')
    parser.add_argument('--tokens', type=int, default=200)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--sample-seed', type=int, default=42)
    parser.add_argument('--log-every', type=int, default=1000)
    parser.add_argument('--save-every', type=int, default=0,
                        help='Save inference JSON every N completed epochs; 0 disables')
    parser.add_argument('--checkpoint', type=Path,
                        help='Specific JSON model path for --generate-only (default: run-dir/best.json)')
    args = parser.parse_args()
    if args.save_every < 0:
        parser.error('--save-every must be nonnegative')
    if args.checkpoint is not None and not args.generate_only:
        parser.error('--checkpoint requires --generate-only')
    if args.epochs <= 0 or args.tokens < 0 or args.log_every <= 0 or not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error('Invalid epoch, token, temperature or logging setting')
    latest, best_path, history = [args.run_dir / name for name in ('latest.npz','best.json','history.csv')]
    if args.generate_only:
        checkpoint_path = args.checkpoint if args.checkpoint is not None else best_path
        ref, tokenizer, data = load_checkpoint(checkpoint_path)
        print(f'Loaded checkpoint: {checkpoint_path}')
        print(f'Loaded epoch: {data["epochs"]} | Parameters: {ref.parameter_count}')
        generate(NumpyTransformer(ref), tokenizer, args.prompt, args.tokens, args.temperature, args.sample_seed)
        return
    if args.resume:
        state = read_meta(latest)
        if state['format'] != 'numpy-training-v1':
            raise ValueError('Invalid resume format')
        settings = state['settings']
        for key in DEFAULTS:
            value = getattr(args, key)
            if value is not None and value != settings[key]:
                parser.error(f'Cannot change --{key.replace("_","-")} on resume')
    else:
        if any(p.exists() for p in (latest,best_path,history)):
            parser.error('Run already exists; use --resume or a new --run-dir')
        settings = {k: DEFAULTS[k] if getattr(args,k) is None else getattr(args,k) for k in DEFAULTS}
    validate_settings(settings)
    tokenizer = CharacterTokenizer(VOCAB)
    if '\n' in args.prompt or set(args.prompt.lower()) - set(tokenizer.vocab):
        parser.error('Unsupported prompt characters')
    data, hashes = read_data(args.data_dir, tokenizer)
    config = make_config(settings, tokenizer.vocab_size)
    if args.resume and (hashes != state['hashes'] or tokenizer.vocab != state['vocab'] or config != state['config']):
        raise ValueError('Dataset, vocabulary or model changed since checkpoint')
    model = NumpyTransformer(TransformerLanguageModel(**config))
    opt = NumpyAdam(model, learning_rate=settings['lr'])
    context = settings['context']
    # Fixed randomly chosen training evaluation stories, independent of training RNG.
    sample_rng = random.Random(settings['seed'] + 12345)
    train_eval = sample_rng.sample(data['train'], min(len(data['train']), settings['train_eval_stories']))
    train_windows = windows(train_eval, context)
    val_windows = windows(data['validation'], context)
    test_windows = windows(data['test'], context)
    print(f'Parameters: {model.parameter_count:,} | Context: {context} | NumPy: {np.__version__}')
    for name, stories in data.items():
        print(f'{name}: {len(stories):,} stories | {sum(len(x)-1 for x in stories):,} target tokens')
    print(f'Train evaluation: {len(train_eval)} fixed stories; validation/test: all stories')
    if args.resume:
        best, state, rng = restore(latest, model, opt)
        export_best(best_path, best, state)
        export_history(history, state)
        print(f'Resumed epoch {state["epoch"]} | Adam steps {opt.step_count} | LR {opt.lr:.6g}')
        # Recover the last completed epoch if it was interrupted before export,
        # or if snapshot saving is enabled for the first time on resume.
        if args.save_every and state['epoch'] > 0 and state['epoch'] % args.save_every == 0:
            snapshot = args.run_dir / 'checkpoints' / f'epoch{state["epoch"]:04d}.json'
            if not snapshot.exists():
                export_resumed_epoch(args.run_dir, model, state, train_windows, val_windows)
    else:
        rng = random.Random(settings['seed'])
        train, val = evaluate(model, train_windows), evaluate(model, val_windows)
        best = {k: v.copy() for k,v in model.params.items()}
        state = dict(format='numpy-training-v1', settings=settings, config=config, vocab=tokenizer.vocab,
                     hashes=hashes, epoch=0, steps=0, lr=opt.lr, rng=rng.getstate(), stale=0,
                     lr_stale=0, best_epoch=0, best_loss=val['loss'],
                     best_metrics=dict(train=train,validation=val), history=[])
        record(state,0,train,val,opt.lr,opt,0.0,0)
        save_latest(latest,model,opt,best,state)
        export_best(best_path,best,state)
        export_history(history,state)
    if state['stale'] >= settings['patience']:
        print('Early stopping already reached; training remains stopped.')
    try:
        for epoch in range(state['epoch']+1, args.epochs+1):
            if state['stale'] >= settings['patience']:
                break
            start = time.perf_counter()
            examples = windows(data['train'], context, rng)
            rng.shuffle(examples)
            lr_used = opt.lr
            loss_sum, tokens = 0.0, 0
            for step,(x,y) in enumerate(examples,1):
                loss, grads = model.loss_and_gradients(x,y)
                if not math.isfinite(loss):
                    raise RuntimeError('Non-finite training loss')
                opt.step(grads)
                loss_sum += loss*len(y)
                tokens += len(y)
                if step % args.log_every == 0 or step == len(examples):
                    speed = tokens / max(time.perf_counter()-start,1e-9)
                    print(f'Epoch {epoch} | Step {step}/{len(examples)} | Running Loss {loss_sum/tokens:.5f} | {speed:.0f} tokens/s',flush=True)
            train, val = evaluate(model,train_windows), evaluate(model,val_windows)
            improved = val['loss'] < state['best_loss']
            if improved:
                best = {k:v.copy() for k,v in model.params.items()}
                state.update(best_epoch=epoch,best_loss=val['loss'],best_metrics=dict(train=train,validation=val),stale=0,lr_stale=0)
            else:
                state['stale'] += 1
                state['lr_stale'] += 1
                if state['lr_stale'] >= settings['lr_patience']:
                    opt.lr = max(settings['min_lr'], opt.lr*0.5)
                    state['lr_stale'] = 0
            state.update(epoch=epoch,steps=opt.step_count,lr=opt.lr,rng=rng.getstate())
            record(state,epoch,train,val,lr_used,opt,time.perf_counter()-start,tokens)
            # Latest includes best snapshot: it is the authoritative recovery file.
            save_latest(latest,model,opt,best,state)
            if args.save_every and epoch % args.save_every == 0:
                export_epoch(args.run_dir, model, state, train, val)
            if improved:
                export_best(best_path,best,state)
                print(f'Best checkpoint: epoch {epoch}')
            export_history(history,state)
            print(f'Patience: {state["stale"]}/{settings["patience"]} | Saved epoch {epoch}')
            print('=== SAMPLE (CURRENT EPOCH) ===')
            generate(model,tokenizer,args.prompt,args.tokens,args.temperature,args.sample_seed)
            if state['stale'] >= settings['patience']:
                print('Early Stopping')
                break
    except KeyboardInterrupt:
        print('\nInterrupted. Resume from the latest fully saved epoch with --resume. Partial epoch is not saved.')
        return
    # Reconstruct exports even if a prior interruption happened between writes.
    export_best(best_path,best,state)
    export_history(history,state)
    for k,v in best.items():
        model.params[k][:] = v
    metrics = evaluate(model,test_windows)
    print(f'=== BEST MODEL ===\nBest Epoch: {state["best_epoch"]} | Best Validation Loss: {state["best_loss"]:.6f}')
    print(f'Test Loss: {metrics["loss"]:.6f} | Test PPL: {metrics["perplexity"]:.6f} | Test Accuracy: {metrics["accuracy"]*100:.2f}%')
    generate(model,tokenizer,args.prompt,args.tokens,args.temperature,args.sample_seed)


if __name__ == '__main__':
    main()
