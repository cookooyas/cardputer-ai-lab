"""Read-only diagnosis of dialogue-bpe-v1 training. Run from model_training/."""

# Legacy entry point: shared engine modules remain in model_training/.
import sys as _legacy_sys
from pathlib import Path as _LegacyPath
_legacy_sys.path.insert(1, str(_LegacyPath(__file__).resolve().parents[1]))

import argparse
from collections import Counter
from pathlib import Path
import random
import numpy as np

from train_dialogue_numpy import (ROOT, read_data, examples, build, evaluate,
                                  load_model, reply, metadata)
from numpy_transformer import NumpyAdam
from dialogue_tokenizer import USER, ASSISTANT, EOS


def top(counts, tok, n=8):
    return ', '.join(f'{tok.vocab[i]!r} (id={i}): {c}'
                     for i, c in counts.most_common(n))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=ROOT/'datasets/dialogue')
    p.add_argument('--run-dir', type=Path, default=ROOT/'model_artifacts/dialogue_bpe')
    p.add_argument('--steps', type=int, default=150)
    args = p.parse_args()
    if args.steps < 1:
        p.error('--steps must be positive')
    state = metadata(args.run_dir/'latest.npz')
    model, tok, best = load_model(args.run_dir/'best.npz')
    data, hashes = read_data(args.data_dir)
    if state['hashes'] != hashes or state['config'] != best['config'] or state['tokenizer'] != best['tokenizer']:
        raise ValueError('Dataset or checkpoint mismatch')
    print(f'Best epoch: {best["epoch"]} | Latest epoch: {state["epoch"]} | Parameters: {model.parameter_count}')
    print('=== DATA / TOKENIZER ===')
    ex = {}
    for name, dialogs in data.items():
        for dialog in dialogs:
            for pair in dialog:
                for text in pair:
                    if tok.decode(tok.encode(text)) != text:
                        raise ValueError(f'BPE roundtrip failed: {text!r}')
        ex[name], skipped = examples(dialogs, tok, model.context_size)
        print(f'{name}: {len(ex[name])} kept, {skipped} skipped')
    print('BPE roundtrip: PASS (all normalized corpus strings)')
    print('\n=== UNIGRAM BASELINE / BEST CHECKPOINT ===')
    freq = np.zeros(len(tok.vocab), dtype=np.int64)
    for x, y, full, answer in ex['train']:
        np.add.at(freq, y[answer], 1)
    # Additive smoothing, using only training answer-token frequencies.
    prob = (freq + 0.1) / (freq.sum() + 0.1 * len(freq))
    pred = Counter(); gold = Counter(); n = hits = base_hits = 0
    base_loss = 0.; checkpoint_loss = 0.
    for x, y, full, answer in ex['validation']:
        t = y[answer]; z = model.forward(x)[answer]
        z -= z.max(axis=1, keepdims=True)
        a = z.argmax(axis=1)
        pred.update(a.tolist()); gold.update(t.tolist())
        n += len(t); hits += int((a == t).sum())
        base_hits += int((freq.argmax() == t).sum())
        base_loss -= float(np.log(prob[t]).sum())
        checkpoint_loss += float((np.log(np.exp(z).sum(axis=1))-z[np.arange(len(t)), t]).sum())
    print('Most common train answer tokens:', top(Counter({i:int(c) for i,c in enumerate(freq) if c}), tok))
    print('Most common validation targets:', top(gold, tok))
    print('Most common model argmax predictions:', top(pred, tok))
    print(f'Baseline loss: {base_loss/n:.6f} | accuracy: {base_hits/n:.4%}')
    print(f'Model loss:    {checkpoint_loss/n:.6f} | accuracy: {hits/n:.4%}')
    print(f'Model distinct argmax tokens: {len(pred)} / {len(tok.vocab)}')
    print('\n=== SINGLE EXAMPLE FIT (FRESH WEIGHTS) ===')
    # Select a real, short, first-turn example, with no prior history.
    candidates = []
    for sample in ex['train']:
        x,y,full,answer = sample
        seq = np.concatenate((x[:1],y))
        if int((seq == USER).sum()) != 1 or int((seq == ASSISTANT).sum()) != 1:
            continue
        a = int(np.flatnonzero(seq == ASSISTANT)[0]); q = tok.decode(seq[2:a])
        text = tok.decode(y[answer]); length = int(answer.sum())
        if 4 <= length <= 25 and 1 <= a-2 <= 25:
            candidates.append((len(x),q,text,sample))
    if not candidates:
        raise ValueError('No short first-turn examples for diagnostic')
    _, q, text, sample = min(candidates, key=lambda c:c[0])
    x,y,full,answer = sample
    print('Question:',repr(q)); print('Target:',repr(text))
    for lr in (0.001, 0.0003, 0.0001):
        net = build(state['config']); opt = NumpyAdam(net,lr)
        mask = answer if state['settings']['assistant_only'] else full
        initial = evaluate(net,[sample]); norms=[]
        print(f'\nLR {lr:g} | step 0 | answer loss {initial["loss"]:.6f} | acc {initial["accuracy"]:.2%}')
        for step in range(1,args.steps+1):
            loss,grads=net.loss_and_gradients(x,y,mask)
            norms.append(opt.step(grads))
            if step % 50 == 0 or step == args.steps:
                m=evaluate(net,[sample])
                print(f'step {step} | answer loss {m["loss"]:.6f} | acc {m["accuracy"]:.2%}',flush=True)
        generated,eos,_=reply(net,tok,[],q,40,0,random.Random(42))
        print(f'Gradient norm median: {np.median(norms):.6f} | clipped: {np.mean(np.array(norms)>1):.2%}')
        print('Greedy response:',repr(generated),'| EOS:',eos)
    print('\nDone. No checkpoints or datasets were modified.')


if __name__ == '__main__':
    main()
