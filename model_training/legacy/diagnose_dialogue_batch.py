"""Read-only multi-example fit probe for dialogue-bpe-v1.
Uses real training examples and fresh weights; never writes checkpoints.
Run from model_training/ with the existing dialogue scripts.
"""

# Legacy entry point: shared engine modules remain in model_training/.
import sys as _legacy_sys
from pathlib import Path as _LegacyPath
_legacy_sys.path.insert(1, str(_LegacyPath(__file__).resolve().parents[1]))

import argparse
from collections import Counter
import math
from pathlib import Path
import random
import time

import numpy as np
from dialogue_tokenizer import USER, ASSISTANT
from numpy_transformer import NumpyAdam
from train_dialogue_numpy import (
    ROOT, build, evaluate, examples, load_model, metadata, read_data, reply,
)


def select_samples(dialogs, tok, context, count, seed):
    candidates = []
    for dialog in dialogs:
        # Use self-contained first turns; no historical context needed in chat.
        ex, _ = examples([dialog[:1]], tok, context)
        if not ex:
            continue
        sample = ex[0]
        x, y, full, answer = sample
        seq = np.concatenate((x[:1], y))
        if int((seq == USER).sum()) != 1 or int((seq == ASSISTANT).sum()) != 1:
            continue
        a = int(np.flatnonzero(seq == ASSISTANT)[0])
        q = tok.decode(seq[2:a])
        r = tok.decode(y[answer])
        if 1 <= a - 2 <= 25 and 4 <= int(answer.sum()) <= 48:
            candidates.append((q, r, sample))
    random.Random(seed).shuffle(candidates)
    selected = []
    seen = set()
    for q, r, sample in candidates:
        if q in seen:
            continue
        seen.add(q)
        selected.append((q, r, sample))
        if len(selected) == count:
            break
    if len(selected) < count:
        raise ValueError(f'Only {len(selected)} distinct short questions found; lower --examples')
    return selected


def update_batch(model, opt, samples, assistant_only):
    """Token-weighted accumulation; exactly the original update for batch=1."""
    summed = None
    count = 0
    for x, y, full, answer in samples:
        mask = answer if assistant_only else full
        n = int(mask.sum())
        loss, grads = model.loss_and_gradients(x, y, mask)
        if not math.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        if summed is None:
            summed = {k: g.copy() * n for k, g in grads.items()}
        else:
            for k, g in grads.items():
                summed[k] += g * n
        count += n
    for g in summed.values():
        g /= count
    return opt.step(summed), count


def prediction_stats(model, samples, tok):
    hist = Counter()
    for x, y, full, answer in samples:
        hist.update(model.forward(x)[answer].argmax(axis=1).tolist())
    ident, n = hist.most_common(1)[0]
    return len(hist), tok.vocab[ident], n / sum(hist.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT/'datasets/dialogue')
    p.add_argument('--run-dir', type=Path, default=ROOT/'model_artifacts/dialogue_bpe')
    p.add_argument('--examples', type=int, default=32)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if min(args.examples, args.epochs) < 1:
        p.error('Examples and epochs must be positive')
    state = metadata(args.run_dir/'latest.npz')
    old, tok, best = load_model(args.run_dir/'best.npz')
    data, hashes = read_data(args.data_dir)
    if (state['hashes'] != hashes or state['config'] != best['config']
            or state['tokenizer'] != best['tokenizer']):
        raise ValueError('Dataset/checkpoint mismatch')
    selected = select_samples(data['train'], tok, old.context_size, args.examples, args.seed)
    samples = [s for _, _, s in selected]
    assistant_only = state['settings']['assistant_only']
    print(f'Examples: {len(samples)} | Parameters: {old.parameter_count} | Vocabulary: {len(tok.vocab)}')
    print(f'Loss mask: {"assistant only" if assistant_only else "full current turn"}')
    print('All arms see identical examples, order, and number of passes.')
    print('This is a memorization test, NOT a generalization test.')
    for q, r, _ in selected[:3]:
        print(f'Example: {q!r} -> {r!r}')
    results = []
    for lr, batch_size in [(0.001, 1), (0.0003, 1), (0.001, 8), (0.0003, 8)]:
        net = build(state['config'])
        opt = NumpyAdam(net, lr)
        rng = random.Random(args.seed)
        before = evaluate(net, samples)
        norms = []
        supervised = 0
        begin = time.perf_counter()
        print(f'\n=== LR {lr:g} | ACCUMULATION {batch_size} ===', flush=True)
        print(f'Epoch 0 | loss {before["loss"]:.6f} | acc {before["accuracy"]:.2%}', flush=True)
        for epoch in range(1, args.epochs + 1):
            order = list(range(len(samples)))
            rng.shuffle(order)
            for start in range(0, len(order), batch_size):
                batch = [samples[i] for i in order[start:start+batch_size]]
                norm, count = update_batch(net, opt, batch, assistant_only)
                norms.append(norm)
                supervised += count
            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                m = evaluate(net, samples)
                distinct, token, share = prediction_stats(net, samples, tok)
                print(f'Epoch {epoch} | loss {m["loss"]:.6f} | acc {m["accuracy"]:.2%} | '
                      f'argmax distinct {distinct} | top {token!r} {share:.2%}', flush=True)
        final = evaluate(net, samples)
        distinct, token, share = prediction_stats(net, samples, tok)
        print(f'Updates: {opt.step_count} | supervised tokens: {supervised} | '
              f'clipped: {np.mean(np.asarray(norms)>1):.2%} | '
              f'gradient norm median: {np.median(norms):.6f} | seconds: {time.perf_counter()-begin:.2f}')
        for q, target, _ in selected[:3]:
            # Leave space for the longest selected answer plus EOS.
            generated, eos, _ = reply(net, tok, [], q, 64, 0, random.Random(args.seed))
            print(f'Q: {q}\nTarget: {target}\nGreedy: {generated} | EOS: {eos}')
        results.append((lr, batch_size, final['loss'], final['accuracy'], distinct, share, opt.step_count))
    print('\n=== SUMMARY (TRAIN SUBSET ONLY) ===')
    for lr, batch, loss, acc, distinct, share, steps in results:
        print(f'lr={lr:g} batch={batch} loss={loss:.6f} acc={acc:.2%} '
              f'distinct={distinct} top_share={share:.2%} updates={steps}')
    print('Done. No checkpoints or datasets were modified.')


if __name__ == '__main__':
    main()
