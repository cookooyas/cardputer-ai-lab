"""Compare NumPy with the previously verified pure Python engine."""

import argparse
import time
import numpy as np

from transformer_model import TransformerLanguageModel
from transformer_trainer import (
    named_parameters, loss_and_gradients, AdamOptimizer
)
from numpy_transformer import NumpyTransformer, NumpyAdam


def max_error(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} != {b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite value")
    return float(np.max(np.abs(a - b)))


def compare_maps(a, b):
    if set(a) != set(b):
        raise ValueError("Parameter name mismatch")
    errors = {key: max_error(a[key], b[key]) for key in a}
    return max(errors.values()), errors


def benchmark(fn, repeats):
    fn()  # warm-up, outside timed section
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--heads", type=int, default=2)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.dim, args.hidden, args.heads, args.layers,
           args.context, args.repeats, args.steps) <= 0:
        parser.error("Invalid configuration")
    if args.dim % 2 or args.dim % args.heads:
        parser.error("Invalid dimension or head count")

    config = dict(vocab_size=47, embedding_dim=args.dim,
                  num_heads=args.heads, hidden_dim=args.hidden,
                  num_layers=args.layers, context_size=args.context,
                  seed=args.seed)
    reference = TransformerLanguageModel(**config)
    model = NumpyTransformer(reference)
    py_opt = AdamOptimizer(reference, learning_rate=0.003)
    np_opt = NumpyAdam(model, learning_rate=0.003)
    rng = np.random.default_rng(args.seed)
    ids = rng.integers(0, 47, size=args.context + 1).tolist()
    # Force a repeated input ID when sequence length allows it.
    if args.context >= 2:
        ids[1] = ids[0]
    x, y = ids[:-1], ids[1:]

    print("=== MODEL ===")
    print(f"NumPy: {np.__version__}")
    print(f"Parameters: {model.parameter_count}")
    print(f"Layers: {args.layers}")
    print(f"Context: {args.context}")
    print(f"Dtype: {model.params['embedding'].dtype}")
    assert model.parameter_count == reference.parameter_count

    print("\n=== ENGINE EQUIVALENCE ===")
    forward_error = max_error(reference.forward(x), model.forward(x))
    py_loss, py_grads = loss_and_gradients(reference, x, y)
    np_loss, np_grads = model.loss_and_gradients(x, y)
    loss_error = abs(py_loss - np_loss)
    grad_error, errors = compare_maps(py_grads, np_grads)
    for name, error in errors.items():
        print(f"{name:25s} | {error:.12e}")
    print(f"Python Loss: {py_loss:.12f}")
    print(f"NumPy Loss:  {np_loss:.12f}")
    print(f"Forward Error: {forward_error:.12e}")
    print(f"Loss Error: {loss_error:.12e}")
    print(f"Max Gradient Error: {grad_error:.12e}")

    # Check multiple optimizer updates, including moment accumulation.
    update_error = 0.0
    for _ in range(args.steps):
        _, py_grads = loss_and_gradients(reference, x, y)
        _, np_grads = model.loss_and_gradients(x, y)
        py_opt.step(py_grads)
        np_opt.step(np_grads)
        error, _ = compare_maps(named_parameters(reference), model.params)
        update_error = max(update_error, error)

    # Use a separate fresh Python model to test array-to-list export.
    restored = TransformerLanguageModel(**config)
    model.reference = restored
    model.copy_to_reference()
    export_error = max_error(restored.forward(x), model.forward(x))
    final_loss, _ = model.loss_and_gradients(x, y)
    print("\n=== WEIGHT UPDATE ===")
    print(f"Optimizer Steps: {args.steps}")
    print(f"Max Update Error: {update_error:.12e}")
    print(f"Export Forward Error: {export_error:.12e}")
    print(f"Loss After: {final_loss:.12f}")

    # Benchmark the same trained weights, no optimizer update.
    py_time = benchmark(lambda: loss_and_gradients(restored, x, y), args.repeats)
    np_time = benchmark(lambda: model.loss_and_gradients(x, y), args.repeats)
    print("\n=== BENCHMARK (FORWARD + BACKWARD) ===")
    print(f"Repeats: {args.repeats}")
    print(f"Python: {py_time * 1000:.6f} ms/step")
    print(f"NumPy:  {np_time * 1000:.6f} ms/step")
    print(f"Speedup: {py_time / np_time:.2f}x")
    print(f"Python: {len(x) / py_time:.2f} tokens/s")
    print(f"NumPy:  {len(x) / np_time:.2f} tokens/s")

    passed = (max(forward_error, loss_error, grad_error, export_error) < 1e-8
              and update_error < 1e-7)
    print("\n=== RESULT ===")
    print(f"Engine Equivalence: {'PASS' if passed else 'FAIL'}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
