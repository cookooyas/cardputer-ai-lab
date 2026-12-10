"""Vectorized Transformer with manual backpropagation (no autograd)."""

import math
import numpy as np

from transformer_trainer import named_parameters


class NumpyTransformer:

    def __init__(self, reference):
        self.reference = reference
        self.vocab_size = reference.vocab_size
        self.dim = reference.embedding_dim
        self.heads = reference.num_heads
        self.head_dim = self.dim // self.heads
        self.num_layers = reference.num_layers
        self.context_size = reference.context_size

        # Independent arrays; float64 matches Python float precision.
        self.params = {
            name: np.array(matrix, dtype=np.float64, copy=True)
            for name, matrix in named_parameters(reference).items()
        }
        self.positions = np.array([
            reference.position_encoder.vector(i)
            for i in range(self.context_size)
        ], dtype=np.float64)
        self.epsilons = [
            (block.norm1.epsilon, block.norm2.epsilon)
            for block in reference.blocks
        ]

    @property
    def parameter_count(self):
        return sum(p.size for p in self.params.values())

    def _ids(self, values):
        ids = np.asarray(values)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("Empty or invalid token sequence")
        if not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("Token IDs must be integers")
        if np.any(ids < 0) or np.any(ids >= self.vocab_size):
            raise ValueError("Invalid token ID")
        return ids.astype(np.int64, copy=False)

    @staticmethod
    def _softmax(x):
        exp = np.exp(x - x.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

    def _norm(self, x, prefix, epsilon):
        centered = x - x.mean(axis=-1, keepdims=True)
        inv = 1.0 / np.sqrt(
            (centered ** 2).mean(axis=-1, keepdims=True) + epsilon
        )
        z = centered * inv
        y = z * self.params[prefix + ".gamma"] + self.params[prefix + ".beta"]
        return y, (z, inv)

    def _norm_backward(self, dy, cache, prefix, grads):
        z, inv = cache
        grads[prefix + ".gamma"] = (dy * z).sum(axis=0, keepdims=True)
        grads[prefix + ".beta"] = dy.sum(axis=0, keepdims=True)
        g = dy * self.params[prefix + ".gamma"]
        return inv * (
            g - g.mean(axis=-1, keepdims=True)
            - z * (g * z).mean(axis=-1, keepdims=True)
        )

    def _split_heads(self, x):
        return x.reshape(-1, self.heads, self.head_dim).transpose(1, 0, 2)

    def _merge_heads(self, x):
        return x.transpose(1, 0, 2).reshape(-1, self.dim)

    def _forward(self, ids):
        n = len(ids)
        if n > self.context_size:
            raise ValueError("Context size exceeded")

        p = self.params
        x = p["embedding"][ids] + self.positions[:n]
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        scale = math.sqrt(self.head_dim)
        caches = []

        for i in range(self.num_layers):
            s = f"blocks.{i}."

            # Q, K, V: [heads, tokens, head_dim]
            q = self._split_heads(x @ p[s + "wq"].T)
            k = self._split_heads(x @ p[s + "wk"].T)
            v = self._split_heads(x @ p[s + "wv"].T)

            scores = (q @ k.swapaxes(-1, -2)) / scale
            scores = np.where(mask, -np.inf, scores)
            a = self._softmax(scores)
            c = self._merge_heads(a @ v)
            attention = c @ p[s + "wo"].T

            z1, norm1 = self._norm(
                x + attention, s + "norm1", self.epsilons[i][0]
            )

            pre = z1 @ p[s + "ffn.w1"].T + p[s + "ffn.b1"]
            h = np.maximum(pre, 0.0)
            ffn = h @ p[s + "ffn.w2"].T + p[s + "ffn.b2"]

            y, norm2 = self._norm(
                z1 + ffn, s + "norm2", self.epsilons[i][1]
            )

            caches.append((x, q, k, v, a, c, z1, pre, h, norm1, norm2))
            x = y

        logits = x @ p["lm_head.weights"].T + p["lm_head.biases"]
        return logits, x, caches

    def forward(self, token_ids):
        logits, _, _ = self._forward(self._ids(token_ids))
        return logits

    def loss_and_gradients(self, token_ids, targets, loss_mask=None):
        ids = self._ids(token_ids)
        targets = self._ids(targets)
        if ids.shape != targets.shape:
            raise ValueError("Input and target length mismatch")

        if loss_mask is None:
            active = np.ones(len(ids), dtype=bool)
        else:
            active = np.asarray(loss_mask)
            if active.shape != ids.shape or not np.all((active == 0) | (active == 1)):
                raise ValueError("Invalid loss mask")
            active = active.astype(bool)
        count = int(active.sum())
        if not count:
            raise ValueError("Loss mask has no target tokens")

        p = self.params
        logits, hidden, caches = self._forward(ids)
        n = len(ids)
        rows = np.arange(n)

        # Stable cross entropy and its gradient.
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        total = exp.sum(axis=-1, keepdims=True)
        loss = np.mean((np.log(total[:, 0]) - shifted[rows, targets])[active])
        dlogits = exp / total
        dlogits[rows, targets] -= 1.0
        dlogits[~active] = 0.0
        dlogits /= count

        grads = {}
        grads["lm_head.weights"] = dlogits.T @ hidden
        grads["lm_head.biases"] = dlogits.sum(axis=0, keepdims=True)
        dy = dlogits @ p["lm_head.weights"]
        scale = math.sqrt(self.head_dim)

        for i in reversed(range(self.num_layers)):
            s = f"blocks.{i}."
            x, q, k, v, a, c, z1, pre, h, norm1, norm2 = caches[i]

            # Norm 2, FFN and residual.
            dr2 = self._norm_backward(dy, norm2, s + "norm2", grads)
            grads[s + "ffn.w2"] = dr2.T @ h
            grads[s + "ffn.b2"] = dr2.sum(axis=0, keepdims=True)
            dh = dr2 @ p[s + "ffn.w2"]
            dpre = dh * (pre > 0.0)
            grads[s + "ffn.w1"] = dpre.T @ z1
            grads[s + "ffn.b1"] = dpre.sum(axis=0, keepdims=True)
            dz1 = dr2 + dpre @ p[s + "ffn.w1"]

            # Norm 1 and output projection.
            dr1 = self._norm_backward(dz1, norm1, s + "norm1", grads)
            grads[s + "wo"] = dr1.T @ c
            dc = self._split_heads(dr1 @ p[s + "wo"])

            # Attention: weighted value sum, softmax, QK scores.
            da = dc @ v.swapaxes(-1, -2)
            dv = a.swapaxes(-1, -2) @ dc
            ds = a * (da - (a * da).sum(axis=-1, keepdims=True)) / scale
            dq = ds @ k
            dk = ds.swapaxes(-1, -2) @ q

            # QKV projection and residual.
            dq = self._merge_heads(dq)
            dk = self._merge_heads(dk)
            dv = self._merge_heads(dv)
            grads[s + "wq"] = dq.T @ x
            grads[s + "wk"] = dk.T @ x
            grads[s + "wv"] = dv.T @ x
            dy = dr1 + dq @ p[s + "wq"] + dk @ p[s + "wk"] + dv @ p[s + "wv"]

        # Repeated token IDs must accumulate, not overwrite, gradients.
        grads["embedding"] = np.zeros_like(p["embedding"])
        np.add.at(grads["embedding"], ids, dy)
        return float(loss), grads

    def copy_to_reference(self):
        """Restore the existing Python model for JSON export or inference."""
        for name, matrix in named_parameters(self.reference).items():
            for row, values in zip(matrix, self.params[name]):
                row[:] = values.tolist()
        return self.reference


class NumpyAdam:

    def __init__(self, model, learning_rate=0.003):
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Invalid learning rate")
        self.params = model.params
        self.lr = learning_rate
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_count = 0

    def step(self, grads):
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        if not math.isfinite(norm):
            raise RuntimeError("Non-finite gradient")
        scale = min(1.0, 1.0 / norm) if norm > 0 else 1.0
        self.step_count += 1
        c1 = 1.0 - 0.9 ** self.step_count
        c2 = 1.0 - 0.999 ** self.step_count

        for name, param in self.params.items():
            g = grads[name] * scale
            self.m[name] *= 0.9
            self.m[name] += (1.0 - 0.9) * g
            self.v[name] *= 0.999
            self.v[name] += (1.0 - 0.999) * g * g
            m_hat = self.m[name] / c1
            v_hat = self.v[name] / c2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return norm
