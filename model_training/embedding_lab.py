from character_tokenizer import CharacterTokenizer
from embedding import Embedding


CORPUS = "hello world"

CONTEXT = "ell"

EMBEDDING_DIM = 4

LEARNING_RATE = 0.1


def format_vector(vector):

    return "[" + ", ".join(
        f"{value:.6f}"
        for value in vector
    ) + "]"


def calculate_objective(embedding, token_ids, gradients):

    output = embedding.forward(token_ids)

    return sum(
        value * gradient
        for value, gradient in zip(output, gradients)
    )


def main():

    tokenizer = CharacterTokenizer(CORPUS)

    embedding = Embedding(
        tokenizer.vocab_size,
        EMBEDDING_DIM
    )

    token_ids = tokenizer.encode(CONTEXT)

    print("=== EMBEDDING ===")

    print(f"Corpus: {CORPUS}")
    print(f"Context: {CONTEXT}")
    print(f"Token IDs: {token_ids}")

    print(f"Vocab Size: {tokenizer.vocab_size}")
    print(f"Embedding Dim: {EMBEDDING_DIM}")

    parameters = (
        tokenizer.vocab_size * EMBEDDING_DIM
    )

    print(f"Parameters: {parameters}")
    print(f"FP32 Weight Size: {parameters * 4} B")

    # 1. 초기 Embedding 확인
    print("\n=== EMBEDDING TABLE ===")

    for token_id, vector in enumerate(embedding.weights):

        char = tokenizer.decode([token_id])

        print(
            f"{char!r:4s} -> "
            f"{format_vector(vector)}"
        )

    # 2. Forward
    output = embedding.forward(token_ids)

    print("\n=== FORWARD ===")

    print(f"Input Tokens: {len(token_ids)}")
    print(f"Output Dimension: {len(output)}")
    print(format_vector(output))

    # 3. 가상의 신경망에서 전달된 Gradient
    upstream_gradients = [
        0.1 * (i + 1)
        for i in range(len(output))
    ]

    print("\n=== BACKWARD ===")

    print(
        "Upstream Gradients:",
        format_vector(upstream_gradients)
    )

    embedding.zero_grad()

    embedding.backward(
        token_ids,
        upstream_gradients
    )

    for token_id, gradient in enumerate(
        embedding.gradients
    ):

        char = tokenizer.decode([token_id])

        print(
            f"{char!r:4s} -> "
            f"{format_vector(gradient)}"
        )

    # 4. Numerical Gradient Check
    epsilon = 1e-5

    max_error = 0.0

    for row in range(embedding.vocab_size):

        for col in range(embedding.embedding_dim):

            original = embedding.weights[row][col]

            embedding.weights[row][col] = (
                original + epsilon
            )

            positive = calculate_objective(
                embedding,
                token_ids,
                upstream_gradients
            )

            embedding.weights[row][col] = (
                original - epsilon
            )

            negative = calculate_objective(
                embedding,
                token_ids,
                upstream_gradients
            )

            embedding.weights[row][col] = original

            numerical_gradient = (
                (positive - negative)
                / (2 * epsilon)
            )

            analytical_gradient = (
                embedding.gradients[row][col]
            )

            error = abs(
                numerical_gradient
                - analytical_gradient
            )

            max_error = max(max_error, error)

    print("\n=== GRADIENT CHECK ===")

    print(f"Max Gradient Error: {max_error:.12e}")

    # 5. 가중치 갱신
    print("\n=== WEIGHT UPDATE ===")

    before = [
        row[:]
        for row in embedding.weights
    ]

    objective_before = calculate_objective(
        embedding,
        token_ids,
        upstream_gradients
    )

    embedding.step(LEARNING_RATE)

    objective_after = calculate_objective(
        embedding,
        token_ids,
        upstream_gradients
    )

    changed = 0

    for token_id in range(embedding.vocab_size):

        if before[token_id] != embedding.weights[token_id]:

            changed += 1

            char = tokenizer.decode([token_id])

            print(f"\nToken: {char!r}")

            print(
                "Before:",
                format_vector(before[token_id])
            )

            print(
                "After: ",
                format_vector(embedding.weights[token_id])
            )

    print("\n=== RESULT ===")

    print(f"Changed Rows: {changed}")

    print(f"Objective Before: {objective_before:.6f}")
    print(f"Objective After: {objective_after:.6f}")

    print(f"Max Gradient Error: {max_error:.12e}")


if __name__ == "__main__":
    main()