from sampling import get_probabilities, sample_token


def generate_tokens(
    model,
    prompt_ids,
    max_new_tokens,
    temperature=1.0,
    rng=None
):

    if not prompt_ids:
        raise ValueError("Prompt is empty")

    if max_new_tokens < 0:
        raise ValueError("Invalid token count")

    generated = []

    # Bigram은 마지막 토큰만 입력으로 사용
    input_id = prompt_ids[-1]

    for _ in range(max_new_tokens):

        # 1. Forward
        logits = model.forward(input_id)

        # 2. Temperature + Softmax
        probabilities = get_probabilities(
            logits,
            temperature
        )

        # 3. Sampling
        next_id = sample_token(
            probabilities,
            rng
        )

        # 4. 생성 결과 저장
        generated.append(next_id)

        # 5. 다음 추론의 입력으로 사용
        input_id = next_id

    return generated