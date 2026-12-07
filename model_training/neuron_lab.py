def relu(z):

    return max(0.0, z)


def neuron_forward(x, w, bias):

    if len(x) != len(w):
        raise ValueError("Vector size mismatch")

    # 가중합 계산
    z = sum(xi * wi for xi, wi in zip(x, w))

    # 편향 적용
    z += bias

    # 활성화 함수 적용
    return relu(z)


x = [2.0, 3.0, 4.0]
w = [0.5, 0.25, -1.0]

bias1 = 1.25
bias2 = 3.25

y1 = neuron_forward(x, w, bias1)
y2 = neuron_forward(x, w, bias2)

passed = y1 == 0.0 and y2 == 1.0

print("NEURON LAB")
print("Input:", x)
print("Weight:", w)
print("Bias 1:", bias1)
print("Output 1:", y1)
print("Bias 2:", bias2)
print("Output 2:", y2)
print("Test:", "PASS" if passed else "FAIL")