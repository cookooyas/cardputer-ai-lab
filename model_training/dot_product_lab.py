def dot_product(x, w):

    if len(x) != len(w):
        raise ValueError("Vector size mismatch")

    result = 0.0

    for i in range(len(x)):
        result += x[i] * w[i]

    return result


x = [2.0, 3.0, 4.0]
w = [0.5, 0.25, -1.0]

result = dot_product(x, w)

print("DOT PRODUCT LAB")
print("Input:", x)
print("Weight:", w)
print("Result:", result)
print("Test:", "PASS" if result == -2.25 else "FAIL")