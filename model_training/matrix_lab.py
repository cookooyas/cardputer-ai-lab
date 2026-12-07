def dot_product(x, w):

    if len(x) != len(w):
        raise ValueError("Vector size mismatch")

    result = 0.0

    for i in range(len(x)):
        result += x[i] * w[i]

    return result


def matrix_multiply(a, b):

    m = len(a)
    k = len(a[0])
    n = len(b[0])

    if k != len(b):
        raise ValueError("Matrix shape mismatch")

    # 결과 행렬 초기화
    c = [[0.0 for j in range(n)]
         for i in range(m)]

    # 작업용 임시 버퍼
    column = [0.0] * k

    # B의 각 열을 순회
    for j in range(n):

        # 열 데이터를 연속된 공간에 복사
        for p in range(k):
            column[p] = b[p][j]

        # A의 각 행과 내적 수행
        for i in range(m):
            c[i][j] = dot_product(
                a[i],
                column
            )

    return c


a = [
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0]
]

b = [
    [7.0, 8.0],
    [9.0, 10.0],
    [11.0, 12.0]
]

c = matrix_multiply(a, b)

expected = [
    [58.0, 64.0],
    [139.0, 154.0]
]

print("MATRIX MULTIPLICATION LAB")
print("A:", a)
print("B:", b)
print("C:", c)
print("Test:", "PASS" if c == expected else "FAIL")