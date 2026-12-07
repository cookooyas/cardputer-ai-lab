# 1. Scalar
scalar = 3.0

# 2. Vector
vector = [1.0, 2.0, 3.0]

# 3. Matrix
matrix = [
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0]
]

# 4. Shape
rows = len(matrix)
cols = len(matrix[0])

# 5. Flatten
flat = []

for row in matrix:
    for value in row:
        flat.append(value)

# 6. Access
r = 1
c = 1

index = r * cols + c

# 7. Result
print("TENSOR LAB")
print("------------------------")

print("Scalar:", scalar)
print("Vector:", vector)
print("Matrix:", matrix)

print()
print("Shape:", (rows, cols))
print("Elements:", rows * cols)
print("Flat:", flat)

print()
print("Row:", r)
print("Column:", c)
print("Flat index:", index)

print("Matrix value:", matrix[r][c])
print("Flat value:", flat[index])

print()
print("Test:",
      "PASS" if matrix[r][c] == flat[index]
      else "FAIL")