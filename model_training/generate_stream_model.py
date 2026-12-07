import struct
from pathlib import Path

WIDTH = 128
LAYERS = 8

output_path = (
    Path(__file__).resolve().parent.parent
    / "model_artifacts"
    / "stream_model.bin"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open("wb") as file:

    for layer in range(LAYERS):

        weights = [0.0] * (WIDTH * WIDTH)

        for row in range(WIDTH):

            col = (row + layer + 1) % WIDTH

            weights[row * WIDTH + col] = 2.0

        binary = struct.pack(
            f"<{len(weights)}f",
            *weights
        )

        file.write(binary)

        print(
            f"Layer {layer + 1}: "
            f"offset={layer * len(binary)}, "
            f"size={len(binary)} B"
        )

print("Model:", output_path)
print("Total:", output_path.stat().st_size, "B")