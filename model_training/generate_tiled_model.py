import struct
from pathlib import Path

WIDTH = 512
HEIGHT = 512

output_path = (
    Path(__file__).resolve().parent.parent
    / "model_artifacts"
    / "tiled_model.bin"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

with output_path.open("wb") as file:

    for row in range(HEIGHT):

        weights = [
            float(row + 1) if col % 2 == 0
            else -float(row + 1)
            for col in range(WIDTH)
        ]

        binary = struct.pack(
            f"<{WIDTH}f",
            *weights
        )

        file.write(binary)

print("Model:", output_path)
print("Shape:", HEIGHT, "x", WIDTH)
print("Size:", output_path.stat().st_size, "B")