
# Legacy entry point: shared engine modules remain in model_training/.
import sys as _legacy_sys
from pathlib import Path as _LegacyPath
_legacy_sys.path.insert(1, str(_LegacyPath(__file__).resolve().parents[1]))

import argparse
import json
import string
import unicodedata

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DATASET = "roneneldan/TinyStories"

OUTPUT = ROOT / "datasets/tinystories"

CACHE = ROOT / "datasets/tinystories_raw"

VOCAB = (
    string.ascii_lowercase
    + string.digits
    + " \n.,!?;:'\"-"
)

TRAIN_FILES = [
    "data/train-00000-of-00004-2d5a1467fff1081b.parquet",
    "data/train-00001-of-00004-5852b56a2bd28fd9.parquet",
    "data/train-00002-of-00004-a26307300439e943.parquet",
    "data/train-00003-of-00004-d243063613e5a057.parquet"
]

VALIDATION_FILES = [
    "data/validation-00000-of-00001-869c898b519ad725.parquet"
]


def normalize_text(text):

    text = text.translate(str.maketrans({
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-"
    }))

    text = unicodedata.normalize(
        "NFKD",
        text.lower()
    )

    text = text.encode(
        "ascii",
        errors="ignore"
    ).decode("ascii")

    text = "".join(
        char if char in VOCAB else " "
        for char in text
    )

    return " ".join(text.split())


def download_file(filename, offline=False):

    from huggingface_hub import hf_hub_download

    local_path = CACHE / filename

    if local_path.is_file():

        print(f"Using local file: {filename}")

        return local_path

    if offline:

        raise FileNotFoundError(local_path)

    print(f"Downloading: {filename}", flush=True)

    path = hf_hub_download(
        repo_id=DATASET,
        repo_type="dataset",
        filename=filename,
        local_dir=str(CACHE)
    )

    return Path(path)


def iter_stories(files, offline=False):

    import pyarrow.parquet as pq

    row_index = 0

    for filename in files:

        path = download_file(
            filename,
            offline
        )

        parquet = pq.ParquetFile(path)

        print(
            f"\n=== PARQUET ===\n"
            f"File: {filename}\n"
            f"Rows: {parquet.metadata.num_rows}",
            flush=True
        )

        for batch in parquet.iter_batches(
            batch_size=1024,
            columns=["text"]
        ):

            for text in batch.column(0).to_pylist():

                current_index = row_index

                row_index += 1

                if text is None:
                    continue

                yield (
                    current_index,
                    normalize_text(text)
                )


def extract_stories(
    iterator,
    count,
    seen,
    name
):

    stories = []
    row_indices = []

    for row_index, text in iterator:

        if not text or text in seen:
            continue

        seen.add(text)

        stories.append(text)

        row_indices.append(row_index)

        if (
            len(stories) % 1000 == 0
            or len(stories) == count
        ):

            print(
                f"{name}: "
                f"{len(stories)}/{count}",
                flush=True
            )

        if len(stories) == count:

            return stories, row_indices

    raise RuntimeError(
        f"Not enough stories: {name} "
        f"({len(stories)}/{count})"
    )


def save_stories(name, stories):

    path = OUTPUT / f"{name}.txt"

    temporary = path.with_suffix(".txt.tmp")

    text = "\n".join(stories) + "\n"

    temporary.write_text(
        text,
        encoding="ascii"
    )

    temporary.replace(path)

    print(f"\n=== {name.upper()} ===")
    print(f"Stories: {len(stories)}")
    print(f"Characters: {len(text)}")
    print(f"Saved: {path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        type=int,
        default=32
    )

    parser.add_argument(
        "--validation",
        type=int,
        default=8
    )

    parser.add_argument(
        "--test",
        type=int,
        default=8
    )

    parser.add_argument(
        "--offline",
        action="store_true"
    )

    args = parser.parse_args()

    if min(
        args.train,
        args.validation,
        args.test
    ) <= 0:

        parser.error("Invalid dataset size")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    CACHE.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=== DATASET SOURCE ===")

    print(f"Dataset: {DATASET}")
    print("Format: Parquet")
    print(f"Offline: {args.offline}")

    print(f"Cache: {CACHE}")

    seen = set()

    # Train 데이터 추출
    train_iterator = iter_stories(
        TRAIN_FILES,
        offline=args.offline
    )

    try:

        train, train_rows = extract_stories(
            train_iterator,
            args.train,
            seen,
            "train"
        )

    finally:

        train_iterator.close()

    # Validation / Test 데이터 추출
    validation_iterator = iter_stories(
        VALIDATION_FILES,
        offline=args.offline
    )

    try:

        validation, validation_rows = extract_stories(
            validation_iterator,
            args.validation,
            seen,
            "validation"
        )

        test, test_rows = extract_stories(
            validation_iterator,
            args.test,
            seen,
            "test"
        )

    finally:

        validation_iterator.close()

    # 모든 데이터 추출 성공 후 결과 파일 저장
    save_stories("train", train)

    save_stories(
        "validation",
        validation
    )

    save_stories("test", test)

    metadata = {
        "dataset": DATASET,
        "format": "parquet",
        "license": "cdla-sharing-1.0",
        "train_split": "train",
        "validation_split": "validation",
        "test_split": "validation",
        "train_source_files": TRAIN_FILES,
        "validation_source_files": VALIDATION_FILES,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "test_rows": test_rows
    }

    (OUTPUT / "metadata.json").write_text(
        json.dumps(
            metadata,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n=== SAMPLE ===")

    print(train[0][:500])

    print("\n=== RESULT ===")

    print(f"Train Stories: {len(train)}")

    print(
        f"Validation Stories: {len(validation)}"
    )

    print(f"Test Stories: {len(test)}")
    print(f"Total Stories: {len(seen)}")

    print("Dataset Preparation Complete")


if __name__ == "__main__":
    main()