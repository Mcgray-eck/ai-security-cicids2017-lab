from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


PROCESSED_DIR = Path("data/processed")
SPLIT_DIR = PROCESSED_DIR / "splits"
RESULT_DIR = Path("results/metrics")

CHUNK_SIZE = 50_000
TEST_SIZE = 0.20
RANDOM_STATE = 42

SPLIT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

csv_files = sorted(PROCESSED_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        "No processed CSV files found in data/processed"
    )


# --------------------------------------------------
# 1. Label만 읽어서 전체 행의 정답 목록 만들기
# --------------------------------------------------

label_parts = []

for csv_path in csv_files:
    print(f"[LABELS] {csv_path.name}")

    header = pd.read_csv(csv_path, nrows=0)

    original_columns = list(header.columns)
    stripped_columns = [
        column.strip()
        for column in original_columns
    ]

    column_map = {
        clean: original
        for original, clean in zip(
            original_columns,
            stripped_columns,
        )
    }

    if "Label" not in column_map:
        raise ValueError(
            f"Label column not found: {csv_path.name}"
        )

    label_column = column_map["Label"]

    labels = pd.read_csv(
        csv_path,
        usecols=[label_column],
    )

    labels.columns = ["Label"]

    labels["Label"] = (
        labels["Label"]
        .astype(str)
        .str.strip()
    )

    label_parts.append(labels["Label"])


all_labels = pd.concat(
    label_parts,
    ignore_index=True,
)

# 메모리 사용량을 줄이기 위해 category 자료형으로 변경
all_labels = all_labels.astype("category")

total_rows = len(all_labels)

print(f"\n[TOTAL] rows={total_rows:,}")


# --------------------------------------------------
# 2. 행 번호만 Train/Test로 층화 분할
# --------------------------------------------------

all_indices = np.arange(
    total_rows,
    dtype=np.int32,
)

train_indices, test_indices = train_test_split(
    all_indices,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=all_labels,
)

is_test = np.zeros(
    total_rows,
    dtype=bool,
)

is_test[test_indices] = True

print(
    f"[SPLIT] train={len(train_indices):,}, "
    f"test={len(test_indices):,}"
)


# --------------------------------------------------
# 3. 실제 79개 컬럼은 다시 청크 단위로 읽어서 저장
# --------------------------------------------------

train_path = SPLIT_DIR / "train.csv"
test_path = SPLIT_DIR / "test.csv"

if train_path.exists():
    train_path.unlink()

if test_path.exists():
    test_path.unlink()

global_offset = 0

first_train_chunk = True
first_test_chunk = True

train_rows = 0
test_rows = 0


for csv_path in csv_files:
    print(f"\n[SPLITTING] {csv_path.name}")

    for chunk in pd.read_csv(
        csv_path,
        chunksize=CHUNK_SIZE,
    ):
        chunk.columns = chunk.columns.str.strip()

        chunk_size = len(chunk)

        chunk_test_mask = is_test[
            global_offset:
            global_offset + chunk_size
        ]

        train_chunk = chunk[
            ~chunk_test_mask
        ]

        test_chunk = chunk[
            chunk_test_mask
        ]

        train_rows += len(train_chunk)
        test_rows += len(test_chunk)

        train_chunk.to_csv(
            train_path,
            mode="w" if first_train_chunk else "a",
            header=first_train_chunk,
            index=False,
            encoding="utf-8-sig",
        )

        test_chunk.to_csv(
            test_path,
            mode="w" if first_test_chunk else "a",
            header=first_test_chunk,
            index=False,
            encoding="utf-8-sig",
        )

        first_train_chunk = False
        first_test_chunk = False

        global_offset += chunk_size


# --------------------------------------------------
# 4. Label 분포 검증 결과 저장
# --------------------------------------------------

train_counts = (
    all_labels[~is_test]
    .value_counts()
    .sort_index()
)

test_counts = (
    all_labels[is_test]
    .value_counts()
    .sort_index()
)

labels = sorted(
    set(train_counts.index)
    | set(test_counts.index)
)

distribution_rows = []

for label in labels:
    train_count = int(
        train_counts.get(label, 0)
    )

    test_count = int(
        test_counts.get(label, 0)
    )

    distribution_rows.append({
        "label": str(label),
        "train_count": train_count,
        "test_count": test_count,
        "total_count": train_count + test_count,
        "test_ratio": (
            test_count
            / (train_count + test_count)
        ),
    })


summary_df = pd.DataFrame([
    {
        "total_rows": total_rows,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }
])

distribution_df = pd.DataFrame(
    distribution_rows
)

summary_path = (
    RESULT_DIR / "split_summary.csv"
)

distribution_path = (
    RESULT_DIR / "split_label_distribution.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig",
)

distribution_df.to_csv(
    distribution_path,
    index=False,
    encoding="utf-8-sig",
)


print("\n[DONE] Train/Test split completed.")
print(f"Train: {train_path}")
print(f"Test: {test_path}")
print(f"Summary: {summary_path}")
print(f"Label distribution: {distribution_path}")