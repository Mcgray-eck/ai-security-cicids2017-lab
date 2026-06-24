from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("results/metrics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(RAW_DIR.glob("*.csv"))

file_summary_rows = []
label_rows = []

print(f"CSV files found: {len(files)}")

for file in files:
    print(f"\nReading: {file.name}")

    # 1. 헤더만 읽어서 컬럼 수와 라벨 컬럼명 확인
    header_df = pd.read_csv(file, nrows=0)
    original_columns = list(header_df.columns)
    stripped_columns = [col.strip() for col in original_columns]

    column_count = len(original_columns)

    if "Label" in stripped_columns:
        label_index = stripped_columns.index("Label")
    else:
        label_index = column_count - 1

    label_col_original = original_columns[label_index]
    label_col_clean = stripped_columns[label_index]

    # 2. 라벨 컬럼만 chunk 단위로 읽기
    total_rows = 0
    label_counts_total = {}

    for chunk in pd.read_csv(
        file,
        usecols=[label_col_original],
        chunksize=100000,
        low_memory=False
    ):
        chunk.columns = chunk.columns.str.strip()
        labels = chunk[label_col_clean].astype(str).str.strip()
        counts = labels.value_counts()

        total_rows += len(chunk)

        for label, count in counts.items():
            label_counts_total[label] = label_counts_total.get(label, 0) + int(count)

    label_counts = pd.Series(label_counts_total).sort_values(ascending=False)

    file_summary_rows.append({
        "file": file.name,
        "rows": total_rows,
        "columns": column_count,
        "label_column": label_col_clean,
        "labels": "; ".join(label_counts.index.tolist())
    })

    for label, count in label_counts.items():
        label_rows.append({
            "file": file.name,
            "label": label,
            "count": int(count)
        })

    print(f"Shape: ({total_rows}, {column_count})")
    print(label_counts)

file_summary = pd.DataFrame(file_summary_rows)
label_distribution = pd.DataFrame(label_rows)

file_summary.to_csv(
    OUT_DIR / "file_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

label_distribution.to_csv(
    OUT_DIR / "label_distribution.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved:")
print(OUT_DIR / "file_summary.csv")
print(OUT_DIR / "label_distribution.csv")