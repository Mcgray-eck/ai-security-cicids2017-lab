from pathlib import Path

import numpy as np
import pandas as pd


PROCESSED_DIR = Path("data/processed")
OUT_DIR = Path("results/metrics")
CHUNK_SIZE = 50_000

OUT_DIR.mkdir(parents=True, exist_ok=True)

csv_files = sorted(PROCESSED_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        "No processed CSV files found in data/processed"
    )


summary_rows = []
label_rows = []


for csv_path in csv_files:
    print(f"\n[VALIDATING] {csv_path.name}")

    total_rows = 0
    missing_total = 0
    positive_inf_total = 0
    negative_inf_total = 0
    label_counts = {}

    for chunk in pd.read_csv(
        csv_path,
        chunksize=CHUNK_SIZE,
    ):
        chunk.columns = chunk.columns.str.strip()

        total_rows += len(chunk)

        # 결측값 검사
        missing_total += int(
            chunk.isna().sum().sum()
        )

        # 숫자형 컬럼만 선택
        numeric_chunk = chunk.select_dtypes(
            include="number"
        )

        # +inf / -inf 검사
        positive_inf_total += int(
            numeric_chunk.eq(np.inf).sum().sum()
        )

        negative_inf_total += int(
            numeric_chunk.eq(-np.inf).sum().sum()
        )

        # Label 분포 확인
        if "Label" not in chunk.columns:
            raise ValueError(
                f"Label column not found: {csv_path.name}"
            )

        labels = (
            chunk["Label"]
            .astype(str)
            .str.strip()
        )

        counts = labels.value_counts()

        for label, count in counts.items():
            label_counts[label] = (
                label_counts.get(label, 0)
                + int(count)
            )

    summary_rows.append({
        "file": csv_path.name,
        "rows": total_rows,
        "missing_values": missing_total,
        "positive_infinity_values": positive_inf_total,
        "negative_infinity_values": negative_inf_total,
    })

    for label, count in sorted(label_counts.items()):
        label_rows.append({
            "file": csv_path.name,
            "label": label,
            "count": count,
        })

    print(
        f"[OK] rows={total_rows:,}, "
        f"missing={missing_total:,}, "
        f"+inf={positive_inf_total:,}, "
        f"-inf={negative_inf_total:,}"
    )


summary_df = pd.DataFrame(summary_rows)
label_df = pd.DataFrame(label_rows)

summary_path = (
    OUT_DIR / "processed_validation_summary.csv"
)

label_path = (
    OUT_DIR / "processed_label_distribution.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig",
)

label_df.to_csv(
    label_path,
    index=False,
    encoding="utf-8-sig",
)

print("\n[DONE] Processed dataset validation completed.")
print(f"Summary: {summary_path}")
print(f"Labels: {label_path}")