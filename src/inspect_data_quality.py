from pathlib import Path

import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw")
OUT_DIR = Path("results/metrics")
CHUNK_SIZE = 50_000

OUT_DIR.mkdir(parents=True, exist_ok=True)

csv_files = sorted(RAW_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found in data/raw")


summary_rows = []
column_issue_rows = []


for csv_path in csv_files:
    print(f"\n[READING] {csv_path.name}")

    header = pd.read_csv(csv_path, nrows=0)
    header.columns = header.columns.str.strip()
    column_count = len(header.columns)

    total_rows = 0
    duplicate_rows_within_chunk = 0

    missing_by_column = {}
    positive_inf_by_column = {}
    negative_inf_by_column = {}

    for chunk in pd.read_csv(
        csv_path,
        chunksize=CHUNK_SIZE,
    ):
        chunk.columns = chunk.columns.str.strip()

        total_rows += len(chunk)

        duplicate_rows_within_chunk += int(
            chunk.duplicated().sum()
        )

        missing_counts = chunk.isna().sum()

        for column, count in missing_counts.items():
            missing_by_column[column] = (
                missing_by_column.get(column, 0)
                + int(count)
            )

        numeric_chunk = chunk.select_dtypes(
            include="number"
        )

        positive_inf_counts = numeric_chunk.eq(
            np.inf
        ).sum()

        negative_inf_counts = numeric_chunk.eq(
            -np.inf
        ).sum()

        for column, count in positive_inf_counts.items():
            positive_inf_by_column[column] = (
                positive_inf_by_column.get(column, 0)
                + int(count)
            )

        for column, count in negative_inf_counts.items():
            negative_inf_by_column[column] = (
                negative_inf_by_column.get(column, 0)
                + int(count)
            )

    missing_total = sum(missing_by_column.values())
    positive_inf_total = sum(
        positive_inf_by_column.values()
    )
    negative_inf_total = sum(
        negative_inf_by_column.values()
    )

    summary_rows.append({
        "file": csv_path.name,
        "rows": total_rows,
        "columns": column_count,
        "missing_values": missing_total,
        "positive_infinity_values": positive_inf_total,
        "negative_infinity_values": negative_inf_total,
        "duplicate_rows_within_chunk": (
            duplicate_rows_within_chunk
        ),
    })

    issue_columns = sorted(
        set(missing_by_column)
        | set(positive_inf_by_column)
        | set(negative_inf_by_column)
    )

    for column in issue_columns:
        missing_count = missing_by_column.get(column, 0)
        positive_inf_count = (
            positive_inf_by_column.get(column, 0)
        )
        negative_inf_count = (
            negative_inf_by_column.get(column, 0)
        )

        if (
            missing_count > 0
            or positive_inf_count > 0
            or negative_inf_count > 0
        ):
            column_issue_rows.append({
                "file": csv_path.name,
                "column": column,
                "missing_values": missing_count,
                "positive_infinity_values": (
                    positive_inf_count
                ),
                "negative_infinity_values": (
                    negative_inf_count
                ),
            })

    print(
        f"[OK] rows={total_rows:,}, "
        f"columns={column_count}, "
        f"missing={missing_total:,}, "
        f"+inf={positive_inf_total:,}, "
        f"-inf={negative_inf_total:,}, "
        f"duplicates_in_chunk="
        f"{duplicate_rows_within_chunk:,}"
    )


summary_df = pd.DataFrame(summary_rows)

column_issues_df = pd.DataFrame(
    column_issue_rows,
    columns=[
        "file",
        "column",
        "missing_values",
        "positive_infinity_values",
        "negative_infinity_values",
    ],
)

summary_path = OUT_DIR / "data_quality_summary.csv"
column_issues_path = (
    OUT_DIR / "data_quality_by_column.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig",
)

column_issues_df.to_csv(
    column_issues_path,
    index=False,
    encoding="utf-8-sig",
)

print("\n[DONE] Data quality inspection completed.")
print(f"Summary: {summary_path}")
print(f"Column details: {column_issues_path}")