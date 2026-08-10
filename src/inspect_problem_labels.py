from pathlib import Path

import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw")
OUT_DIR = Path("results/metrics")
CHUNK_SIZE = 50_000

TARGET_COLUMNS = [
    "Flow Bytes/s",
    "Flow Packets/s",
]

OUT_DIR.mkdir(parents=True, exist_ok=True)

csv_files = sorted(RAW_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found in data/raw")


result_rows = []
summary_rows = []


for csv_path in csv_files:
    print(f"\n[READING] {csv_path.name}")

    # 실제 CSV의 컬럼 이름을 먼저 확인한다.
    header = pd.read_csv(csv_path, nrows=0)

    original_columns = list(header.columns)
    stripped_columns = [
        column.strip()
        for column in original_columns
    ]

    # 공백을 제거한 컬럼 이름과 실제 컬럼 이름을 연결한다.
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

    for target in TARGET_COLUMNS:
        if target not in column_map:
            raise ValueError(
                f"{target} column not found: {csv_path.name}"
            )

    usecols = [
        column_map["Flow Bytes/s"],
        column_map["Flow Packets/s"],
        column_map["Label"],
    ]

    file_problem_rows = 0
    file_total_rows = 0

    chunk_results = []

    for chunk in pd.read_csv(
        csv_path,
        usecols=usecols,
        chunksize=CHUNK_SIZE,
    ):
        chunk.columns = [
            column.strip()
            for column in chunk.columns
        ]

        labels = (
            chunk["Label"]
            .astype(str)
            .str.strip()
        )

        flow_bytes = chunk["Flow Bytes/s"]
        flow_packets = chunk["Flow Packets/s"]

        bytes_missing = flow_bytes.isna()
        packets_missing = flow_packets.isna()

        bytes_pos_inf = flow_bytes.eq(np.inf)
        packets_pos_inf = flow_packets.eq(np.inf)

        bytes_neg_inf = flow_bytes.eq(-np.inf)
        packets_neg_inf = flow_packets.eq(-np.inf)

        problem_mask = (
            bytes_missing
            | packets_missing
            | bytes_pos_inf
            | packets_pos_inf
            | bytes_neg_inf
            | packets_neg_inf
        )

        file_total_rows += len(chunk)
        file_problem_rows += int(problem_mask.sum())

        temp = pd.DataFrame({
            "label": labels,
            "problem_rows": problem_mask.astype(int),
            "missing_flow_bytes": bytes_missing.astype(int),
            "missing_flow_packets": packets_missing.astype(int),
            "positive_inf_flow_bytes": bytes_pos_inf.astype(int),
            "positive_inf_flow_packets": packets_pos_inf.astype(int),
            "negative_inf_flow_bytes": bytes_neg_inf.astype(int),
            "negative_inf_flow_packets": packets_neg_inf.astype(int),
        })

        grouped = (
            temp.groupby("label", as_index=False)
            .sum()
        )

        # 문제가 하나라도 있는 라벨만 남긴다.
        grouped = grouped[
            grouped["problem_rows"] > 0
        ]

        for _, row in grouped.iterrows():
            chunk_results.append({
                "file": csv_path.name,
                "label": row["label"],
                "problem_rows": int(
                    row["problem_rows"]
                ),
                "missing_flow_bytes": int(
                    row["missing_flow_bytes"]
                ),
                "missing_flow_packets": int(
                    row["missing_flow_packets"]
                ),
                "positive_inf_flow_bytes": int(
                    row["positive_inf_flow_bytes"]
                ),
                "positive_inf_flow_packets": int(
                    row["positive_inf_flow_packets"]
                ),
                "negative_inf_flow_bytes": int(
                    row["negative_inf_flow_bytes"]
                ),
                "negative_inf_flow_packets": int(
                    row["negative_inf_flow_packets"]
                ),
            })

    if chunk_results:
        chunk_df = pd.DataFrame(chunk_results)

        grouped_file = (
            chunk_df
            .groupby(
                ["file", "label"],
                as_index=False,
            )
            .sum()
        )

        result_rows.extend(
            grouped_file.to_dict("records")
        )

    summary_rows.append({
        "file": csv_path.name,
        "total_rows": file_total_rows,
        "problem_rows": file_problem_rows,
        "problem_rate": (
            file_problem_rows / file_total_rows
            if file_total_rows
            else 0
        ),
    })

    print(
        f"[OK] total={file_total_rows:,}, "
        f"problem_rows={file_problem_rows:,}"
    )


result_df = pd.DataFrame(result_rows)

summary_df = pd.DataFrame(summary_rows)

result_path = (
    OUT_DIR / "problem_rows_by_label.csv"
)

summary_path = (
    OUT_DIR / "problem_rows_summary.csv"
)

result_df.to_csv(
    result_path,
    index=False,
    encoding="utf-8-sig",
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig",
)

print("\n[DONE] Problem-row label inspection completed.")
print(f"Label details: {result_path}")
print(f"Summary: {summary_path}")