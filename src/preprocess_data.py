from pathlib import Path

import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
CHUNK_SIZE = 50_000

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

csv_files = sorted(RAW_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found in data/raw")


summary_rows = []


for csv_path in csv_files:
    print(f"\n[PROCESSING] {csv_path.name}")

    output_path = PROCESSED_DIR / csv_path.name

    # 이전 실행 결과가 남아 있으면 삭제한다.
    if output_path.exists():
        output_path.unlink()

    original_rows = 0
    cleaned_rows = 0
    removed_rows = 0

    first_chunk = True

    for chunk in pd.read_csv(
        csv_path,
        chunksize=CHUNK_SIZE,
    ):
        # 컬럼 이름 앞뒤의 불필요한 공백 제거
        chunk.columns = chunk.columns.str.strip()

        # Label 문자열도 앞뒤 공백 제거
        if "Label" in chunk.columns:
            chunk["Label"] = (
                chunk["Label"]
                .astype(str)
                .str.strip()
            )

        original_rows += len(chunk)

        # +inf와 -inf를 NaN으로 통일
        chunk = chunk.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        # NaN이 하나라도 있는 행 제거
        chunk = chunk.dropna()

        cleaned_rows += len(chunk)

        chunk.to_csv(
            output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False,
            encoding="utf-8-sig",
        )

        first_chunk = False

    removed_rows = original_rows - cleaned_rows

    summary_rows.append({
        "file": csv_path.name,
        "original_rows": original_rows,
        "cleaned_rows": cleaned_rows,
        "removed_rows": removed_rows,
        "removed_rate": (
            removed_rows / original_rows
            if original_rows
            else 0
        ),
    })

    print(
        f"[OK] original={original_rows:,}, "
        f"cleaned={cleaned_rows:,}, "
        f"removed={removed_rows:,}"
    )


summary_df = pd.DataFrame(summary_rows)

summary_path = (
    Path("results/metrics")
    / "preprocessing_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig",
)

print("\n[DONE] Preprocessing completed.")
print(f"Summary: {summary_path}")