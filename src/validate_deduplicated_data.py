from pathlib import Path

import duckdb
import pandas as pd


DB_PATH = Path(
    "data/processed/deduplicated/"
    "cicids2017_deduplicated.duckdb"
)

RESULT_DIR = Path("results/metrics")

EXPECTED_ROWS = 2_520_798
EXPECTED_LABEL_COUNT = 15

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


if not DB_PATH.exists():
    raise FileNotFoundError(
        f"DuckDB file not found: {DB_PATH}"
    )


print("[START] Validating deduplicated dataset...")

con = duckdb.connect(
    str(DB_PATH),
    read_only=True,
)


# --------------------------------------------------
# 1. 전체 행 수 확인
# --------------------------------------------------

total_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM deduplicated
    """
).fetchone()[0]

print(f"[INFO] rows={total_rows:,}")


# --------------------------------------------------
# 2. Label 종류 수 확인
# --------------------------------------------------

label_count = con.execute(
    """
    SELECT COUNT(DISTINCT Label)
    FROM deduplicated
    """
).fetchone()[0]

print(f"[INFO] labels={label_count}")


# --------------------------------------------------
# 3. Label별 데이터 개수 확인
# --------------------------------------------------

label_df = con.execute(
    """
    SELECT
        Label AS label,
        COUNT(*) AS count
    FROM deduplicated
    GROUP BY Label
    ORDER BY Label
    """
).df()


# --------------------------------------------------
# 4. Label 결측값 확인
# --------------------------------------------------

null_label_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM deduplicated
    WHERE Label IS NULL
    """
).fetchone()[0]

print(
    f"[INFO] null_label_rows="
    f"{null_label_rows:,}"
)


# --------------------------------------------------
# 5. Web Attack Label 정규화 확인
# --------------------------------------------------

web_labels = con.execute(
    """
    SELECT DISTINCT Label
    FROM deduplicated
    WHERE Label LIKE 'Web Attack%'
    ORDER BY Label
    """
).fetchall()

print("[INFO] Web Attack labels:")

for row in web_labels:
    print(f"  - {row[0]}")


# --------------------------------------------------
# 6. 예상값과 비교
# --------------------------------------------------

rows_ok = (
    total_rows == EXPECTED_ROWS
)

labels_ok = (
    label_count == EXPECTED_LABEL_COUNT
)

null_labels_ok = (
    null_label_rows == 0
)

validation_passed = (
    rows_ok
    and labels_ok
    and null_labels_ok
)


# --------------------------------------------------
# 7. 요약 결과 저장
# --------------------------------------------------

summary_df = pd.DataFrame([
    {
        "rows": total_rows,
        "expected_rows": EXPECTED_ROWS,
        "row_count_ok": rows_ok,
        "label_count": label_count,
        "expected_label_count": (
            EXPECTED_LABEL_COUNT
        ),
        "label_count_ok": labels_ok,
        "null_label_rows": null_label_rows,
        "validation_passed": (
            validation_passed
        ),
    }
])

summary_path = (
    RESULT_DIR
    / "deduplication_validation_summary.csv"
)

label_path = (
    RESULT_DIR
    / "deduplicated_label_distribution.csv"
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

con.close()


print()

if validation_passed:
    print(
        "[PASS] Deduplicated dataset "
        "validation passed."
    )
else:
    print(
        "[FAIL] Deduplicated dataset "
        "validation failed."
    )

print(f"Summary: {summary_path}")
print(f"Labels: {label_path}")