from pathlib import Path

import duckdb
import pandas as pd


PROCESSED_DIR = Path("data/processed")
OUTPUT_DIR = PROCESSED_DIR / "deduplicated"
RESULT_DIR = Path("results/metrics")

FINAL_DB_PATH = (
    OUTPUT_DIR / "cicids2017_deduplicated.duckdb"
)

TEMP_DB_PATH = (
    OUTPUT_DIR / "_dedupe_build.duckdb"
)

TEMP_DIR = OUTPUT_DIR / "_duckdb_tmp"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)


def sql_path(path: Path) -> str:
    """
    DuckDB SQL 안에서 사용할 수 있도록
    Windows 경로를 안전한 문자열로 변환한다.
    """
    return (
        path.resolve()
        .as_posix()
        .replace("'", "''")
    )


csv_files = sorted(
    PROCESSED_DIR.glob("*.csv")
)

if not csv_files:
    raise FileNotFoundError(
        "No processed CSV files found in data/processed"
    )


# data/processed/*.csv 전체를 읽기 위한 패턴
input_glob = sql_path(
    PROCESSED_DIR / "*.csv"
)

temp_dir_sql = sql_path(TEMP_DIR)


# --------------------------------------------------
# 1. 이전 임시 작업 파일 정리
# --------------------------------------------------

if TEMP_DB_PATH.exists():
    TEMP_DB_PATH.unlink()


print("[START] Exact duplicate removal started.")


# --------------------------------------------------
# 2. 임시 DuckDB 생성
# --------------------------------------------------

con = duckdb.connect(
    str(TEMP_DB_PATH)
)

con.execute(
    f"PRAGMA temp_directory='{temp_dir_sql}'"
)

con.execute(
    "PRAGMA threads=4"
)


# --------------------------------------------------
# 3. 입력 데이터 행 수 확인
# --------------------------------------------------

original_rows = con.execute(
    f"""
    SELECT COUNT(*)
    FROM read_csv_auto(
        '{input_glob}',
        header=true,
        union_by_name=true
    )
    """
).fetchone()[0]

print(
    f"[INFO] Input rows: "
    f"{original_rows:,}"
)


# --------------------------------------------------
# 4. Label 정규화 + 전체 중복 제거
# --------------------------------------------------

print(
    "[PROCESS] Normalizing labels "
    "and removing duplicates..."
)

con.execute(
    f"""
    CREATE TABLE deduplicated AS

    SELECT DISTINCT
        * REPLACE (
            CASE
                WHEN TRIM(Label)
                    LIKE 'Web Attack%Brute Force'
                THEN 'Web Attack - Brute Force'

                WHEN TRIM(Label)
                    LIKE 'Web Attack%Sql Injection'
                THEN 'Web Attack - Sql Injection'

                WHEN TRIM(Label)
                    LIKE 'Web Attack%XSS'
                THEN 'Web Attack - XSS'

                ELSE TRIM(Label)
            END AS Label
        )

    FROM read_csv_auto(
        '{input_glob}',
        header=true,
        union_by_name=true
    )
    """
)


# --------------------------------------------------
# 5. 중복 제거 결과 확인
# --------------------------------------------------

deduplicated_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM deduplicated
    """
).fetchone()[0]

duplicates_removed = (
    original_rows - deduplicated_rows
)

removed_rate = (
    duplicates_removed / original_rows
    if original_rows
    else 0
)

print(
    f"[INFO] Deduplicated rows: "
    f"{deduplicated_rows:,}"
)

print(
    f"[INFO] Duplicates removed: "
    f"{duplicates_removed:,}"
)


# --------------------------------------------------
# 6. Label 상태 확인
# --------------------------------------------------

label_count = con.execute(
    """
    SELECT COUNT(DISTINCT Label)
    FROM deduplicated
    """
).fetchone()[0]

null_label_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM deduplicated
    WHERE Label IS NULL
    """
).fetchone()[0]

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

print(
    f"[INFO] Label count: "
    f"{label_count}"
)

print(
    f"[INFO] Null Label rows: "
    f"{null_label_rows:,}"
)


# --------------------------------------------------
# 7. 작은 요약 파일 저장
# --------------------------------------------------

summary_df = pd.DataFrame([
    {
        "original_rows": original_rows,
        "deduplicated_rows": (
            deduplicated_rows
        ),
        "duplicates_removed": (
            duplicates_removed
        ),
        "removed_rate": removed_rate,
        "label_count": label_count,
        "null_label_rows": (
            null_label_rows
        ),
    }
])

summary_path = (
    RESULT_DIR
    / "deduplication_summary.csv"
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


# DB에 데이터가 확실히 기록되도록 연결 종료
con.close()


# --------------------------------------------------
# 8. 임시 DB를 최종 DB로 교체
# --------------------------------------------------

if FINAL_DB_PATH.exists():
    FINAL_DB_PATH.unlink()

TEMP_DB_PATH.rename(
    FINAL_DB_PATH
)


# 임시 DuckDB 작업 폴더가 비어 있으면 제거
try:
    TEMP_DIR.rmdir()
except OSError:
    pass


print()
print("[DONE] Deduplication completed.")
print(
    f"Dataset: {FINAL_DB_PATH}"
)
print(
    f"Summary: {summary_path}"
)
print(
    f"Labels: {label_path}"
)