from pathlib import Path

import duckdb
import pandas as pd


DB_PATH = Path(
    "data/processed/deduplicated/"
    "cicids2017_deduplicated.duckdb"
)

RESULT_DIR = Path("results/metrics")

TEST_SIZE = 0.20
RANDOM_STATE = 42

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

if not DB_PATH.exists():
    raise FileNotFoundError(
        f"DuckDB file not found: {DB_PATH}"
    )


print("[START] Creating Train/Test split...")

con = duckdb.connect(
    str(DB_PATH)
)


# --------------------------------------------------
# 1. 기존 분할 정보가 있다면 제거
# --------------------------------------------------

con.execute(
    """
    DROP VIEW IF EXISTS train_data
    """
)

con.execute(
    """
    DROP VIEW IF EXISTS test_data
    """
)

con.execute(
    """
    DROP TABLE IF EXISTS split_assignments
    """
)


# --------------------------------------------------
# 2. Label별로 80:20 층화 분할
# --------------------------------------------------

print(
    "[PROCESS] Creating stratified "
    "split assignments..."
)

con.execute(
    f"""
    CREATE TABLE split_assignments AS

    WITH ranked AS (
        SELECT
            rowid AS source_rowid,
            Label,

            ROW_NUMBER() OVER (
                PARTITION BY Label
                ORDER BY hash(
                    CAST(rowid AS VARCHAR)
                    || ':{RANDOM_STATE}'
                )
            ) AS rn,

            COUNT(*) OVER (
                PARTITION BY Label
            ) AS label_total

        FROM deduplicated
    ),

    targets AS (
        SELECT
            source_rowid,
            Label,
            rn,
            label_total,

            LEAST(
                label_total - 1,

                GREATEST(
                    1,
                    CAST(
                        ROUND(
                            label_total
                            * {TEST_SIZE}
                        )
                        AS BIGINT
                    )
                )
            ) AS test_target

        FROM ranked
    )

    SELECT
        source_rowid,

        CASE
            WHEN rn <= test_target
            THEN TRUE
            ELSE FALSE
        END AS is_test

    FROM targets
    """
)


# --------------------------------------------------
# 3. Train/Test View 생성
# --------------------------------------------------

con.execute(
    """
    CREATE VIEW train_data AS

    SELECT d.*
    FROM deduplicated AS d

    JOIN split_assignments AS s
        ON d.rowid = s.source_rowid

    WHERE s.is_test = FALSE
    """
)

con.execute(
    """
    CREATE VIEW test_data AS

    SELECT d.*
    FROM deduplicated AS d

    JOIN split_assignments AS s
        ON d.rowid = s.source_rowid

    WHERE s.is_test = TRUE
    """
)


# --------------------------------------------------
# 4. 전체 행 수 확인
# --------------------------------------------------

total_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM deduplicated
    """
).fetchone()[0]

train_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM train_data
    """
).fetchone()[0]

test_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM test_data
    """
).fetchone()[0]


print(
    f"[INFO] Total: "
    f"{total_rows:,}"
)

print(
    f"[INFO] Train: "
    f"{train_rows:,}"
)

print(
    f"[INFO] Test: "
    f"{test_rows:,}"
)


# --------------------------------------------------
# 5. Label별 분할 결과 확인
# --------------------------------------------------

distribution_df = con.execute(
    """
    SELECT
        d.Label AS label,

        COUNT(*) FILTER (
            WHERE s.is_test = FALSE
        ) AS train_count,

        COUNT(*) FILTER (
            WHERE s.is_test = TRUE
        ) AS test_count,

        COUNT(*) AS total_count,

        (
            COUNT(*) FILTER (
                WHERE s.is_test = TRUE
            )
            * 1.0
            / COUNT(*)
        ) AS test_ratio

    FROM deduplicated AS d

    JOIN split_assignments AS s
        ON d.rowid = s.source_rowid

    GROUP BY d.Label
    ORDER BY d.Label
    """
).df()


# --------------------------------------------------
# 6. 분할 무결성 검증
# --------------------------------------------------

assignment_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM split_assignments
    """
).fetchone()[0]

duplicate_assignments = con.execute(
    """
    SELECT COUNT(*)
    FROM (
        SELECT
            source_rowid
        FROM split_assignments
        GROUP BY source_rowid
        HAVING COUNT(*) > 1
    )
    """
).fetchone()[0]


row_count_ok = (
    train_rows + test_rows
    == total_rows
)

assignment_count_ok = (
    assignment_rows
    == total_rows
)

duplicate_assignment_ok = (
    duplicate_assignments == 0
)

validation_passed = (
    row_count_ok
    and assignment_count_ok
    and duplicate_assignment_ok
)


# --------------------------------------------------
# 7. 작은 결과 CSV 저장
# --------------------------------------------------

summary_df = pd.DataFrame([
    {
        "total_rows": total_rows,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "actual_test_ratio": (
            test_rows / total_rows
        ),
        "target_test_ratio": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "assignment_rows": (
            assignment_rows
        ),
        "duplicate_assignments": (
            duplicate_assignments
        ),
        "validation_passed": (
            validation_passed
        ),
    }
])

summary_path = (
    RESULT_DIR
    / "deduplicated_split_summary.csv"
)

distribution_path = (
    RESULT_DIR
    / "deduplicated_split_label_distribution.csv"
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


con.close()


print()

if validation_passed:
    print(
        "[PASS] Train/Test split "
        "validation passed."
    )
else:
    print(
        "[FAIL] Train/Test split "
        "validation failed."
    )

print(
    f"Summary: {summary_path}"
)

print(
    "Label distribution: "
    f"{distribution_path}"
)