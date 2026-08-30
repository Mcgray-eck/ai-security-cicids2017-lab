from pathlib import Path

import duckdb
import joblib
import pandas as pd

from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler


DB_PATH = Path(
    "data/processed/deduplicated/"
    "cicids2017_deduplicated.duckdb"
)

MODEL_DIR = Path("results/models")
METRIC_DIR = Path("results/metrics")

MODEL_PATH = (
    MODEL_DIR / "baseline_sgd_logistic.joblib"
)

TRAINING_SUMMARY_PATH = (
    METRIC_DIR / "baseline_training_summary.csv"
)

BATCH_SIZE = 50_000
RANDOM_STATE = 42


MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

METRIC_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


if not DB_PATH.exists():
    raise FileNotFoundError(
        f"DuckDB file not found: {DB_PATH}"
    )


print("[START] Baseline model training started.")


# --------------------------------------------------
# 1. DuckDB 연결
# --------------------------------------------------

con = duckdb.connect(
    str(DB_PATH),
    read_only=True,
)


# --------------------------------------------------
# 2. Label 목록 확인
# --------------------------------------------------

classes = [
    row[0]
    for row in con.execute(
        """
        SELECT DISTINCT Label
        FROM train_data
        ORDER BY Label
        """
    ).fetchall()
]

print(
    f"[INFO] Classes: {len(classes)}"
)


# --------------------------------------------------
# 3. Train 행 수 확인
# --------------------------------------------------

train_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM train_data
    """
).fetchone()[0]

print(
    f"[INFO] Train rows: "
    f"{train_rows:,}"
)


# --------------------------------------------------
# 4. rowid 범위 확인
# --------------------------------------------------

max_rowid = con.execute(
    """
    SELECT MAX(source_rowid)
    FROM split_assignments
    """
).fetchone()[0]


# --------------------------------------------------
# 5. Feature 이름 확인
# --------------------------------------------------

sample_df = con.execute(
    """
    SELECT *
    FROM train_data
    LIMIT 1
    """
).df()

feature_columns = [
    column
    for column in sample_df.columns
    if column != "Label"
]

print(
    f"[INFO] Features: "
    f"{len(feature_columns)}"
)


# --------------------------------------------------
# 6. StandardScaler 준비
# --------------------------------------------------

scaler = StandardScaler()


# --------------------------------------------------
# 7. 첫 번째 패스:
#    Feature 평균과 표준편차 계산
# --------------------------------------------------

print()
print(
    "[PASS 1/2] Fitting feature scaler..."
)

processed_rows = 0


for start_rowid in range(
    0,
    max_rowid + 1,
    BATCH_SIZE,
):
    end_rowid = (
        start_rowid + BATCH_SIZE
    )

    batch = con.execute(
        f"""
        SELECT d.*
        FROM deduplicated AS d

        JOIN split_assignments AS s
            ON d.rowid = s.source_rowid

        WHERE
            s.is_test = FALSE
            AND d.rowid >= {start_rowid}
            AND d.rowid < {end_rowid}
        """
    ).df()

    if batch.empty:
        continue

    X = batch[
        feature_columns
    ]

    scaler.partial_fit(X)

    processed_rows += len(batch)

    print(
        f"[SCALER] "
        f"{processed_rows:,}"
        f"/{train_rows:,}"
    )


# --------------------------------------------------
# 8. Baseline 모델 준비
# --------------------------------------------------

model = SGDClassifier(
    loss="log_loss",
    random_state=RANDOM_STATE,
    alpha=0.0001,
    average=True,
)


# --------------------------------------------------
# 9. 두 번째 패스:
#    실제 모델 학습
# --------------------------------------------------

print()
print(
    "[PASS 2/2] Training classifier..."
)

processed_rows = 0
first_batch = True


for start_rowid in range(
    0,
    max_rowid + 1,
    BATCH_SIZE,
):
    end_rowid = (
        start_rowid + BATCH_SIZE
    )

    batch = con.execute(
        f"""
        SELECT d.*
        FROM deduplicated AS d

        JOIN split_assignments AS s
            ON d.rowid = s.source_rowid

        WHERE
            s.is_test = FALSE
            AND d.rowid >= {start_rowid}
            AND d.rowid < {end_rowid}
        """
    ).df()

    if batch.empty:
        continue

    X = batch[
        feature_columns
    ]

    y = (
        batch["Label"]
        .astype(str)
    )

    X_scaled = scaler.transform(X)

    if first_batch:
        model.partial_fit(
            X_scaled,
            y,
            classes=classes,
        )

        first_batch = False

    else:
        model.partial_fit(
            X_scaled,
            y,
        )

    processed_rows += len(batch)

    print(
        f"[TRAIN] "
        f"{processed_rows:,}"
        f"/{train_rows:,}"
    )


# --------------------------------------------------
# 10. 모델 저장
# --------------------------------------------------

model_bundle = {
    "model": model,
    "scaler": scaler,
    "feature_columns": (
        feature_columns
    ),
    "classes": classes,
    "random_state": (
        RANDOM_STATE
    ),
}


joblib.dump(
    model_bundle,
    MODEL_PATH,
)


# --------------------------------------------------
# 11. 학습 결과 요약 저장
# --------------------------------------------------

summary_df = pd.DataFrame([
    {
        "model": (
            "SGDClassifier-log_loss"
        ),
        "train_rows": train_rows,
        "feature_count": (
            len(feature_columns)
        ),
        "class_count": (
            len(classes)
        ),
        "batch_size": BATCH_SIZE,
        "random_state": (
            RANDOM_STATE
        ),
    }
])


summary_df.to_csv(
    TRAINING_SUMMARY_PATH,
    index=False,
    encoding="utf-8-sig",
)


con.close()


print()
print(
    "[DONE] Baseline model "
    "training completed."
)

print(
    f"Model: {MODEL_PATH}"
)

print(
    "Summary: "
    f"{TRAINING_SUMMARY_PATH}"
)