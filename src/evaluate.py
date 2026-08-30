from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd


DB_PATH = Path(
    "data/processed/deduplicated/"
    "cicids2017_deduplicated.duckdb"
)

MODEL_PATH = Path(
    "results/models/"
    "baseline_sgd_logistic.joblib"
)

RESULT_DIR = Path("results/metrics")

OVERALL_PATH = (
    RESULT_DIR / "baseline_overall_metrics.csv"
)

REPORT_PATH = (
    RESULT_DIR / "baseline_classification_report.csv"
)

CONFUSION_PATH = (
    RESULT_DIR / "baseline_confusion_matrix.csv"
)

BATCH_SIZE = 50_000


RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


if not DB_PATH.exists():
    raise FileNotFoundError(
        f"DuckDB file not found: {DB_PATH}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )


print("[START] Baseline evaluation started.")


# --------------------------------------------------
# 1. 학습된 모델 불러오기
# --------------------------------------------------

bundle = joblib.load(
    MODEL_PATH
)

model = bundle["model"]
scaler = bundle["scaler"]
feature_columns = bundle[
    "feature_columns"
]
classes = bundle["classes"]

class_count = len(classes)

class_to_index = {
    label: index
    for index, label in enumerate(classes)
}


print(
    f"[INFO] Classes: {class_count}"
)

print(
    f"[INFO] Features: "
    f"{len(feature_columns)}"
)


# --------------------------------------------------
# 2. DuckDB 연결
# --------------------------------------------------

con = duckdb.connect(
    str(DB_PATH),
    read_only=True,
)


test_rows = con.execute(
    """
    SELECT COUNT(*)
    FROM test_data
    """
).fetchone()[0]

print(
    f"[INFO] Test rows: "
    f"{test_rows:,}"
)


max_rowid = con.execute(
    """
    SELECT MAX(source_rowid)
    FROM split_assignments
    """
).fetchone()[0]


# --------------------------------------------------
# 3. 전체 Confusion Matrix 준비
# --------------------------------------------------

confusion = np.zeros(
    (
        class_count,
        class_count,
    ),
    dtype=np.int64,
)

processed_rows = 0
correct_rows = 0


# --------------------------------------------------
# 4. Test 데이터를 Batch 단위로 평가
# --------------------------------------------------

print()
print("[EVALUATE] Predicting test data...")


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
            s.is_test = TRUE
            AND d.rowid >= {start_rowid}
            AND d.rowid < {end_rowid}
        """
    ).df()

    if batch.empty:
        continue

    X = batch[
        feature_columns
    ]

    y_true = (
        batch["Label"]
        .astype(str)
        .to_numpy()
    )

    X_scaled = scaler.transform(
        X
    )

    y_pred = model.predict(
        X_scaled
    )

    correct_rows += int(
        np.sum(
            y_true == y_pred
        )
    )

    # 현재 Batch의 정답/예측을
    # 전체 Confusion Matrix에 누적
    for true_label, pred_label in zip(
        y_true,
        y_pred,
    ):
        true_index = class_to_index[
            true_label
        ]

        pred_index = class_to_index[
            pred_label
        ]

        confusion[
            true_index,
            pred_index
        ] += 1

    processed_rows += len(batch)

    print(
        f"[TEST] "
        f"{processed_rows:,}"
        f"/{test_rows:,}"
    )


con.close()


# --------------------------------------------------
# 5. Accuracy 계산
# --------------------------------------------------

accuracy = (
    correct_rows / test_rows
)


# --------------------------------------------------
# 6. 클래스별 Precision / Recall / F1
# --------------------------------------------------

report_rows = []

precision_values = []
recall_values = []
f1_values = []
supports = []


for index, label in enumerate(
    classes
):
    tp = int(
        confusion[index, index]
    )

    fp = int(
        confusion[:, index].sum()
        - tp
    )

    fn = int(
        confusion[index, :].sum()
        - tp
    )

    support = int(
        confusion[index, :].sum()
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (
            precision + recall
        ) > 0
        else 0.0
    )

    report_rows.append({
        "label": label,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "support": support,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
    })

    precision_values.append(
        precision
    )

    recall_values.append(
        recall
    )

    f1_values.append(
        f1
    )

    supports.append(
        support
    )


# --------------------------------------------------
# 7. Macro / Weighted 평균
# --------------------------------------------------

macro_precision = float(
    np.mean(
        precision_values
    )
)

macro_recall = float(
    np.mean(
        recall_values
    )
)

macro_f1 = float(
    np.mean(
        f1_values
    )
)


support_array = np.array(
    supports,
    dtype=float,
)

total_support = (
    support_array.sum()
)


weighted_precision = float(
    np.average(
        precision_values,
        weights=support_array,
    )
)

weighted_recall = float(
    np.average(
        recall_values,
        weights=support_array,
    )
)

weighted_f1 = float(
    np.average(
        f1_values,
        weights=support_array,
    )
)


# --------------------------------------------------
# 8. 결과 DataFrame 생성
# --------------------------------------------------

overall_df = pd.DataFrame([
    {
        "model": (
            "SGDClassifier-log_loss"
        ),
        "test_rows": test_rows,
        "accuracy": accuracy,
        "macro_precision": (
            macro_precision
        ),
        "macro_recall": (
            macro_recall
        ),
        "macro_f1": macro_f1,
        "weighted_precision": (
            weighted_precision
        ),
        "weighted_recall": (
            weighted_recall
        ),
        "weighted_f1": (
            weighted_f1
        ),
    }
])


report_df = pd.DataFrame(
    report_rows
)


confusion_df = pd.DataFrame(
    confusion,
    index=classes,
    columns=classes,
)

confusion_df.index.name = (
    "actual_label"
)


# --------------------------------------------------
# 9. CSV 저장
# --------------------------------------------------

overall_df.to_csv(
    OVERALL_PATH,
    index=False,
    encoding="utf-8-sig",
)

report_df.to_csv(
    REPORT_PATH,
    index=False,
    encoding="utf-8-sig",
)

confusion_df.to_csv(
    CONFUSION_PATH,
    encoding="utf-8-sig",
)


# --------------------------------------------------
# 10. 터미널 결과 출력
# --------------------------------------------------

print()
print("[DONE] Baseline evaluation completed.")

print(
    f"Accuracy: "
    f"{accuracy:.4f}"
)

print(
    f"Macro F1: "
    f"{macro_f1:.4f}"
)

print(
    f"Weighted F1: "
    f"{weighted_f1:.4f}"
)

print(
    f"Overall: {OVERALL_PATH}"
)

print(
    f"Report: {REPORT_PATH}"
)

print(
    f"Confusion Matrix: "
    f"{CONFUSION_PATH}"
)