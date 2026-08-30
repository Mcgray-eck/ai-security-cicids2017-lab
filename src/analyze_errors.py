from pathlib import Path

import pandas as pd


RESULT_DIR = Path("results/metrics")

CONFUSION_PATH = (
    RESULT_DIR
    / "baseline_confusion_matrix.csv"
)

SUMMARY_PATH = (
    RESULT_DIR
    / "baseline_security_error_summary.csv"
)

MISSES_PATH = (
    RESULT_DIR
    / "baseline_attack_misses.csv"
)

FALSE_ALARM_PATH = (
    RESULT_DIR
    / "baseline_benign_false_alarms.csv"
)

TOP_CONFUSION_PATH = (
    RESULT_DIR
    / "baseline_top_confusions.csv"
)


if not CONFUSION_PATH.exists():
    raise FileNotFoundError(
        f"Confusion matrix not found: "
        f"{CONFUSION_PATH}"
    )


print("[START] Security error analysis started.")


# --------------------------------------------------
# 1. Confusion Matrix 불러오기
# --------------------------------------------------

confusion = pd.read_csv(
    CONFUSION_PATH,
    index_col=0,
)

confusion.index = (
    confusion.index
    .astype(str)
    .str.strip()
)

confusion.columns = (
    confusion.columns
    .astype(str)
    .str.strip()
)


if "BENIGN" not in confusion.index:
    raise ValueError(
        "BENIGN label not found."
    )


labels = list(
    confusion.index
)

attack_labels = [
    label
    for label in labels
    if label != "BENIGN"
]


# --------------------------------------------------
# 2. 전체 Test 데이터 규모
# --------------------------------------------------

total_test_rows = int(
    confusion.to_numpy().sum()
)

benign_rows = int(
    confusion.loc["BENIGN"].sum()
)

attack_rows = (
    total_test_rows
    - benign_rows
)


# --------------------------------------------------
# 3. 보안 관점의 미탐
#
# 실제 공격
# → BENIGN으로 예측
# --------------------------------------------------

attacks_predicted_benign = int(
    confusion.loc[
        attack_labels,
        "BENIGN",
    ].sum()
)

attacks_detected_as_attack = (
    attack_rows
    - attacks_predicted_benign
)

binary_attack_recall = (
    attacks_detected_as_attack
    / attack_rows
    if attack_rows
    else 0
)


# --------------------------------------------------
# 4. 보안 관점의 오탐
#
# 실제 BENIGN
# → 공격으로 예측
# --------------------------------------------------

benign_predicted_attack = int(
    confusion.loc[
        "BENIGN",
        attack_labels,
    ].sum()
)

benign_false_alarm_rate = (
    benign_predicted_attack
    / benign_rows
    if benign_rows
    else 0
)


# --------------------------------------------------
# 5. 공격별 미탐 분석
# --------------------------------------------------

miss_rows = []


for label in attack_labels:
    support = int(
        confusion.loc[label].sum()
    )

    missed_as_benign = int(
        confusion.loc[
            label,
            "BENIGN",
        ]
    )

    detected_as_attack = (
        support
        - missed_as_benign
    )

    miss_rate = (
        missed_as_benign
        / support
        if support
        else 0
    )

    miss_rows.append({
        "label": label,
        "support": support,
        "missed_as_benign": (
            missed_as_benign
        ),
        "detected_as_any_attack": (
            detected_as_attack
        ),
        "miss_rate": miss_rate,
    })


miss_df = pd.DataFrame(
    miss_rows
).sort_values(
    [
        "missed_as_benign",
        "miss_rate",
    ],
    ascending=False,
)


# --------------------------------------------------
# 6. 정상 트래픽의 공격별 오탐 분석
# --------------------------------------------------

false_alarm_rows = []


for label in attack_labels:
    count = int(
        confusion.loc[
            "BENIGN",
            label,
        ]
    )

    if count > 0:
        false_alarm_rows.append({
            "predicted_attack": label,
            "benign_false_alarms": count,
            "share_of_benign": (
                count / benign_rows
            ),
        })


false_alarm_df = pd.DataFrame(
    false_alarm_rows
)

if not false_alarm_df.empty:
    false_alarm_df = (
        false_alarm_df
        .sort_values(
            "benign_false_alarms",
            ascending=False,
        )
    )


# --------------------------------------------------
# 7. 가장 많이 발생한 오분류 조합
# --------------------------------------------------

confusion_rows = []


for actual_label in labels:
    for predicted_label in labels:

        if (
            actual_label
            == predicted_label
        ):
            continue

        count = int(
            confusion.loc[
                actual_label,
                predicted_label,
            ]
        )

        if count == 0:
            continue

        confusion_rows.append({
            "actual_label": (
                actual_label
            ),
            "predicted_label": (
                predicted_label
            ),
            "count": count,
        })


top_confusion_df = pd.DataFrame(
    confusion_rows
)

if not top_confusion_df.empty:
    top_confusion_df = (
        top_confusion_df
        .sort_values(
            "count",
            ascending=False,
        )
        .head(30)
    )


# --------------------------------------------------
# 8. 전체 보안 관점 요약
# --------------------------------------------------

summary_df = pd.DataFrame([
    {
        "total_test_rows": (
            total_test_rows
        ),
        "benign_rows": (
            benign_rows
        ),
        "attack_rows": (
            attack_rows
        ),
        "attacks_predicted_benign": (
            attacks_predicted_benign
        ),
        "attacks_detected_as_attack": (
            attacks_detected_as_attack
        ),
        "binary_attack_recall": (
            binary_attack_recall
        ),
        "benign_predicted_attack": (
            benign_predicted_attack
        ),
        "benign_false_alarm_rate": (
            benign_false_alarm_rate
        ),
    }
])


# --------------------------------------------------
# 9. 결과 저장
# --------------------------------------------------

summary_df.to_csv(
    SUMMARY_PATH,
    index=False,
    encoding="utf-8-sig",
)

miss_df.to_csv(
    MISSES_PATH,
    index=False,
    encoding="utf-8-sig",
)

false_alarm_df.to_csv(
    FALSE_ALARM_PATH,
    index=False,
    encoding="utf-8-sig",
)

top_confusion_df.to_csv(
    TOP_CONFUSION_PATH,
    index=False,
    encoding="utf-8-sig",
)


# --------------------------------------------------
# 10. 터미널 출력
# --------------------------------------------------

print()
print("[DONE] Security error analysis completed.")

print(
    f"Attack rows: "
    f"{attack_rows:,}"
)

print(
    "Attacks predicted as BENIGN: "
    f"{attacks_predicted_benign:,}"
)

print(
    "Attack detection recall "
    "(binary view): "
    f"{binary_attack_recall:.4f}"
)

print(
    "BENIGN predicted as attack: "
    f"{benign_predicted_attack:,}"
)

print(
    "BENIGN false alarm rate: "
    f"{benign_false_alarm_rate:.4f}"
)

print(
    f"Summary: {SUMMARY_PATH}"
)

print(
    f"Attack misses: {MISSES_PATH}"
)

print(
    f"False alarms: "
    f"{FALSE_ALARM_PATH}"
)

print(
    f"Top confusions: "
    f"{TOP_CONFUSION_PATH}"
)