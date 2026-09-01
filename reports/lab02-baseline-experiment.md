# Lab 02: CICIDS2017 Baseline Intrusion Detection Experiment

## 1. Objective

This experiment builds an end-to-end baseline intrusion detection pipeline using the CICIDS2017 MachineLearningCSV dataset.

The main goals are:

- inspect and clean the CICIDS2017 flow dataset,
- remove invalid and duplicated samples,
- preserve class distributions during Train/Test splitting,
- train a simple baseline classifier,
- evaluate both overall and per-class performance,
- analyze false alarms and missed attacks from an intrusion detection perspective.

The purpose of this experiment is not to maximize model performance.

Instead, the baseline is used to identify weaknesses in a simple machine-learning intrusion detection approach and provide a reference point for later experiments.


## 2. Dataset

The experiment uses the CICIDS2017 MachineLearningCSV files.

Initial dataset structure:

- CSV files: 8
- Columns per file: 79
- Initial rows: 2,830,743
- Final attack/benign labels: 15

Each row represents a network flow summarized through statistical features rather than a single network packet.

The `Label` column represents the ground-truth traffic class.


## 3. Initial Dataset Inspection

The first inspection identified severe class imbalance.

Large classes contained tens or hundreds of thousands of samples, while some attack classes contained very few samples.

Examples include:

- Heartbleed: 11 samples
- Infiltration: 36 samples
- Web Attack - Sql Injection: 21 samples

This imbalance means that overall accuracy alone may provide a misleading view of intrusion detection performance.


## 4. Data Quality Inspection

The dataset was inspected for:

- missing values,
- positive infinity,
- negative infinity,
- duplicate rows.

The initial quality inspection found:

- missing values: 1,358
- positive infinity values: 4,376
- negative infinity values: 0

Most invalid values were concentrated in:

- `Flow Bytes/s`
- `Flow Packets/s`

A separate analysis identified 2,867 rows containing at least one invalid value.


## 5. Preprocessing

The first preprocessing policy was intentionally simple and reproducible.

The following procedure was applied:

1. Convert positive and negative infinity values to missing values.
2. Remove rows containing missing values.
3. Preserve the original raw dataset separately.

Rows before preprocessing:

- 2,830,743

Invalid rows removed:

- 2,867

Rows after preprocessing:

- 2,827,876

A validation step confirmed:

- missing values: 0
- positive infinity values: 0
- negative infinity values: 0


## 6. Duplicate Removal

Initial chunk-level inspection suggested that the dataset contained a large number of duplicate rows.

Because duplicate flows appearing in both training and test data can inflate evaluation performance, exact duplicate removal was performed over the complete processed dataset using DuckDB.

Rows before deduplication:

- 2,827,876

Rows after deduplication:

- 2,520,798

Exact duplicate rows removed:

- 307,078

The deduplicated dataset was stored in DuckDB rather than duplicated into another large CSV file.

This reduced unnecessary disk usage and allowed subsequent processing to operate directly on the database.


## 7. Label Normalization

Some Web Attack labels contained malformed characters during inspection.

They were normalized to:

- `Web Attack - Brute Force`
- `Web Attack - Sql Injection`
- `Web Attack - XSS`

Validation of the deduplicated dataset confirmed:

- rows: 2,520,798
- unique labels: 15
- null labels: 0


## 8. Train/Test Split

The deduplicated dataset was divided into training and test sets using an approximately 80:20 stratified split.

The purpose of stratification was to preserve the relative distribution of each class.

Final split:

- Total: 2,520,798
- Train: 2,016,639
- Test: 504,159

Rare classes were preserved in both sets where possible.

Examples:

| Label | Train | Test | Total |
| --- | ---: | ---: | ---: |
| Heartbleed | 9 | 2 | 11 |
| Infiltration | 29 | 7 | 36 |
| Web Attack - Sql Injection | 17 | 4 | 21 |

Instead of creating large `train.csv` and `test.csv` copies, the split assignment was stored inside DuckDB.

Views were then used to access the Train and Test subsets without duplicating the full dataset.


## 9. Baseline Model

The first baseline model used:

- `SGDClassifier`
- `loss="log_loss"`
- `StandardScaler`
- batch-based incremental training

This configuration provides a Logistic Regression-style linear classifier that can be trained incrementally using `partial_fit()`.

Incremental learning was selected because the training set contains more than two million rows.

The feature scaling process and classifier training were performed in two passes:

1. estimate feature scaling statistics,
2. train the classifier using the scaled features.

No advanced class balancing or hyperparameter optimization was applied.

The objective was to establish a simple reference baseline.


## 10. Overall Evaluation Results

The baseline was evaluated on 504,159 test samples.

| Metric | Result |
| --- | ---: |
| Accuracy | 0.9364 |
| Weighted F1 | 0.9270 |
| Macro F1 | 0.3172 |

At first glance, an accuracy of 93.64% appears strong.

However, the large difference between Weighted F1 and Macro F1 indicates that performance is highly uneven across classes.

The high Weighted F1 is strongly influenced by large classes such as BENIGN.

Macro F1 assigns equal importance to each class and therefore exposes poor performance on minority attack classes.


## 11. Per-Class Observations

Several common classes were detected relatively well.

Examples include:

| Label | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| BENIGN | 0.933 | 0.996 | 0.964 |
| DoS Hulk | 0.972 | 0.849 | 0.906 |
| DDoS | 0.986 | 0.621 | 0.762 |
| PortScan | 0.950 | 0.442 | 0.603 |

However, several minority attack classes were detected very poorly.

The baseline produced zero recall for classes including:

- Bot
- FTP-Patator
- SSH-Patator
- Heartbleed
- several Web Attack classes

This demonstrates that strong aggregate accuracy does not imply reliable attack detection across all attack categories.


## 12. Security-Oriented Error Analysis

The multiclass results were also analyzed from a binary security perspective:

- BENIGN = normal traffic
- every other label = attack traffic

Results:

- Actual attack rows: 85,148
- Attacks predicted as BENIGN: 30,102
- Attack detection recall: 64.65%
- Attack miss rate: 35.35%
- BENIGN predicted as attack: 1,485
- BENIGN false alarm rate: approximately 0.35%

The model therefore exhibits a clear asymmetric behavior.

It produces relatively few false alarms but misses a substantial fraction of real attacks.

From an IDS perspective, this is an important weakness because missed attacks may be more costly than occasional false alarms.


## 13. Main Finding

The central result of this experiment is that high overall accuracy can hide poor intrusion detection capability on minority attack classes.

The baseline achieved:

- 93.64% Accuracy
- 92.70% Weighted F1

but only:

- 31.72% Macro F1
- 64.65% attack detection recall

Approximately 35.35% of actual attack flows were classified as BENIGN.

Therefore, evaluating an imbalanced intrusion detection dataset using accuracy alone can significantly overestimate practical security performance.


## 14. Limitations

This experiment is intentionally a baseline and has several limitations.

First, no class weighting, oversampling, undersampling, or other imbalance-handling technique was applied.

Second, only a simple linear classifier was evaluated.

Third, although exact duplicate rows were removed before Train/Test splitting, the current split is still a stratified random split.

Flows originating from the same day or attack scenario may therefore appear in both Train and Test sets even if the rows themselves are not identical.

This may produce a less demanding evaluation than a temporal or scenario-based holdout.

Finally, extremely rare classes such as Heartbleed contain too few test samples for statistically reliable class-level conclusions.


## 15. Next Experiments

Future experiments can compare the baseline against:

- class-weighted models,
- under/oversampling methods,
- Random Forest,
- gradient-boosted tree models,
- neural network models,
- CNN-based approaches,
- binary BENIGN-vs-ATTACK classification,
- alternative Train/Test splitting strategies.

A particularly important follow-up experiment is to compare the current stratified random split against a stricter day-based or scenario-based split.


## 16. Reproducibility

Large CICIDS2017 dataset files and trained model binaries are not committed to the repository.

Instead, the repository contains:

- preprocessing code,
- validation code,
- deduplication code,
- split generation code,
- model training code,
- evaluation code,
- error-analysis code,
- summarized experiment results.

This allows the experiment to be reproduced from a locally obtained copy of the CICIDS2017 dataset while keeping the Git repository lightweight.


## 17. Experiment Pipeline

```text
CICIDS2017 MachineLearningCSV
        |
        v
Dataset Inspection
        |
        v
Data Quality Inspection
        |
        v
Invalid Row Removal
2,830,743 -> 2,827,876
        |
        v
Exact Duplicate Removal
2,827,876 -> 2,520,798
        |
        v
Label Normalization
        |
        v
Stratified Train/Test Split
Train: 2,016,639
Test :   504,159
        |
        v
StandardScaler
        |
        v
SGD Logistic Baseline
        |
        v
Multiclass Evaluation
        |
        v
Security Error Analysis
        |
        v
Accuracy: 93.64%
Macro F1: 31.72%
Attack Detection Recall: 64.65%