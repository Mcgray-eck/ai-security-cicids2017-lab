# CICIDS2017 AI Security & Forensic Analysis Lab

## Overview

This repository is a hands-on portfolio project for AI-based intrusion detection and forensic-style incident analysis using the CICIDS2017 dataset.

The goal is not only to train a machine learning model, but also to analyze detection results, false positives, false negatives, and attack timelines.

## Project Goals

- Understand the CICIDS2017 dataset structure
- Build baseline intrusion detection models
- Compare model performance using precision, recall, F1-score, and confusion matrix
- Analyze false positives and false negatives
- Connect detection results to forensic-style incident interpretation
- Document the whole process in GitHub

## Dataset

CICIDS2017 was released by the Canadian Institute for Cybersecurity at the University of New Brunswick.

Official dataset page:
https://www.unb.ca/cic/datasets/ids-2017.html

## Planned Workflow

```text
Dataset review
→ Preprocessing
→ Exploratory data analysis
→ Baseline ML model
→ CNN or deep learning model
→ Evaluation
→ False positive / false negative analysis
→ Forensic-style timeline report
```

## Repository Structure

```text
.
├── docs/                 # Roadmap, threat model, references
├── reports/              # Lab reports and final report
├── src/                  # Python source code
├── notebooks/            # Experimental notebooks
├── data/                 # Dataset placeholder only; raw dataset is not uploaded
├── results/              # Metrics and figures
├── logs/                 # Sanitized sample logs
└── tests/                # Test files
```

## Security and Data Policy

- Do not upload the full raw dataset unless its license and size are appropriate.
- Do not upload private credentials, API keys, tokens, or real personal data.
- Only sanitized logs should be committed.
- This project is for defensive security learning and local analysis.

## Current Status

Status: Planning

## References

- CICIDS2017 official page: https://www.unb.ca/cic/datasets/ids-2017.html
- scikit-learn classification_report: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
- MITRE ATT&CK Network Denial of Service T1498: https://attack.mitre.org/techniques/T1498/
