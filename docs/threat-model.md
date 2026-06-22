# Threat Model

## Target

A machine learning based intrusion detection pipeline trained and evaluated on CICIDS2017.

## Assets

- Network traffic flow records
- Attack labels
- Model files
- Evaluation metrics
- Analysis reports
- Sanitized logs

## Threats Considered

This first project focuses on detection and analysis, not adversarial attacks against the model.

Primary focus:

- Incorrect detection
- False positives
- False negatives
- Misleading accuracy due to class imbalance
- Poorly documented preprocessing
- Unclear connection between ML output and security interpretation

## Out of Scope

- Attacking real networks
- Deploying the model to production
- Bypassing live security systems
- Using private network traffic without authorization
- Uploading secrets or sensitive data

## Later Expansion

After this project, the portfolio can expand into AI system security topics:

- Prompt injection
- RAG poisoning
- Excessive agency
- Sensitive information disclosure
- Model supply chain risk
