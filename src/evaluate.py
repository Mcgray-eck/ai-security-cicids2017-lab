"""
Evaluation helpers for intrusion detection models.
"""

from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd


def make_classification_report(y_true, y_pred, output_dict: bool = True):
    return classification_report(y_true, y_pred, output_dict=output_dict, zero_division=0)


def make_confusion_matrix(y_true, y_pred, labels=None) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=labels, columns=labels) if labels is not None else pd.DataFrame(cm)
