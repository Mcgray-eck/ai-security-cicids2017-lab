from src.evaluate import make_classification_report


def test_make_classification_report():
    y_true = ["BENIGN", "ATTACK", "BENIGN"]
    y_pred = ["BENIGN", "ATTACK", "ATTACK"]
    report = make_classification_report(y_true, y_pred, output_dict=True)
    assert "BENIGN" in report
    assert "ATTACK" in report
