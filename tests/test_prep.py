import pandas as pd

from features import clean


def test_clean_handles_blank_total_charges_and_target():
    raw = pd.DataFrame(
        {"TotalCharges": [" ", "10.5"], "SeniorCitizen": ["0", "1"], "Churn": ["Yes", "No"]}
    )
    df = clean(raw)
    assert df["TotalCharges"].tolist() == [0.0, 10.5]
    assert df["Churn"].tolist() == [1, 0]
