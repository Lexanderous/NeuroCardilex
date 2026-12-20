import pandas as pd

from neurocardilex.data import clean, load_raw


def test_load_raw_converts_age_and_drops_id(raw_csv, synthetic_df):
    df = load_raw(raw_csv)
    assert "id" not in df.columns
    assert df["age"].tolist() == synthetic_df["age"].tolist()


def test_clean_keeps_valid_rows(synthetic_df):
    out, report = clean(synthetic_df)
    assert report.rows_in == len(synthetic_df)
    assert report.rows_out == len(out) > 0.95 * len(synthetic_df)


def test_clean_removes_implausible_records(synthetic_df):
    bad = pd.DataFrame([
        {**synthetic_df.iloc[0].to_dict(), "ap_hi": 16020},          # typo-level BP
        {**synthetic_df.iloc[0].to_dict(), "ap_lo": 200, "ap_hi": 120},  # diastolic > systolic
        {**synthetic_df.iloc[0].to_dict(), "height": 55},            # implausible height
        {**synthetic_df.iloc[0].to_dict(), "cholesterol": 7},        # out-of-range category
        {**synthetic_df.iloc[0].to_dict(), "gender": 0},             # invalid gender code
    ])
    out, report = clean(bad)
    assert len(out) == 0
    assert report.removed == 5
    assert report.removed_pct == 100.0


def test_clean_drops_duplicates(synthetic_df):
    doubled = pd.concat([synthetic_df, synthetic_df])
    out, _ = clean(doubled)
    assert not out.duplicated().any()
