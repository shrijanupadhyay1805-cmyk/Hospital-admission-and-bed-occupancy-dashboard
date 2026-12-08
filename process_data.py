"""Validate admissions, flag stay edge cases, and build daily occupancy CSVs."""

from pathlib import Path

import pandas as pd

from database import _compute_daily_occupancy

DATA_DIR = Path(__file__).parent / "data"
ADMISSION_COLUMNS = {
    "admission_id",
    "patient_id",
    "department",
    "admission_datetime",
    "discharge_datetime",
    "admission_type",
}


def flag_overlapping_stays(admissions: pd.DataFrame, now: pd.Timestamp) -> pd.Series:
    """Return boolean Series marking admissions that overlap another stay for the same patient."""
    adm = admissions.copy()
    adm["_admit"] = pd.to_datetime(adm["admission_datetime"])
    adm["_disch"] = pd.to_datetime(adm["discharge_datetime"], errors="coerce").fillna(now)
    overlaps = pd.Series(False, index=adm.index)

    for _, grp in adm.groupby("patient_id"):
        if len(grp) < 2:
            continue
        ordered = grp.sort_values("_admit")
        max_end = None
        prev_idx = None
        for idx, row in ordered.iterrows():
            if max_end is not None and row["_admit"] < max_end:
                overlaps.loc[idx] = True
                if prev_idx is not None:
                    overlaps.loc[prev_idx] = True
            if max_end is None or row["_disch"] > max_end:
                max_end = row["_disch"]
                prev_idx = idx
    return overlaps


def main():
    admissions = pd.read_csv(DATA_DIR / "admissions.csv")
    capacity = pd.read_csv(DATA_DIR / "bed_capacity.csv")

    missing = ADMISSION_COLUMNS - set(admissions.columns)
    if missing:
        raise ValueError(f"Admissions file is missing columns: {sorted(missing)}")
    if admissions["admission_id"].duplicated().any():
        raise ValueError("admission_id must be unique")

    admissions["admission_datetime"] = pd.to_datetime(
        admissions["admission_datetime"], errors="raise"
    )
    admissions["discharge_datetime"] = pd.to_datetime(
        admissions["discharge_datetime"], errors="coerce"
    )
    invalid = (
        admissions["discharge_datetime"].notna()
        & (admissions["discharge_datetime"] < admissions["admission_datetime"])
    )
    if invalid.any():
        raise ValueError("Discharge time cannot be before admission time")

    now = pd.Timestamp.now().floor("s")
    # Keep length_of_stay_days NULL for open stays so ALOS is not distorted
    admissions["length_of_stay_days"] = (
        (admissions["discharge_datetime"] - admissions["admission_datetime"])
        .dt.total_seconds()
        .div(86400)
        .round(2)
    )
    admissions["is_same_day_discharge"] = (
        admissions["discharge_datetime"].notna()
        & (
            admissions["admission_datetime"].dt.normalize()
            == admissions["discharge_datetime"].dt.normalize()
        )
    )
    admissions["is_missing_discharge"] = admissions["discharge_datetime"].isna()
    admissions["is_overlapping_stay"] = flag_overlapping_stays(admissions, now)
    admissions.to_csv(DATA_DIR / "admissions_clean.csv", index=False)

    if capacity["department"].duplicated().any():
        raise ValueError("Each department must have exactly one capacity row")
    if (capacity["staffed_beds"] < 0).any():
        raise ValueError("staffed_beds cannot be negative")

    departments = set(admissions["department"].dropna())
    missing_capacity = departments - set(capacity["department"])
    if missing_capacity:
        raise ValueError(
            f"Missing bed capacity for departments: {sorted(missing_capacity)}"
        )

    occupancy = _compute_daily_occupancy(admissions, capacity)
    occupancy.to_csv(DATA_DIR / "daily_occupancy.csv", index=False)
    print(
        "Created admissions_clean.csv and daily_occupancy.csv "
        f"(same-day={int(admissions['is_same_day_discharge'].sum())}, "
        f"missing-discharge={int(admissions['is_missing_discharge'].sum())}, "
        f"overlapping={int(admissions['is_overlapping_stay'].sum())})"
    )


if __name__ == "__main__":
    main()
