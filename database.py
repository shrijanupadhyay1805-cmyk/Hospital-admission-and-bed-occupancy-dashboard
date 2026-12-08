"""SQLite database initialization, synthetic data seeding, stay audits, and KPI queries."""

from __future__ import annotations

import random
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "hospital.db"

DEFAULT_CAPACITY = {
    "Emergency": 20,
    "ICU": 15,
    "Medical": 60,
    "Surgical": 40,
}

DEPARTMENT_WEIGHTS = {
    "Emergency": 24,
    "ICU": 12,
    "Medical": 36,
    "Surgical": 28,
}

ADMISSION_TYPES = ["Emergency", "Elective", "Transfer"]
STALE_OPEN_DAYS = 30


@contextmanager
def get_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row access and automatic cleanup."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def create_schema(conn: sqlite3.Connection) -> None:
    """Create the core SQLite tables if they do not exist."""
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS bed_capacity (
            department TEXT PRIMARY KEY,
            staffed_beds INTEGER NOT NULL CHECK (staffed_beds >= 0)
        );

        CREATE TABLE IF NOT EXISTS admissions (
            admission_id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            department TEXT NOT NULL,
            admission_datetime TEXT NOT NULL,
            discharge_datetime TEXT,
            admission_type TEXT NOT NULL,
            length_of_stay_days REAL,
            FOREIGN KEY (department) REFERENCES bed_capacity(department)
        );

        CREATE TABLE IF NOT EXISTS daily_occupancy (
            date TEXT NOT NULL,
            department TEXT NOT NULL,
            occupied_beds INTEGER NOT NULL,
            peak_occupied_beds INTEGER NOT NULL DEFAULT 0,
            same_day_discharges INTEGER NOT NULL DEFAULT 0,
            staffed_beds INTEGER NOT NULL,
            occupancy_pct REAL,
            PRIMARY KEY (date, department),
            FOREIGN KEY (department) REFERENCES bed_capacity(department)
        );

        CREATE INDEX IF NOT EXISTS idx_admissions_dept_dt
            ON admissions(department, admission_datetime);

        CREATE INDEX IF NOT EXISTS idx_admissions_patient_dt
            ON admissions(patient_id, admission_datetime);
        """
    )


def _peak_concurrent_patients(day_stays: pd.DataFrame, day_start: pd.Timestamp) -> int:
    """Return max concurrent distinct patients in [day_start, day_start + 1d)."""
    if day_stays.empty:
        return 0
    day_end = day_start + pd.Timedelta(days=1)

    # Deduplicate overlapping intervals per patient within the day
    events: list[tuple[pd.Timestamp, int]] = []
    for _, grp in day_stays.groupby("patient_id"):
        intervals = sorted(
            (
                max(day_start, row["admission_dt"]),
                min(day_end, row["effective_disch_dt"]),
            )
            for _, row in grp.iterrows()
        )
        merged_start, merged_end = intervals[0]
        for s, e in intervals[1:]:
            if s <= merged_end:
                merged_end = max(merged_end, e)
            else:
                if merged_end > merged_start:
                    events.append((merged_start, 1))
                    events.append((merged_end, -1))
                merged_start, merged_end = s, e
        if merged_end > merged_start:
            events.append((merged_start, 1))
            events.append((merged_end, -1))

    if not events:
        return 0
    # Process departures (-1) before arrivals (+1) at identical timestamps
    events.sort(key=lambda item: (item[0], item[1]))
    current = 0
    peak = 0
    for _, delta in events:
        current += delta
        if current > peak:
            peak = current
    return peak


def _compute_daily_occupancy(
    admissions_df: pd.DataFrame, capacity_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute deduplicated midnight census, intraday peak beds, and same-day discharges."""
    if admissions_df.empty or capacity_df.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "department",
                "occupied_beds",
                "peak_occupied_beds",
                "same_day_discharges",
                "staffed_beds",
                "occupancy_pct",
            ]
        )

    adm = admissions_df.copy()
    adm["admission_dt"] = pd.to_datetime(adm["admission_datetime"])
    adm["discharge_dt"] = pd.to_datetime(adm["discharge_datetime"], errors="coerce")
    # Guard against invalid negative LOS rows
    valid_mask = adm["discharge_dt"].isna() | (adm["discharge_dt"] >= adm["admission_dt"])
    adm = adm[valid_mask].copy()

    now_ts = pd.Timestamp.now().floor("s")
    adm["effective_disch_dt"] = adm["discharge_dt"].fillna(now_ts + pd.Timedelta(days=1))
    adm["disch_date"] = adm["discharge_dt"].dt.normalize()
    adm["admit_date"] = adm["admission_dt"].dt.normalize()
    adm["is_same_day"] = adm["discharge_dt"].notna() & (adm["admit_date"] == adm["disch_date"])

    start_date = adm["admit_date"].min()
    max_discharge = adm["discharge_dt"].dropna().max()
    today = now_ts.normalize()
    if adm["discharge_dt"].isna().any():
        end_date = max(today, adm["admit_date"].max())
    elif pd.notna(max_discharge):
        end_date = max(max_discharge.normalize(), adm["admit_date"].max())
    else:
        end_date = today

    dates = pd.date_range(start_date, end_date, freq="D")
    rows = []
    cap_map = dict(
        zip(capacity_df["department"], capacity_df["staffed_beds"].astype(int))
    )

    for dept in sorted(cap_map.keys()):
        dept_adm = adm[adm["department"] == dept]
        staffed = cap_map[dept]
        for d in dates:
            cutoff = d + pd.Timedelta(days=1)
            midnight_mask = (dept_adm["admission_dt"] < cutoff) & (
                dept_adm["discharge_dt"].isna() | (dept_adm["discharge_dt"] >= cutoff)
            )
            occupied = int(dept_adm.loc[midnight_mask, "patient_id"].nunique())

            day_mask = (dept_adm["admission_dt"] < cutoff) & (
                dept_adm["discharge_dt"].isna() | (dept_adm["discharge_dt"] >= d)
            )
            peak_occ = max(
                occupied,
                _peak_concurrent_patients(dept_adm.loc[day_mask], d),
            )
            same_day_cnt = int(
                (dept_adm["is_same_day"] & (dept_adm["disch_date"] == d)).sum()
            )
            rows.append(
                {
                    "date": d.date().isoformat(),
                    "department": dept,
                    "occupied_beds": occupied,
                    "peak_occupied_beds": peak_occ,
                    "same_day_discharges": same_day_cnt,
                    "staffed_beds": staffed,
                    "occupancy_pct": round(occupied / staffed, 4) if staffed > 0 else None,
                }
            )

    return pd.DataFrame(rows)


def generate_synthetic_frames(
    days_history: int = 180, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic hospital admissions including same-day, open, and audited overlap cases."""
    rng = random.Random(seed)
    now = datetime.now().replace(minute=0, second=0, microsecond=0)
    start = now - timedelta(days=days_history)

    departments = list(DEFAULT_CAPACITY.keys())
    weights = [DEPARTMENT_WEIGHTS[d] for d in departments]
    mean_los_hours = {
        "Emergency": 38,
        "ICU": 125,
        "Medical": 110,
        "Surgical": 88,
    }

    rows: list[dict] = []
    patient_pool = [f"P{i:05d}" for i in range(1, 951)]
    # Track intervals per patient to avoid accidental overlaps in normal admissions
    patient_intervals: dict[str, list[tuple[datetime, datetime]]] = {}

    def _has_overlap(pid: str, a_dt: datetime, d_dt: datetime) -> bool:
        for s, e in patient_intervals.get(pid, []):
            if a_dt < e and d_dt > s:
                return True
        return False

    def _pick_free_patient(a_dt: datetime, d_dt: datetime) -> str:
        for _ in range(25):
            pid = rng.choice(patient_pool)
            if not _has_overlap(pid, a_dt, d_dt):
                return pid
        return f"P{10000 + len(rows):05d}"

    # 1) Historical completed admissions (with realistic same-day discharges)
    for _ in range(1600):
        day_offset = rng.randrange(max(1, days_history - 3))
        dept = rng.choices(departments, weights=weights, k=1)[0]

        if dept == "Emergency":
            adm_type = rng.choices(ADMISSION_TYPES, weights=[82, 5, 13], k=1)[0]
        elif dept == "Surgical":
            adm_type = rng.choices(ADMISSION_TYPES, weights=[22, 66, 12], k=1)[0]
        else:
            adm_type = rng.choices(ADMISSION_TYPES, weights=[50, 30, 20], k=1)[0]

        # ~14% of Emergency and ~10% of Surgical admissions are same-day discharges
        is_same_day = (dept == "Emergency" and rng.random() < 0.16) or (
            dept == "Surgical" and rng.random() < 0.12
        )
        if is_same_day:
            admit_hour = rng.randint(6, 14)
            admitted = start + timedelta(days=day_offset, hours=admit_hour)
            stay_hours = rng.randint(3, min(10, 23 - admit_hour))
            discharged = admitted + timedelta(hours=stay_hours)
        else:
            admitted = start + timedelta(days=day_offset, hours=rng.randrange(24))
            stay_hours = max(8, int(rng.expovariate(1 / mean_los_hours[dept])))
            discharged = admitted + timedelta(hours=stay_hours)
            if discharged >= now:
                discharged = now - timedelta(hours=rng.randint(1, 12))
                if discharged <= admitted:
                    discharged = admitted + timedelta(hours=4)

        pid = _pick_free_patient(admitted, discharged)
        patient_intervals.setdefault(pid, []).append((admitted, discharged))
        rows.append(
            {
                "patient_id": pid,
                "department": dept,
                "admission_datetime": admitted.isoformat(sep=" "),
                "discharge_datetime": discharged.isoformat(sep=" "),
                "admission_type": adm_type,
                "length_of_stay_days": round(
                    (discharged - admitted).total_seconds() / 86400, 2
                ),
            }
        )

    # 2) Realistic 30-day readmissions (non-overlapping, 2 to 27 days post-discharge)
    discharged_sample = rng.sample(rows, k=min(150, len(rows)))
    for orig in discharged_sample:
        orig_disch = datetime.fromisoformat(orig["discharge_datetime"])
        readmit_dt = orig_disch + timedelta(
            days=rng.randint(2, 27), hours=rng.randrange(24)
        )
        if readmit_dt >= now - timedelta(hours=12):
            continue
        dept = orig["department"]
        stay_hours = max(6, int(rng.expovariate(1 / mean_los_hours[dept])))
        disch_dt = min(
            now - timedelta(hours=rng.randint(1, 6)),
            readmit_dt + timedelta(hours=stay_hours),
        )
        if disch_dt <= readmit_dt or _has_overlap(orig["patient_id"], readmit_dt, disch_dt):
            continue
        patient_intervals.setdefault(orig["patient_id"], []).append((readmit_dt, disch_dt))
        rows.append(
            {
                "patient_id": orig["patient_id"],
                "department": dept,
                "admission_datetime": readmit_dt.isoformat(sep=" "),
                "discharge_datetime": disch_dt.isoformat(sep=" "),
                "admission_type": "Emergency",
                "length_of_stay_days": round(
                    (disch_dt - readmit_dt).total_seconds() / 86400, 2
                ),
            }
        )

    # 3) Intentional peak-load surge days across recent months so peak days stand out clearly
    surge_offsets = [15, 45, 78, 112]
    for offset in surge_offsets:
        surge_day = now - timedelta(days=offset)
        for dept, extra in [("ICU", 4), ("Emergency", 6), ("Medical", 10)]:
            for _ in range(extra):
                admitted = surge_day.replace(hour=rng.randint(1, 16))
                discharged = admitted + timedelta(days=rng.randint(2, 4))
                if discharged >= now:
                    discharged = now - timedelta(hours=2)
                pid = _pick_free_patient(admitted, discharged)
                patient_intervals.setdefault(pid, []).append((admitted, discharged))
                rows.append(
                    {
                        "patient_id": pid,
                        "department": dept,
                        "admission_datetime": admitted.isoformat(sep=" "),
                        "discharge_datetime": discharged.isoformat(sep=" "),
                        "admission_type": "Emergency",
                        "length_of_stay_days": round(
                            (discharged - admitted).total_seconds() / 86400, 2
                        ),
                    }
                )

    # 4) Currently active inpatients (valid missing discharge_datetime)
    target_active = {
        "Emergency": 17,
        "ICU": 13,
        "Medical": 47,
        "Surgical": 30,
    }
    for dept, count in target_active.items():
        for _ in range(count):
            admitted = now - timedelta(
                days=rng.randint(0, 6), hours=rng.randint(1, 23)
            )
            adm_type = (
                "Emergency"
                if dept == "Emergency"
                else rng.choices(ADMISSION_TYPES, weights=[45, 38, 17], k=1)[0]
            )
            pid = _pick_free_patient(admitted, now + timedelta(days=1))
            patient_intervals.setdefault(pid, []).append((admitted, now + timedelta(days=1)))
            rows.append(
                {
                    "patient_id": pid,
                    "department": dept,
                    "admission_datetime": admitted.isoformat(sep=" "),
                    "discharge_datetime": None,
                    "admission_type": adm_type,
                    "length_of_stay_days": None,
                }
            )

    # 5) Intentional data-quality edge cases for Stay Audits:
    #    - 3 stale open records (missing discharge_datetime > 30 days ago)
    #    - 3 overlapping stay records (same patient_id admitted before prior discharge)
    for idx, dept in enumerate(["Medical", "Surgical", "ICU"]):
        stale_admit = now - timedelta(days=34 + idx * 5, hours=9)
        rows.append(
            {
                "patient_id": f"P99{idx + 1:03d}",
                "department": dept,
                "admission_datetime": stale_admit.isoformat(sep=" "),
                "discharge_datetime": None,
                "admission_type": "Emergency",
                "length_of_stay_days": None,
            }
        )

    overlap_candidates = [r for r in rows if r["discharge_datetime"] is not None][:3]
    for orig in overlap_candidates:
        orig_admit = datetime.fromisoformat(orig["admission_datetime"])
        orig_disch = datetime.fromisoformat(orig["discharge_datetime"])
        if (orig_disch - orig_admit).total_seconds() >= 6 * 3600:
            ov_admit = orig_admit + timedelta(hours=2)
            ov_disch = orig_disch + timedelta(hours=6)
            rows.append(
                {
                    "patient_id": orig["patient_id"],
                    "department": orig["department"],
                    "admission_datetime": ov_admit.isoformat(sep=" "),
                    "discharge_datetime": ov_disch.isoformat(sep=" "),
                    "admission_type": "Transfer",
                    "length_of_stay_days": round(
                        (ov_disch - ov_admit).total_seconds() / 86400, 2
                    ),
                }
            )

    admissions_df = pd.DataFrame(rows).sort_values("admission_datetime").reset_index(drop=True)
    admissions_df.insert(0, "admission_id", range(1, len(admissions_df) + 1))

    capacity_df = pd.DataFrame(
        [
            {"department": dept, "staffed_beds": beds}
            for dept, beds in DEFAULT_CAPACITY.items()
        ]
    )
    return admissions_df, capacity_df


def _ensure_daily_columns(conn: sqlite3.Connection) -> None:
    """Add new daily_occupancy columns if migrating from an older DB file."""
    cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(daily_occupancy)").fetchall()
    }
    if cols and ("peak_occupied_beds" not in cols or "same_day_discharges" not in cols):
        if "peak_occupied_beds" not in cols:
            conn.execute(
                "ALTER TABLE daily_occupancy ADD COLUMN peak_occupied_beds INTEGER NOT NULL DEFAULT 0"
            )
        if "same_day_discharges" not in cols:
            conn.execute(
                "ALTER TABLE daily_occupancy ADD COLUMN same_day_discharges INTEGER NOT NULL DEFAULT 0"
            )
        admissions_df = pd.read_sql_query("SELECT * FROM admissions", conn)
        capacity_df = pd.read_sql_query("SELECT * FROM bed_capacity", conn)
        daily_df = _compute_daily_occupancy(admissions_df, capacity_df)
        conn.execute("DELETE FROM daily_occupancy")
        daily_df.to_sql("daily_occupancy", conn, if_exists="append", index=False)


def seed_database(force_reset: bool = False, db_path: Path = DB_PATH) -> None:
    """Populate SQLite from existing CSVs or fresh synthetic data."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with get_connection(db_path) as conn:
        create_schema(conn)
        existing_count = conn.execute("SELECT COUNT(*) FROM admissions").fetchone()[0]
        if existing_count > 0 and not force_reset:
            _ensure_daily_columns(conn)
            return

        admissions_csv = DATA_DIR / "admissions.csv"
        capacity_csv = DATA_DIR / "bed_capacity.csv"

        if not force_reset and admissions_csv.exists() and capacity_csv.exists():
            admissions_df = pd.read_csv(admissions_csv)
            capacity_df = pd.read_csv(capacity_csv)
            admit_dt = pd.to_datetime(admissions_df["admission_datetime"])
            disch_dt = pd.to_datetime(
                admissions_df["discharge_datetime"], errors="coerce"
            )
            admissions_df["length_of_stay_days"] = (
                (disch_dt - admit_dt).dt.total_seconds() / 86400
            ).round(2)
        else:
            admissions_df, capacity_df = generate_synthetic_frames()
            admissions_df.drop(columns=["length_of_stay_days"]).to_csv(
                admissions_csv, index=False
            )
            capacity_df.to_csv(capacity_csv, index=False)

        daily_df = _compute_daily_occupancy(admissions_df, capacity_df)
        admissions_df.to_csv(DATA_DIR / "admissions_clean.csv", index=False)
        daily_df.to_csv(DATA_DIR / "daily_occupancy.csv", index=False)

        conn.execute("DELETE FROM daily_occupancy")
        conn.execute("DELETE FROM admissions")
        conn.execute("DELETE FROM bed_capacity")

        capacity_df.to_sql("bed_capacity", conn, if_exists="append", index=False)
        admissions_df.to_sql("admissions", conn, if_exists="append", index=False)
        daily_df.to_sql("daily_occupancy", conn, if_exists="append", index=False)


def refresh_daily_occupancy(db_path: Path = DB_PATH) -> None:
    """Recompute daily_occupancy in SQLite after live admit/discharge actions."""
    with get_connection(db_path) as conn:
        admissions_df = pd.read_sql_query("SELECT * FROM admissions", conn)
        capacity_df = pd.read_sql_query("SELECT * FROM bed_capacity", conn)
        daily_df = _compute_daily_occupancy(admissions_df, capacity_df)
        conn.execute("DELETE FROM daily_occupancy")
        daily_df.to_sql("daily_occupancy", conn, if_exists="append", index=False)


def admit_patient(
    patient_id: str,
    department: str,
    admission_type: str,
    admit_dt: Optional[datetime] = None,
    db_path: Path = DB_PATH,
) -> int:
    """Insert a new active admission into SQLite and update daily occupancy."""
    admit_time = (admit_dt or datetime.now()).replace(microsecond=0)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO admissions (
                patient_id, department, admission_datetime,
                discharge_datetime, admission_type, length_of_stay_days
            ) VALUES (?, ?, ?, NULL, ?, NULL)
            """,
            (patient_id.strip(), department, admit_time.isoformat(sep=" "), admission_type),
        )
        new_id = int(cursor.lastrowid)
    refresh_daily_occupancy(db_path)
    return new_id


def discharge_patient(
    admission_id: int,
    discharge_dt: Optional[datetime] = None,
    db_path: Path = DB_PATH,
) -> None:
    """Mark an active admission as discharged and update LOS + daily occupancy."""
    disch_time = (discharge_dt or datetime.now()).replace(microsecond=0)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT admission_datetime FROM admissions WHERE admission_id = ?",
            (admission_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"Admission {admission_id} not found.")
        admit_time = datetime.fromisoformat(row["admission_datetime"])
        if disch_time < admit_time:
            disch_time = admit_time + timedelta(hours=1)
        los_days = round((disch_time - admit_time).total_seconds() / 86400, 2)
        conn.execute(
            """
            UPDATE admissions
            SET discharge_datetime = ?, length_of_stay_days = ?
            WHERE admission_id = ?
            """,
            (disch_time.isoformat(sep=" "), los_days, admission_id),
        )
    refresh_daily_occupancy(db_path)


def fetch_filter_bounds(db_path: Path = DB_PATH) -> dict:
    """Return available date bounds, departments, and admission types from SQLite."""
    with get_connection(db_path) as conn:
        bounds = conn.execute(
            """
            SELECT
                MIN(date) AS min_date,
                MAX(date) AS max_date
            FROM daily_occupancy
            """
        ).fetchone()
        depts = [
            r["department"]
            for r in conn.execute(
                "SELECT department FROM bed_capacity ORDER BY department"
            ).fetchall()
        ]
        adm_types = [
            r["admission_type"]
            for r in conn.execute(
                "SELECT DISTINCT admission_type FROM admissions ORDER BY admission_type"
            ).fetchall()
        ]
    return {
        "min_date": bounds["min_date"],
        "max_date": bounds["max_date"],
        "departments": depts,
        "admission_types": adm_types,
    }


def _placeholders(items: list[str]) -> str:
    return ", ".join(["?"] * len(items))


def fetch_kpis(
    start_date: str,
    end_date: str,
    departments: list[str],
    admission_types: list[str],
    db_path: Path = DB_PATH,
) -> dict:
    """Compute Occupancy %, ALOS, Bed Turnover, Same-Day, Missing Discharge & Overlap metrics."""
    if not departments or not admission_types:
        return {
            "occupancy_pct": 0.0,
            "current_occupancy_pct": 0.0,
            "current_occupied": 0,
            "staffed_beds": 0,
            "alos_days": 0.0,
            "overnight_alos_days": 0.0,
            "bed_turnover": 0.0,
            "total_admissions": 0,
            "total_discharges": 0,
            "same_day_discharges": 0,
            "same_day_pct": 0.0,
            "missing_discharge_count": 0,
            "stale_missing_count": 0,
            "overlapping_stays_count": 0,
            "readmission_rate_pct": 0.0,
            "readmissions_30d": 0,
            "available_bed_days": 0,
        }

    dept_ph = _placeholders(departments)
    type_ph = _placeholders(admission_types)

    with get_connection(db_path) as conn:
        occ_row = conn.execute(
            f"""
            SELECT
                COALESCE(SUM(occupied_beds), 0) AS occupied_bed_days,
                COALESCE(SUM(staffed_beds), 0) AS staffed_bed_days,
                COALESCE(SUM(MAX(0, staffed_beds - occupied_beds)), 0) AS available_bed_days
            FROM daily_occupancy
            WHERE date BETWEEN ? AND ?
              AND department IN ({dept_ph})
            """,
            [start_date, end_date, *departments],
        ).fetchone()

        cap_row = conn.execute(
            f"""
            SELECT COALESCE(SUM(staffed_beds), 0) AS total_beds
            FROM bed_capacity
            WHERE department IN ({dept_ph})
            """,
            [*departments],
        ).fetchone()

        active_row = conn.execute(
            f"""
            SELECT COUNT(DISTINCT patient_id) AS current_occupied
            FROM admissions
            WHERE discharge_datetime IS NULL
              AND department IN ({dept_ph})
            """,
            [*departments],
        ).fetchone()

        adm_row = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_admissions,
                SUM(
                    CASE
                        WHEN discharge_datetime IS NOT NULL
                         AND discharge_datetime >= admission_datetime
                        THEN 1 ELSE 0
                    END
                ) AS total_discharges,
                SUM(
                    CASE
                        WHEN discharge_datetime IS NOT NULL
                         AND discharge_datetime >= admission_datetime
                         AND date(admission_datetime) = date(discharge_datetime)
                        THEN 1 ELSE 0
                    END
                ) AS same_day_discharges,
                SUM(CASE WHEN discharge_datetime IS NULL THEN 1 ELSE 0 END) AS missing_discharge_count,
                SUM(
                    CASE
                        WHEN discharge_datetime IS NULL
                         AND (julianday('now', 'localtime') - julianday(admission_datetime)) > ?
                        THEN 1 ELSE 0
                    END
                ) AS stale_missing_count,
                AVG(
                    CASE
                        WHEN discharge_datetime IS NOT NULL
                         AND discharge_datetime >= admission_datetime
                        THEN julianday(discharge_datetime) - julianday(admission_datetime)
                    END
                ) AS alos_days,
                AVG(
                    CASE
                        WHEN discharge_datetime IS NOT NULL
                         AND discharge_datetime >= admission_datetime
                         AND date(admission_datetime) != date(discharge_datetime)
                        THEN julianday(discharge_datetime) - julianday(admission_datetime)
                    END
                ) AS overnight_alos_days
            FROM admissions
            WHERE date(admission_datetime) BETWEEN ? AND ?
              AND department IN ({dept_ph})
              AND admission_type IN ({type_ph})
            """,
            [STALE_OPEN_DAYS, start_date, end_date, *departments, *admission_types],
        ).fetchone()

        overlap_row = conn.execute(
            f"""
            SELECT COUNT(DISTINCT a.admission_id) AS overlapping_stays_count
            FROM admissions a
            JOIN admissions b
              ON a.patient_id = b.patient_id
             AND a.admission_id != b.admission_id
             AND a.admission_datetime < COALESCE(b.discharge_datetime, datetime('now', 'localtime'))
             AND COALESCE(a.discharge_datetime, datetime('now', 'localtime')) > b.admission_datetime
            WHERE date(a.admission_datetime) BETWEEN ? AND ?
              AND a.department IN ({dept_ph})
              AND a.admission_type IN ({type_ph})
            """,
            [start_date, end_date, *departments, *admission_types],
        ).fetchone()

        readmit_row = conn.execute(
            f"""
            WITH ordered AS (
                SELECT
                    admission_id,
                    patient_id,
                    department,
                    admission_type,
                    admission_datetime,
                    LAG(discharge_datetime) OVER (
                        PARTITION BY patient_id
                        ORDER BY admission_datetime
                    ) AS prev_discharge
                FROM admissions
            )
            SELECT
                SUM(
                    CASE
                        WHEN prev_discharge IS NOT NULL
                         AND (julianday(admission_datetime) - julianday(prev_discharge)) > 0
                         AND (julianday(admission_datetime) - julianday(prev_discharge)) <= 30
                        THEN 1 ELSE 0
                    END
                ) AS readmissions_30d
            FROM ordered
            WHERE date(admission_datetime) BETWEEN ? AND ?
              AND department IN ({dept_ph})
              AND admission_type IN ({type_ph})
            """,
            [start_date, end_date, *departments, *admission_types],
        ).fetchone()

    occupied_bd = occ_row["occupied_bed_days"] or 0
    staffed_bd = occ_row["staffed_bed_days"] or 0
    total_beds = cap_row["total_beds"] or 0
    current_occ = active_row["current_occupied"] or 0
    total_adm = adm_row["total_admissions"] or 0
    total_disch = adm_row["total_discharges"] or 0
    same_day = adm_row["same_day_discharges"] or 0
    alos = adm_row["alos_days"] or 0.0
    overnight_alos = adm_row["overnight_alos_days"] or 0.0
    readmits = readmit_row["readmissions_30d"] or 0

    return {
        "occupancy_pct": round(100.0 * occupied_bd / staffed_bd, 1) if staffed_bd else 0.0,
        "current_occupancy_pct": round(100.0 * current_occ / total_beds, 1) if total_beds else 0.0,
        "current_occupied": int(current_occ),
        "staffed_beds": int(total_beds),
        "alos_days": round(float(alos), 2),
        "overnight_alos_days": round(float(overnight_alos), 2),
        "bed_turnover": round(total_disch / total_beds, 2) if total_beds else 0.0,
        "total_admissions": int(total_adm),
        "total_discharges": int(total_disch),
        "same_day_discharges": int(same_day),
        "same_day_pct": round(100.0 * same_day / total_disch, 1) if total_disch else 0.0,
        "missing_discharge_count": int(adm_row["missing_discharge_count"] or 0),
        "stale_missing_count": int(adm_row["stale_missing_count"] or 0),
        "overlapping_stays_count": int(overlap_row["overlapping_stays_count"] or 0),
        "readmission_rate_pct": round(100.0 * readmits / total_adm, 1) if total_adm else 0.0,
        "readmissions_30d": int(readmits),
        "available_bed_days": int(occ_row["available_bed_days"] or 0),
    }


def fetch_department_snapshot(
    start_date: str,
    end_date: str,
    departments: list[str],
    admission_types: list[str],
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Return department-level occupancy, ALOS, same-day discharges, and peak load day."""
    if not departments or not admission_types:
        return pd.DataFrame()

    dept_ph = _placeholders(departments)
    type_ph = _placeholders(admission_types)

    query = f"""
        WITH occ AS (
            SELECT
                department,
                ROUND(100.0 * SUM(occupied_beds) / NULLIF(SUM(staffed_beds), 0), 1) AS period_occupancy_pct,
                MAX(occupied_beds) AS peak_midnight_beds,
                MAX(peak_occupied_beds) AS peak_intraday_beds,
                SUM(same_day_discharges) AS same_day_discharges
            FROM daily_occupancy
            WHERE date BETWEEN ? AND ?
              AND department IN ({dept_ph})
            GROUP BY department
        ),
        peak_day AS (
            SELECT department, peak_date, peak_occ_pct
            FROM (
                SELECT
                    department,
                    date AS peak_date,
                    ROUND(100.0 * occupied_beds / NULLIF(staffed_beds, 0), 1) AS peak_occ_pct,
                    ROW_NUMBER() OVER (
                        PARTITION BY department
                        ORDER BY occupied_beds DESC, peak_occupied_beds DESC, date DESC
                    ) AS rn
                FROM daily_occupancy
                WHERE date BETWEEN ? AND ?
                  AND department IN ({dept_ph})
            )
            WHERE rn = 1
        ),
        adm AS (
            SELECT
                department,
                COUNT(*) AS admissions,
                SUM(CASE WHEN discharge_datetime IS NOT NULL AND discharge_datetime >= admission_datetime THEN 1 ELSE 0 END) AS discharges,
                ROUND(AVG(
                    CASE
                        WHEN discharge_datetime IS NOT NULL AND discharge_datetime >= admission_datetime
                        THEN julianday(discharge_datetime) - julianday(admission_datetime)
                    END
                ), 2) AS avg_los_days
            FROM admissions
            WHERE date(admission_datetime) BETWEEN ? AND ?
              AND department IN ({dept_ph})
              AND admission_type IN ({type_ph})
            GROUP BY department
        ),
        live AS (
            SELECT
                department,
                COUNT(DISTINCT patient_id) AS active_patients
            FROM admissions
            WHERE discharge_datetime IS NULL
              AND department IN ({dept_ph})
            GROUP BY department
        )
        SELECT
            c.department,
            c.staffed_beds,
            COALESCE(l.active_patients, 0) AS active_patients,
            MAX(0, c.staffed_beds - COALESCE(l.active_patients, 0)) AS available_beds_now,
            ROUND(100.0 * COALESCE(l.active_patients, 0) / NULLIF(c.staffed_beds, 0), 1) AS live_occupancy_pct,
            COALESCE(o.period_occupancy_pct, 0.0) AS period_occupancy_pct,
            COALESCE(a.admissions, 0) AS admissions,
            COALESCE(a.discharges, 0) AS discharges,
            COALESCE(o.same_day_discharges, 0) AS same_day_discharges,
            COALESCE(a.avg_los_days, 0.0) AS avg_los_days,
            ROUND(1.0 * COALESCE(a.discharges, 0) / NULLIF(c.staffed_beds, 0), 2) AS bed_turnover,
            pd.peak_date AS peak_load_date,
            COALESCE(pd.peak_occ_pct, 0.0) AS peak_load_pct
        FROM bed_capacity c
        LEFT JOIN occ o ON c.department = o.department
        LEFT JOIN peak_day pd ON c.department = pd.department
        LEFT JOIN adm a ON c.department = a.department
        LEFT JOIN live l ON c.department = l.department
        WHERE c.department IN ({dept_ph})
        ORDER BY live_occupancy_pct DESC, c.department
    """
    params = [
        start_date,
        end_date,
        *departments,
        start_date,
        end_date,
        *departments,
        start_date,
        end_date,
        *departments,
        *admission_types,
        *departments,
        *departments,
    ]
    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def fetch_monthly_summary(
    start_date: str,
    end_date: str,
    departments: list[str],
    admission_types: list[str],
    alert_threshold: int = 85,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Return monthly weighted occupancy %, ALOS, discharges, and peak load day per month."""
    if not departments or not admission_types:
        return pd.DataFrame()

    dept_ph = _placeholders(departments)
    type_ph = _placeholders(admission_types)
    query = f"""
        WITH daily_total AS (
            SELECT
                date,
                strftime('%Y-%m', date) AS month,
                SUM(occupied_beds) AS occupied_beds,
                SUM(peak_occupied_beds) AS peak_occupied_beds,
                SUM(same_day_discharges) AS same_day_discharges,
                SUM(staffed_beds) AS staffed_beds,
                ROUND(100.0 * SUM(occupied_beds) / NULLIF(SUM(staffed_beds), 0), 1) AS daily_occ_pct
            FROM daily_occupancy
            WHERE date BETWEEN ? AND ?
              AND department IN ({dept_ph})
            GROUP BY date
        ),
        monthly_occ AS (
            SELECT
                month,
                SUM(occupied_beds) AS occupied_bed_days,
                SUM(staffed_beds) AS staffed_bed_days,
                ROUND(100.0 * SUM(occupied_beds) / NULLIF(SUM(staffed_beds), 0), 1) AS occupancy_pct,
                SUM(same_day_discharges) AS same_day_discharges,
                SUM(CASE WHEN daily_occ_pct >= ? THEN 1 ELSE 0 END) AS high_load_days
            FROM daily_total
            GROUP BY month
        ),
        month_peak AS (
            SELECT month, peak_date, peak_occ_pct, peak_occupied_beds
            FROM (
                SELECT
                    month,
                    date AS peak_date,
                    daily_occ_pct AS peak_occ_pct,
                    occupied_beds AS peak_occupied_beds,
                    ROW_NUMBER() OVER (
                        PARTITION BY month
                        ORDER BY daily_occ_pct DESC, peak_occupied_beds DESC, date DESC
                    ) AS rn
                FROM daily_total
            )
            WHERE rn = 1
        ),
        monthly_adm AS (
            SELECT
                strftime('%Y-%m', admission_datetime) AS month,
                COUNT(*) AS admissions,
                SUM(CASE WHEN discharge_datetime IS NOT NULL AND discharge_datetime >= admission_datetime THEN 1 ELSE 0 END) AS discharges,
                ROUND(AVG(
                    CASE
                        WHEN discharge_datetime IS NOT NULL AND discharge_datetime >= admission_datetime
                        THEN julianday(discharge_datetime) - julianday(admission_datetime)
                    END
                ), 2) AS avg_los_days
            FROM admissions
            WHERE date(admission_datetime) BETWEEN ? AND ?
              AND department IN ({dept_ph})
              AND admission_type IN ({type_ph})
            GROUP BY strftime('%Y-%m', admission_datetime)
        )
        SELECT
            o.month,
            COALESCE(a.admissions, 0) AS admissions,
            COALESCE(a.discharges, 0) AS discharges,
            COALESCE(o.same_day_discharges, 0) AS same_day_discharges,
            COALESCE(a.avg_los_days, 0.0) AS avg_los_days,
            o.occupied_bed_days,
            o.staffed_bed_days,
            o.occupancy_pct,
            o.high_load_days,
            p.peak_date AS peak_load_date,
            p.peak_occ_pct AS peak_load_pct
        FROM monthly_occ o
        LEFT JOIN month_peak p ON o.month = p.month
        LEFT JOIN monthly_adm a ON o.month = a.month
        ORDER BY o.month
    """
    params = [
        start_date,
        end_date,
        *departments,
        alert_threshold,
        start_date,
        end_date,
        *departments,
        *admission_types,
    ]
    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def fetch_peak_load_days(
    start_date: str,
    end_date: str,
    departments: list[str],
    top_n: int = 15,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Identify top peak load days across selected departments."""
    if not departments:
        return pd.DataFrame()
    dept_ph = _placeholders(departments)
    query = f"""
        SELECT
            date,
            strftime('%Y-%m', date) AS month,
            department,
            occupied_beds,
            peak_occupied_beds,
            staffed_beds,
            ROUND(100.0 * occupied_beds / NULLIF(staffed_beds, 0), 1) AS occupancy_pct,
            ROUND(100.0 * peak_occupied_beds / NULLIF(staffed_beds, 0), 1) AS intraday_peak_pct,
            same_day_discharges,
            MAX(0, occupied_beds - staffed_beds) AS beds_over_capacity
        FROM daily_occupancy
        WHERE date BETWEEN ? AND ?
          AND department IN ({dept_ph})
        ORDER BY occupancy_pct DESC, intraday_peak_pct DESC, occupied_beds DESC, date DESC
        LIMIT ?
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            query, conn, params=[start_date, end_date, *departments, top_n]
        )


def fetch_daily_occupancy_series(
    start_date: str,
    end_date: str,
    departments: list[str],
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Return daily occupancy rows for trend charts."""
    if not departments:
        return pd.DataFrame()
    dept_ph = _placeholders(departments)
    query = f"""
        SELECT
            date,
            department,
            occupied_beds,
            peak_occupied_beds,
            same_day_discharges,
            staffed_beds,
            ROUND(100.0 * occupied_beds / NULLIF(staffed_beds, 0), 1) AS occupancy_pct,
            ROUND(100.0 * peak_occupied_beds / NULLIF(staffed_beds, 0), 1) AS intraday_peak_pct
        FROM daily_occupancy
        WHERE date BETWEEN ? AND ?
          AND department IN ({dept_ph})
        ORDER BY date, department
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=[start_date, end_date, *departments])


def fetch_admissions_data(
    start_date: str,
    end_date: str,
    departments: list[str],
    admission_types: list[str],
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Return filtered admissions with same-day, missing-discharge, and 30-day readmission flags."""
    if not departments or not admission_types:
        return pd.DataFrame()
    dept_ph = _placeholders(departments)
    type_ph = _placeholders(admission_types)
    query = f"""
        WITH flagged AS (
            SELECT
                admission_id,
                patient_id,
                department,
                admission_datetime,
                discharge_datetime,
                admission_type,
                CASE
                    WHEN discharge_datetime IS NULL THEN 'Open (Missing Discharge)'
                    WHEN date(admission_datetime) = date(discharge_datetime) THEN 'Same-Day Discharge'
                    ELSE 'Overnight Stay'
                END AS stay_category,
                ROUND(
                    julianday(COALESCE(discharge_datetime, datetime('now', 'localtime')))
                    - julianday(admission_datetime),
                    2
                ) AS length_of_stay_days,
                CASE
                    WHEN LAG(discharge_datetime) OVER (
                        PARTITION BY patient_id ORDER BY admission_datetime
                    ) IS NOT NULL
                    AND (
                        julianday(admission_datetime)
                        - julianday(
                            LAG(discharge_datetime) OVER (
                                PARTITION BY patient_id ORDER BY admission_datetime
                            )
                        )
                    ) > 0
                    AND (
                        julianday(admission_datetime)
                        - julianday(
                            LAG(discharge_datetime) OVER (
                                PARTITION BY patient_id ORDER BY admission_datetime
                            )
                        )
                    ) <= 30
                    THEN 1 ELSE 0
                END AS is_readmission_30d
            FROM admissions
        )
        SELECT *
        FROM flagged
        WHERE date(admission_datetime) BETWEEN ? AND ?
          AND department IN ({dept_ph})
          AND admission_type IN ({type_ph})
        ORDER BY admission_datetime DESC
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            query, conn, params=[start_date, end_date, *departments, *admission_types]
        )


def fetch_stay_audits(
    start_date: str,
    end_date: str,
    departments: list[str],
    admission_types: list[str],
    db_path: Path = DB_PATH,
) -> dict[str, pd.DataFrame]:
    """Return audit tables for same-day discharges, missing discharge dates, and overlapping stays."""
    empty = {"same_day": pd.DataFrame(), "missing_discharge": pd.DataFrame(), "overlaps": pd.DataFrame()}
    if not departments or not admission_types:
        return empty

    dept_ph = _placeholders(departments)
    type_ph = _placeholders(admission_types)
    params = [start_date, end_date, *departments, *admission_types]

    same_day_sql = f"""
        SELECT
            admission_id,
            patient_id,
            department,
            admission_type,
            admission_datetime,
            discharge_datetime,
            ROUND((julianday(discharge_datetime) - julianday(admission_datetime)) * 24, 1) AS stay_hours
        FROM admissions
        WHERE discharge_datetime IS NOT NULL
          AND discharge_datetime >= admission_datetime
          AND date(admission_datetime) = date(discharge_datetime)
          AND date(admission_datetime) BETWEEN ? AND ?
          AND department IN ({dept_ph})
          AND admission_type IN ({type_ph})
        ORDER BY admission_datetime DESC
    """

    missing_sql = f"""
        SELECT
            admission_id,
            patient_id,
            department,
            admission_type,
            admission_datetime,
            ROUND(julianday('now', 'localtime') - julianday(admission_datetime), 1) AS open_days,
            CASE
                WHEN (julianday('now', 'localtime') - julianday(admission_datetime)) > {STALE_OPEN_DAYS}
                THEN 'Stale (>30d) — Needs Closure Review'
                ELSE 'Active Inpatient'
            END AS status
        FROM admissions
        WHERE discharge_datetime IS NULL
          AND date(admission_datetime) BETWEEN ? AND ?
          AND department IN ({dept_ph})
          AND admission_type IN ({type_ph})
        ORDER BY open_days DESC
    """

    overlap_sql = f"""
        SELECT
            a.patient_id,
            a.admission_id AS primary_admission_id,
            a.department AS primary_department,
            a.admission_datetime AS primary_admit,
            COALESCE(a.discharge_datetime, 'OPEN') AS primary_discharge,
            b.admission_id AS overlapping_admission_id,
            b.department AS overlapping_department,
            b.admission_datetime AS overlapping_admit,
            COALESCE(b.discharge_datetime, 'OPEN') AS overlapping_discharge
        FROM admissions a
        JOIN admissions b
          ON a.patient_id = b.patient_id
         AND a.admission_id < b.admission_id
         AND a.admission_datetime < COALESCE(b.discharge_datetime, datetime('now', 'localtime'))
         AND COALESCE(a.discharge_datetime, datetime('now', 'localtime')) > b.admission_datetime
        WHERE (date(a.admission_datetime) BETWEEN ? AND ? OR date(b.admission_datetime) BETWEEN ? AND ?)
          AND a.department IN ({dept_ph})
          AND a.admission_type IN ({type_ph})
        ORDER BY a.admission_datetime DESC
    """

    overlap_params = [start_date, end_date, start_date, end_date, *departments, *admission_types]
    with get_connection(db_path) as conn:
        return {
            "same_day": pd.read_sql_query(same_day_sql, conn, params=params),
            "missing_discharge": pd.read_sql_query(missing_sql, conn, params=params),
            "overlaps": pd.read_sql_query(overlap_sql, conn, params=overlap_params),
        }


def fetch_active_inpatients(
    departments: list[str], db_path: Path = DB_PATH
) -> pd.DataFrame:
    """Return currently admitted patients (discharge_datetime IS NULL)."""
    if not departments:
        return pd.DataFrame()
    dept_ph = _placeholders(departments)
    query = f"""
        SELECT
            admission_id,
            patient_id,
            department,
            admission_type,
            admission_datetime,
            ROUND(julianday('now', 'localtime') - julianday(admission_datetime), 2) AS current_los_days
        FROM admissions
        WHERE discharge_datetime IS NULL
          AND department IN ({dept_ph})
        ORDER BY admission_datetime ASC
    """
    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=departments)


def run_readonly_query(sql: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Execute a single read-only SELECT / WITH query against the SQLite database."""
    lines = [
        line for line in sql.splitlines()
        if not line.strip().startswith("--")
    ]
    cleaned = "\n".join(lines).strip().rstrip(";").strip()
    if ";" in cleaned:
        raise ValueError("Please run one SQL statement at a time.")
    upper = cleaned.upper()
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")
    forbidden = ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "CREATE ", "PRAGMA ", "ATTACH ")
    if any(tok in upper for tok in forbidden):
        raise ValueError("Mutating SQL statements are not permitted in the explorer.")

    with get_connection(db_path) as conn:
        return pd.read_sql_query(cleaned, conn)
