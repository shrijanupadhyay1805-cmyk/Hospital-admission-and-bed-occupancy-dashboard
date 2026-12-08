-- Expected tables: admissions, bed_capacity, daily_occupancy.
-- Daily census uses deduplicated midnight counts per patient_id, plus intraday peak beds.

-- 1. Completed Average Length of Stay (ALOS) by department (excludes missing discharge dates).
SELECT
    department,
    COUNT(*) AS discharged_cases,
    SUM(CASE WHEN date(admission_datetime) = date(discharge_datetime) THEN 1 ELSE 0 END)
        AS same_day_discharges,
    ROUND(AVG(julianday(discharge_datetime) - julianday(admission_datetime)), 2)
        AS average_los_days,
    ROUND(AVG(
        CASE
            WHEN date(admission_datetime) != date(discharge_datetime)
            THEN julianday(discharge_datetime) - julianday(admission_datetime)
        END
    ), 2) AS overnight_only_los_days
FROM admissions
WHERE discharge_datetime IS NOT NULL
  AND discharge_datetime >= admission_datetime
GROUP BY department
ORDER BY average_los_days DESC;

-- 2. Weighted occupancy percentage by department.
SELECT
    department,
    SUM(occupied_beds) AS occupied_bed_days,
    SUM(staffed_beds) AS staffed_bed_days,
    ROUND(100.0 * SUM(occupied_beds) / NULLIF(SUM(staffed_beds), 0), 2)
        AS occupancy_pct,
    MAX(occupied_beds) AS peak_midnight_beds,
    MAX(peak_occupied_beds) AS peak_intraday_beds
FROM daily_occupancy
GROUP BY department
ORDER BY occupancy_pct DESC;

-- 3. Monthly weighted occupancy % and each month's peak load day.
WITH daily_total AS (
    SELECT
        date,
        strftime('%Y-%m', date) AS month,
        SUM(occupied_beds) AS occupied_beds,
        SUM(staffed_beds) AS staffed_beds,
        ROUND(100.0 * SUM(occupied_beds) / NULLIF(SUM(staffed_beds), 0), 2) AS daily_occ_pct
    FROM daily_occupancy
    GROUP BY date
),
ranked_peaks AS (
    SELECT
        month,
        date AS peak_load_date,
        daily_occ_pct AS peak_load_pct,
        ROW_NUMBER() OVER (PARTITION BY month ORDER BY daily_occ_pct DESC, date DESC) AS rn
    FROM daily_total
)
SELECT
    d.month,
    ROUND(100.0 * SUM(d.occupied_beds) / NULLIF(SUM(d.staffed_beds), 0), 2) AS monthly_occupancy_pct,
    p.peak_load_date,
    p.peak_load_pct
FROM daily_total d
JOIN ranked_peaks p ON d.month = p.month AND p.rn = 1
GROUP BY d.month, p.peak_load_date, p.peak_load_pct
ORDER BY d.month;

-- 4. Peak load day identified for each department.
SELECT
    department,
    date AS peak_load_date,
    occupied_beds,
    peak_occupied_beds,
    staffed_beds,
    ROUND(100.0 * occupied_beds / NULLIF(staffed_beds, 0), 2) AS peak_occupancy_pct
FROM (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY department
            ORDER BY occupied_beds DESC, peak_occupied_beds DESC, date DESC
        ) AS rn
    FROM daily_occupancy
)
WHERE rn = 1
ORDER BY peak_occupancy_pct DESC;

-- 5. Audit: Missing discharge dates (active vs stale > 30 days).
SELECT
    admission_id,
    patient_id,
    department,
    admission_datetime,
    ROUND(julianday('now', 'localtime') - julianday(admission_datetime), 1) AS open_days,
    CASE
        WHEN (julianday('now', 'localtime') - julianday(admission_datetime)) > 30
        THEN 'Stale (>30d)'
        ELSE 'Active Inpatient'
    END AS status
FROM admissions
WHERE discharge_datetime IS NULL
ORDER BY open_days DESC;

-- 6. Audit: Overlapping stays for the same patient_id.
SELECT
    a.patient_id,
    a.admission_id AS stay_1_id,
    a.department AS stay_1_dept,
    a.admission_datetime AS stay_1_admit,
    COALESCE(a.discharge_datetime, 'OPEN') AS stay_1_discharge,
    b.admission_id AS stay_2_id,
    b.department AS stay_2_dept,
    b.admission_datetime AS stay_2_admit,
    COALESCE(b.discharge_datetime, 'OPEN') AS stay_2_discharge
FROM admissions a
JOIN admissions b
  ON a.patient_id = b.patient_id
 AND a.admission_id < b.admission_id
 AND a.admission_datetime < COALESCE(b.discharge_datetime, datetime('now', 'localtime'))
 AND COALESCE(a.discharge_datetime, datetime('now', 'localtime')) > b.admission_datetime
ORDER BY a.admission_datetime DESC;
