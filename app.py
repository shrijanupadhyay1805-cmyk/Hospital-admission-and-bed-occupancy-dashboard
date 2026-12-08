"""Hospital Admission & Bed Occupancy Dashboard (Streamlit + SQLite)."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import database as db

st.set_page_config(
    page_title="CareFlow — Hospital Bed & Patient Flow",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0f766e;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    }
    .kpi-card.warn { border-left-color: #d97706; }
    .kpi-card.alert { border-left-color: #dc2626; }
    .kpi-card.info { border-left-color: #0284c7; }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 0.3rem;
    }
</style>
"""

PRESET_QUERIES = {
    "Department ALOS & Same-Day Discharges": """-- Completed ALOS (excludes missing discharge dates) + overnight-only ALOS.
SELECT
    department,
    COUNT(*) AS discharged_cases,
    SUM(CASE WHEN date(admission_datetime) = date(discharge_datetime) THEN 1 ELSE 0 END) AS same_day_discharges,
    ROUND(AVG(julianday(discharge_datetime) - julianday(admission_datetime)), 2) AS average_los_days,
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
ORDER BY average_los_days DESC;""",
    "Monthly Occupancy % & Peak Load Days": """-- Weighted monthly occupancy % and each month's peak load day.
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
ORDER BY d.month;""",
    "Department Peak Load Days": """-- Peak occupancy day identified for each department.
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
ORDER BY peak_occupancy_pct DESC;""",
    "Audit: Missing Discharge Dates": """-- Open stays lacking discharge_datetime (Active vs Stale > 30 days).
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
ORDER BY open_days DESC;""",
    "Audit: Overlapping Stays": """-- Overlapping admission intervals for the same patient_id.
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
ORDER BY a.admission_datetime DESC;""",
}


def render_kpi_card(
    label: str, value: str, subtitle: str, variant: str = ""
) -> None:
    """Render a styled metric card."""
    cls = f"kpi-card {variant}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(bounds: dict) -> tuple[str, str, list[str], list[str], int]:
    """Render filter controls in the sidebar and return selected filter values."""
    st.sidebar.header("Dashboard Filters")

    min_dt = date.fromisoformat(bounds["min_date"])
    max_dt = date.fromisoformat(bounds["max_date"])
    default_start = max(min_dt, max_dt - timedelta(days=120))

    date_selection = st.sidebar.date_input(
        "Date Range",
        value=(default_start, max_dt),
        min_value=min_dt,
        max_value=max_dt,
    )
    if isinstance(date_selection, tuple) and len(date_selection) == 2:
        start_dt, end_dt = date_selection
    elif isinstance(date_selection, tuple) and len(date_selection) == 1:
        start_dt = end_dt = date_selection[0]
    else:
        start_dt = end_dt = date_selection

    if start_dt > end_dt:
        start_dt, end_dt = end_dt, start_dt

    departments = st.sidebar.multiselect(
        "Departments",
        options=bounds["departments"],
        default=bounds["departments"],
    )
    admission_types = st.sidebar.multiselect(
        "Admission Type",
        options=bounds["admission_types"],
        default=bounds["admission_types"],
    )
    alert_threshold = st.sidebar.slider(
        "High Occupancy Alert Threshold (%)",
        min_value=60,
        max_value=100,
        value=85,
        step=5,
    )

    st.sidebar.divider()
    st.sidebar.caption(f"SQLite DB: `{db.DB_PATH.name}`")
    if st.sidebar.button("Reset & Re-seed Sample Data", use_container_width=True):
        db.seed_database(force_reset=True)
        st.sidebar.success("Sample hospital dataset regenerated.")
        st.rerun()

    return (
        start_dt.isoformat(),
        end_dt.isoformat(),
        departments,
        admission_types,
        alert_threshold,
    )


def render_occupancy_tab(
    dept_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    peak_days_df: pd.DataFrame,
    alert_threshold: int,
) -> None:
    """Render Department Capacity, Monthly Occupancy, and Peak Load Days."""
    col1, col2 = st.columns([1.0, 1.4])

    with col1:
        st.subheader("Live Bed Utilization by Department")
        if dept_df.empty:
            st.info("No department capacity data available for the current filters.")
        else:
            fig_cap = go.Figure()
            fig_cap.add_trace(
                go.Bar(
                    name="Occupied Beds",
                    x=dept_df["department"],
                    y=dept_df["active_patients"],
                    marker_color="#0f766e",
                    text=dept_df["active_patients"],
                    textposition="inside",
                )
            )
            fig_cap.add_trace(
                go.Bar(
                    name="Available Beds",
                    x=dept_df["department"],
                    y=dept_df["available_beds_now"],
                    marker_color="#cbd5e1",
                    text=dept_df["available_beds_now"],
                    textposition="inside",
                )
            )
            fig_cap.update_layout(
                barmode="stack",
                height=370,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                yaxis_title="Beds",
            )
            st.plotly_chart(fig_cap, use_container_width=True)

    with col2:
        st.subheader("Daily Midnight Occupancy Trend & Peak Days")
        if daily_df.empty:
            st.info("No daily occupancy records found in this date range.")
        else:
            fig_trend = px.line(
                daily_df,
                x="date",
                y="occupancy_pct",
                color="department",
                labels={
                    "date": "Date",
                    "occupancy_pct": "Occupancy (%)",
                    "department": "Department",
                },
            )
            if not peak_days_df.empty:
                top_markers = peak_days_df.head(6)
                fig_trend.add_trace(
                    go.Scatter(
                        x=top_markers["date"],
                        y=top_markers["occupancy_pct"],
                        mode="markers",
                        name="Top Peak Load Days",
                        marker=dict(size=10, color="#dc2626", symbol="star"),
                        text=top_markers["department"],
                        hovertemplate=(
                            "<b>%{text}</b><br>Date: %{x}<br>"
                            "Occupancy: %{y}%<extra>Peak Load</extra>"
                        ),
                    )
                )
            fig_trend.add_hline(
                y=alert_threshold,
                line_dash="dash",
                line_color="#dc2626",
                annotation_text=f"Alert Threshold ({alert_threshold}%)",
                annotation_position="top left",
            )
            fig_trend.update_layout(
                height=370,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                yaxis=dict(rangemode="tozero"),
            )
            st.plotly_chart(fig_trend, use_container_width=True)

    st.subheader("Department KPI & Peak Load Summary")
    if not dept_df.empty:
        display_df = dept_df.rename(
            columns={
                "department": "Department",
                "staffed_beds": "Staffed Beds",
                "active_patients": "Occupied Now",
                "available_beds_now": "Available Now",
                "live_occupancy_pct": "Live Occupancy (%)",
                "period_occupancy_pct": "Period Occupancy (%)",
                "admissions": "Admissions",
                "discharges": "Discharges",
                "same_day_discharges": "Same-Day Discharges",
                "avg_los_days": "ALOS (Days)",
                "bed_turnover": "Bed Turnover",
                "peak_load_date": "Peak Load Date",
                "peak_load_pct": "Peak Load (%)",
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.divider()
    col_m1, col_m2 = st.columns([1.1, 1.3])
    with col_m1:
        st.subheader("Monthly Weighted Occupancy (%)")
        if monthly_df.empty:
            st.info("No monthly occupancy data available.")
        else:
            fig_month = px.bar(
                monthly_df,
                x="month",
                y="occupancy_pct",
                text="occupancy_pct",
                color="occupancy_pct",
                color_continuous_scale="Teal",
                labels={"month": "Month", "occupancy_pct": "Weighted Occupancy (%)"},
            )
            fig_month.add_hline(
                y=alert_threshold,
                line_dash="dash",
                line_color="#dc2626",
            )
            fig_month.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_month.update_layout(
                height=320,
                coloraxis_showscale=False,
                margin=dict(l=10, r=10, t=20, b=10),
                yaxis=dict(rangemode="tozero"),
            )
            st.plotly_chart(fig_month, use_container_width=True)

    with col_m2:
        st.subheader("Monthly Summary & Peak Load Day per Month")
        if not monthly_df.empty:
            m_disp = monthly_df.rename(
                columns={
                    "month": "Month",
                    "admissions": "Admissions",
                    "discharges": "Discharges",
                    "same_day_discharges": "Same-Day",
                    "avg_los_days": "ALOS (d)",
                    "occupied_bed_days": "Occupied Bed-Days",
                    "staffed_bed_days": "Staffed Bed-Days",
                    "occupancy_pct": "Weighted Occ (%)",
                    "high_load_days": f"Days >= {alert_threshold}%",
                    "peak_load_date": "Peak Day",
                    "peak_load_pct": "Peak Occ (%)",
                }
            )
            st.dataframe(m_disp, use_container_width=True, hide_index=True)

    st.subheader("Top Peak Load Days Identified (Department x Date)")
    if peak_days_df.empty:
        st.info("No peak load days found for the current filters.")
    else:
        p_disp = peak_days_df.rename(
            columns={
                "date": "Date",
                "month": "Month",
                "department": "Department",
                "occupied_beds": "Midnight Occupied",
                "peak_occupied_beds": "Intraday Peak Beds",
                "staffed_beds": "Staffed Beds",
                "occupancy_pct": "Midnight Occ (%)",
                "intraday_peak_pct": "Intraday Peak (%)",
                "same_day_discharges": "Same-Day Discharges",
                "beds_over_capacity": "Beds Over Capacity",
            }
        )
        st.dataframe(p_disp, use_container_width=True, hide_index=True)


def render_admissions_tab(adm_df: pd.DataFrame) -> None:
    """Render Admissions, LOS, Peak Hours, and Readmission analytics."""
    if adm_df.empty:
        st.info("No admissions match the selected filters.")
        return

    df = adm_df.copy()
    df["admit_dt"] = pd.to_datetime(df["admission_datetime"])
    df["disch_dt"] = pd.to_datetime(df["discharge_datetime"], errors="coerce")
    df["admit_date"] = df["admit_dt"].dt.date

    daily_adm = df.groupby("admit_date").size().rename("Admissions")
    discharged_only = df.dropna(subset=["disch_dt"]).copy()
    discharged_only["disch_date"] = discharged_only["disch_dt"].dt.date
    daily_disch = discharged_only.groupby("disch_date").size().rename("Discharges")
    flow_df = pd.concat([daily_adm, daily_disch], axis=1).fillna(0)
    flow_df.index.name = "Date"
    flow_df = flow_df.reset_index()

    col1, col2 = st.columns([1.3, 1.0])
    with col1:
        st.subheader("Daily Admissions vs Discharges")
        flow_melted = flow_df.melt(
            id_vars="Date",
            value_vars=["Admissions", "Discharges"],
            var_name="Flow",
            value_name="Patients",
        )
        fig_flow = px.line(
            flow_melted,
            x="Date",
            y="Patients",
            color="Flow",
            color_discrete_map={"Admissions": "#0284c7", "Discharges": "#0f766e"},
        )
        fig_flow.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_flow, use_container_width=True)

    with col2:
        st.subheader("Stay Categories & Admission Mix")
        mix = (
            df.groupby(["department", "stay_category"])
            .size()
            .reset_index(name="Count")
        )
        fig_mix = px.bar(
            mix,
            x="department",
            y="Count",
            color="stay_category",
            barmode="stack",
            labels={"department": "Department", "stay_category": "Stay Category"},
        )
        fig_mix.update_layout(
            height=340,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_mix, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Length of Stay Distribution (Completed Stays Only)")
        if discharged_only.empty:
            st.info("No completed discharges in this selection.")
        else:
            fig_los = px.box(
                discharged_only,
                x="department",
                y="length_of_stay_days",
                color="department",
                labels={
                    "department": "Department",
                    "length_of_stay_days": "Length of Stay (Days)",
                },
            )
            fig_los.update_layout(
                height=340,
                showlegend=False,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig_los, use_container_width=True)

    with col4:
        st.subheader("30-Day Readmission Rate by Department")
        readmit_summary = (
            df.groupby("department")
            .agg(
                admissions=("admission_id", "count"),
                readmissions_30d=("is_readmission_30d", "sum"),
            )
            .reset_index()
        )
        readmit_summary["readmission_rate_pct"] = (
            100.0 * readmit_summary["readmissions_30d"] / readmit_summary["admissions"]
        ).round(1)
        fig_readmit = px.bar(
            readmit_summary,
            x="department",
            y="readmission_rate_pct",
            text="readmission_rate_pct",
            color="readmission_rate_pct",
            color_continuous_scale="Tealgrn",
            labels={
                "department": "Department",
                "readmission_rate_pct": "30-Day Readmission Rate (%)",
            },
        )
        fig_readmit.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_readmit.update_layout(
            height=340,
            coloraxis_showscale=False,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis=dict(rangemode="tozero"),
        )
        st.plotly_chart(fig_readmit, use_container_width=True)

    st.subheader("Peak Admission Arrival Heatmap (Day of Week vs Hour)")
    df["day_name"] = df["admit_dt"].dt.day_name()
    df["hour"] = df["admit_dt"].dt.hour
    day_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ]
    heat = (
        df.groupby(["day_name", "hour"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=day_order, columns=range(24), fill_value=0)
    )
    fig_heat = px.imshow(
        heat,
        labels=dict(x="Hour of Day", y="Day of Week", color="Admissions"),
        aspect="auto",
        color_continuous_scale="Blues",
    )
    fig_heat.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_heat, use_container_width=True)


def render_stay_audits_tab(kpis: dict, audits: dict[str, pd.DataFrame]) -> None:
    """Display audits for same-day discharges, missing discharge dates, and overlapping stays."""
    st.subheader("Stay Edge-Case Audits & Calculation Safeguards")
    st.caption(
        "These checks keep Occupancy % and ALOS accurate even when real hospital logs contain "
        "same-day stays, open/missing discharge timestamps, or overlapping patient admissions."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Same-Day Discharges",
            f"{kpis['same_day_discharges']:,}",
            f"{kpis['same_day_pct']}% of discharges • Included in intraday peak & turnover",
            variant="info",
        )
    with c2:
        stale = kpis["stale_missing_count"]
        render_kpi_card(
            "Missing Discharge Dates",
            f"{kpis['missing_discharge_count']:,}",
            f"{stale} stale (>30d) • Excluded from completed ALOS",
            variant="warn" if stale > 0 else "",
        )
    with c3:
        ov = kpis["overlapping_stays_count"]
        render_kpi_card(
            "Overlapping Stays",
            f"{ov:,}",
            "Deduplicated by patient_id in daily census",
            variant="alert" if ov > 0 else "",
        )

    st.markdown("")
    audit_choice = st.radio(
        "Inspect Audit Records",
        options=[
            "Same-Day Discharges",
            "Missing Discharge Dates (Open & Stale)",
            "Overlapping Stays",
        ],
        horizontal=True,
    )

    if audit_choice == "Same-Day Discharges":
        df = audits["same_day"]
        st.info(
            "Same-day discharges are admitted and discharged on the same calendar date. "
            "Because pure midnight census misses them, daily_occupancy also tracks `peak_occupied_beds` "
            "and `same_day_discharges`, and KPIs report both overall ALOS and overnight-only ALOS."
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    elif audit_choice == "Missing Discharge Dates (Open & Stale)":
        df = audits["missing_discharge"]
        st.info(
            "Records with NULL `discharge_datetime` are excluded from completed ALOS so unfinished stays "
            "do not bias averages. Stays open longer than 30 days are flagged for chart closure review."
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        df = audits["overlaps"]
        st.info(
            "Overlapping stays occur when the same `patient_id` has another admission starting before "
            "their previous stay discharged. Daily census uses `COUNT(DISTINCT patient_id)` so one patient "
            "is never counted as occupying two beds simultaneously in the same ward."
        )
        st.dataframe(df, use_container_width=True, hide_index=True)


def render_bed_management_tab(
    bounds: dict, departments: list[str], adm_df: pd.DataFrame
) -> None:
    """Render live SQLite patient admit/discharge controls and data export."""
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Admit Patient (Live SQLite)")
        with st.form("admit_patient_form", clear_on_submit=True):
            patient_id = st.text_input("Patient ID", placeholder="e.g. P01050")
            dept = st.selectbox("Department", options=bounds["departments"])
            adm_type = st.selectbox("Admission Type", options=bounds["admission_types"])
            submitted = st.form_submit_button("Admit Patient", type="primary")
            if submitted:
                if not patient_id.strip():
                    st.error("Please enter a valid Patient ID.")
                else:
                    new_id = db.admit_patient(patient_id, dept, adm_type)
                    st.success(
                        f"Admitted {patient_id.strip()} to {dept} (Admission #{new_id})."
                    )
                    st.rerun()

    with col2:
        st.subheader("Discharge Active Inpatient")
        active_df = db.fetch_active_inpatients(departments or bounds["departments"])
        if active_df.empty:
            st.info("No active inpatients in the selected departments.")
        else:
            options = {
                f"#{row['admission_id']} | {row['patient_id']} | {row['department']} "
                f"({row['admission_type']}, LOS {row['current_los_days']}d)": int(
                    row["admission_id"]
                )
                for _, row in active_df.iterrows()
            }
            selected_label = st.selectbox(
                "Select Active Inpatient", options=list(options.keys())
            )
            if st.button("Discharge Selected Patient", type="secondary"):
                db.discharge_patient(options[selected_label])
                st.success(f"Discharged {selected_label}.")
                st.rerun()

    st.divider()
    st.subheader("Active Inpatients")
    active_df = db.fetch_active_inpatients(departments or bounds["departments"])
    if active_df.empty:
        st.info("No currently active inpatients.")
    else:
        st.dataframe(active_df, use_container_width=True, hide_index=True)

    st.subheader("Filtered Admissions Log")
    if not adm_df.empty:
        csv_bytes = adm_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Admissions CSV",
            data=csv_bytes,
            file_name="admissions_filtered.csv",
            mime="text/csv",
        )
        st.dataframe(adm_df.head(200), use_container_width=True, hide_index=True)


def render_sql_explorer_tab() -> None:
    """Allow running preset or custom read-only SQL queries against hospital.db."""
    st.subheader("SQLite Query Explorer")
    st.caption("Tables available: `admissions`, `bed_capacity`, `daily_occupancy`.")

    preset_name = st.selectbox("Load Preset Query", options=list(PRESET_QUERIES.keys()))
    sql_text = st.text_area(
        "SQL Query (read-only SELECT / WITH)",
        value=PRESET_QUERIES[preset_name],
        height=240,
    )
    if st.button("Run Query", type="primary"):
        try:
            result_df = db.run_readonly_query(sql_text)
            st.success(f"Returned {len(result_df)} rows.")
            st.dataframe(result_df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Query error: {exc}")


def main() -> None:
    """Application entrypoint."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    db.seed_database()

    st.title("CareFlow — Hospital Bed & Patient Flow")
    st.caption(
        "A clear, calm view of bed occupancy, completed ALOS, peak load days by department and month, "
        "and built-in safeguards for same-day discharges, missing discharge dates, and overlapping stays."
    )

    bounds = db.fetch_filter_bounds()
    start_date, end_date, departments, admission_types, alert_threshold = render_sidebar(
        bounds
    )

    if not departments or not admission_types:
        st.warning("Select at least one department and one admission type in the sidebar.")
        return

    kpis = db.fetch_kpis(start_date, end_date, departments, admission_types)
    dept_df = db.fetch_department_snapshot(
        start_date, end_date, departments, admission_types
    )
    daily_df = db.fetch_daily_occupancy_series(start_date, end_date, departments)
    monthly_df = db.fetch_monthly_summary(
        start_date, end_date, departments, admission_types, alert_threshold
    )
    peak_days_df = db.fetch_peak_load_days(start_date, end_date, departments, top_n=15)
    adm_df = db.fetch_admissions_data(
        start_date, end_date, departments, admission_types
    )
    audits = db.fetch_stay_audits(start_date, end_date, departments, admission_types)

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    occ_variant = (
        "alert"
        if kpis["current_occupancy_pct"] >= alert_threshold
        else ("warn" if kpis["current_occupancy_pct"] >= alert_threshold - 10 else "")
    )
    with c1:
        render_kpi_card(
            "Beds Occupied Today",
            f"{kpis['current_occupancy_pct']}%",
            f"{kpis['current_occupied']} of {kpis['staffed_beds']} staffed beds",
            variant=occ_variant,
        )
    with c2:
        render_kpi_card(
            "Weighted Occupancy",
            f"{kpis['occupancy_pct']}%",
            f"{kpis['available_bed_days']:,} open bed-days in range",
            variant="info",
        )
    with c3:
        render_kpi_card(
            "Completed ALOS",
            f"{kpis['alos_days']} d",
            f"Overnight-only ALOS: {kpis['overnight_alos_days']} d",
        )
    with c4:
        render_kpi_card(
            "Bed Turnover",
            f"{kpis['bed_turnover']}x",
            f"{kpis['total_discharges']:,} discharges ({kpis['same_day_discharges']:,} same-day)",
            variant="info",
        )
    with c5:
        readmit_variant = "warn" if kpis["readmission_rate_pct"] >= 12.0 else ""
        render_kpi_card(
            "30-Day Return Visits",
            f"{kpis['readmission_rate_pct']}%",
            f"{kpis['readmissions_30d']:,} repeat visits <= 30d",
            variant=readmit_variant,
        )

    if not dept_df.empty:
        high_depts = dept_df[dept_df["live_occupancy_pct"] >= alert_threshold]
        if not high_depts.empty:
            alerts = ", ".join(
                f"{r['department']} ({r['live_occupancy_pct']}%)"
                for _, r in high_depts.iterrows()
            )
            st.warning(
                f"Gentle Heads-Up (>= {alert_threshold}% occupied): {alerts} may benefit from extra discharge support today."
            )

    st.markdown("")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Occupancy & Peak Load Days",
            "Admissions, LOS & Readmissions",
            "Stay Audits & Data Quality",
            "Live Bed Management",
            "SQL Explorer",
        ]
    )
    with tab1:
        render_occupancy_tab(dept_df, daily_df, monthly_df, peak_days_df, alert_threshold)
    with tab2:
        render_admissions_tab(adm_df)
    with tab3:
        render_stay_audits_tab(kpis, audits)
    with tab4:
        render_bed_management_tab(bounds, departments, adm_df)
    with tab5:
        render_sql_explorer_tab()


if __name__ == "__main__":
    main()
