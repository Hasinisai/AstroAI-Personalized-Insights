"""
Page 1 – Birth Chart Generator
===============================
Collects birth details, calculates exact tropical zodiac planetary positions
using Swiss Ephemeris (with pure-Python Keplerian fallback), and visualizes
an interactive circular chart along with element and modality distributions.
"""

import datetime
import os
import sys
import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import ZODIAC_SIGNS
from src.astrology.birth_chart import generate_birth_chart, CITY_COORDS, BirthChartResult
from src.astrology.zodiac import (
    get_sign_symbol,
    get_planet_symbol,
    get_element,
    get_modality,
    ZODIAC_SYMBOLS,
)
from src.data.validation import validate_birth_date
from src.utils.theme import apply_custom_theme, render_header, render_sidebar, render_sidebar_footer

st.set_page_config(
    page_title="AstroAI – Birth Chart Generator",
    page_icon="🪐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply global SaaS theme
apply_custom_theme()
render_sidebar()
render_sidebar_footer()

render_header(
    title="🪐 Birth Chart Generator",
    subtitle="High-precision tropical zodiac planetary coordinates & house placement calculation",
    badge="Astrometry Engine"
)

# ── Form Card ────────────────────────────────────────────────────────────────
st.markdown("<p style='font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; color:#CBD5E1; font-weight:700; margin-bottom:12px;'>Enter Birth Information</p>", unsafe_allow_html=True)

with st.form("birth_form"):
    sec_col1, sec_col2 = st.columns(2)

    with sec_col1:
        st.markdown("#### 👤 Personal & Temporal Details")
        name = st.text_input("Full Name (optional)", placeholder="e.g. Alex Vance")
        birth_date = st.date_input(
            "Date of Birth *",
            value=datetime.date(1998, 5, 15),
            min_value=datetime.date(1900, 1, 1),
            max_value=datetime.date.today(),
        )
        has_time = st.checkbox("Exact birth time is known", value=True)
        birth_time = st.time_input("Time of Birth (Local Time)", value=datetime.time(14, 30)) if has_time else None

    with sec_col2:
        st.markdown("#### 🌍 Geographic Birthplace")
        city_options = ["(Manual Coordinates)"] + sorted([c.title() for c in CITY_COORDS.keys()])
        city_choice = st.selectbox("Birthplace City", city_options, index=city_options.index("London") if "London" in city_options else 0)

        if city_choice == "(Manual Coordinates)":
            lat = st.number_input("Latitude (°N / -°S)", value=51.5074, min_value=-90.0, max_value=90.0, format="%.4f")
            lon = st.number_input("Longitude (°E / -°W)", value=-0.1278, min_value=-180.0, max_value=180.0, format="%.4f")
            tz_name = st.text_input("Timezone Identifier", value="Europe/London", placeholder="e.g. America/New_York")
        else:
            lat, lon, tz_name = None, None, None

        gender = st.selectbox("Biological Gender (optional demographic)", ["Prefer not to say", "Male", "Female", "Non-binary"])

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    submitted = st.form_submit_button("🪐 Compute & Generate Birth Chart", use_container_width=True)

# ── Computation & Results ────────────────────────────────────────────────────
if submitted:
    valid, msg = validate_birth_date(birth_date)
    if not valid:
        st.error(f"❌ Input Error: {msg}")
        st.stop()

    with st.spinner("Calculating orbital mechanics & planetary longitudes..."):
        if city_choice != "(Manual Coordinates)":
            chart = generate_birth_chart(
                birth_date=birth_date,
                birth_time=birth_time,
                city=city_choice,
            )
        else:
            chart = generate_birth_chart(
                birth_date=birth_date,
                birth_time=birth_time,
                latitude=lat,
                longitude=lon,
                timezone_name=tz_name,
            )

    if chart.error:
        st.error(f"Calculation Error: {chart.error}")
        st.stop()

    # Store in session state for other pages
    st.session_state["birth_chart"] = chart
    cdict = chart.to_dict()
    cdict["element_distribution"] = chart.element_distribution
    cdict["modality_distribution"] = chart.modality_distribution
    st.session_state["current_chart"] = cdict
    st.session_state["birth_name"] = name or "Cosmic Traveler"
    st.session_state["birth_date"] = str(birth_date)

    st.success("✅ Birth chart calculated successfully with high astrometric precision!")

    # Summary Metrics Row
    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; color:#CBD5E1; font-weight:700; margin-bottom:12px;'>Core Astrological Coordinates</p>", unsafe_allow_html=True)

    sun_sign = chart.planets.get("Sun", {}).get("sign", "N/A")
    moon_sign = chart.planets.get("Moon", {}).get("sign", "N/A")
    asc = chart.ascendant_sign or "N/A"
    utc_str = str(chart.utc_datetime)[:19] if chart.utc_datetime else "N/A"

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.metric("☉ Sun Sign", f"{get_sign_symbol(sun_sign)} {sun_sign}")
    with m_col2:
        st.metric("☽ Moon Sign", f"{get_sign_symbol(moon_sign)} {moon_sign}")
    with m_col3:
        st.metric("↑ Ascendant (Rising)", f"{get_sign_symbol(asc) if asc != 'N/A' else ''} {asc}")
    with m_col4:
        st.metric("⏱ Standard UTC Time", utc_str)

    # Planetary Positions Table & Circular Chart
    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
    c_tab1, c_tab2, c_tab3 = st.tabs(["🪐 Polar Chart Wheel", "📋 Ephemeris Data Table", "📊 Elemental Balance"])

    with c_tab1:
        # Create circular polar chart
        fig = go.Figure()

        # Outer Zodiac Ring
        theta_signs = np.linspace(0, 360, 13)
        for i, sign in enumerate(ZODIAC_SIGNS):
            mid_theta = (theta_signs[i] + theta_signs[i + 1]) / 2
            elem = get_element(sign)
            color_map = {"Fire": "#EF4444", "Earth": "#10B981", "Air": "#F59E0B", "Water": "#38BDF8"}
            fig.add_trace(go.Scatterpolar(
                r=[0.88], theta=[mid_theta],
                mode="text",
                text=[f"<b>{ZODIAC_SYMBOLS[sign]}</b><br><span style='font-size:10px;'>{sign}</span>"],
                textfont=dict(size=12, color=color_map[elem]),
                showlegend=False,
                hoverinfo="skip",
            ))

        # Inner Planet Markers
        for planet_name, pdata in chart.planets.items():
            lon_val = pdata["longitude"]
            fig.add_trace(go.Scatterpolar(
                r=[0.58], theta=[lon_val],
                mode="markers+text",
                marker=dict(size=11, color="#A78BFA", symbol="star-diamond"),
                text=[f"{get_planet_symbol(planet_name)}"],
                textposition="top center",
                textfont=dict(size=14, color="#F8FAFC"),
                name=f"{planet_name} ({pdata['sign']} {pdata['degree']:.1f}°)",
                hovertemplate=f"<b>{planet_name}</b>: {pdata['sign']} {pdata['degree']:.2f}° (Lon: {lon_val:.2f}°)<extra></extra>",
            ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=False, range=[0, 1]),
                angularaxis=dict(
                    direction="clockwise",
                    tickmode="array",
                    tickvals=list(range(0, 360, 30)),
                    ticktext=[f"{i*30}°" for i in range(12)],
                    gridcolor="rgba(48, 55, 80, 0.6)",
                    linecolor="#303750",
                    tickfont=dict(color="#CBD5E1", size=10),
                ),
                bgcolor="#171C30",
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
            showlegend=True,
            legend=dict(
                bgcolor="#171C30",
                bordercolor="#303750",
                font=dict(color="#CBD5E1", size=10),
            ),
            height=540,
            margin=dict(t=30, b=30, l=30, r=30),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c_tab2:
        table_rows = []
        for planet_name, pdata in chart.planets.items():
            h_num = chart.planet_houses.get(planet_name, "–")
            table_rows.append({
                "Body": f"{get_planet_symbol(planet_name)} {planet_name}",
                "Sign": f"{get_sign_symbol(pdata['sign'])} {pdata['sign']}",
                "Sign Degree": f"{pdata['degree']:.2f}°",
                "Ecliptic Longitude": f"{pdata['longitude']:.4f}°",
                "Element": get_element(pdata['sign']),
                "Modality": get_modality(pdata['sign']),
                "House": f"House {h_num}" if str(h_num).isdigit() else "–",
            })
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    with c_tab3:
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            elem_dist = chart.element_distribution
            c_dict = {"Fire": "#EF4444", "Earth": "#10B981", "Air": "#F59E0B", "Water": "#38BDF8"}
            fig_el = go.Figure(go.Bar(
                x=list(elem_dist.keys()),
                y=list(elem_dist.values()),
                marker_color=[c_dict.get(e, "#8B5CF6") for e in elem_dist.keys()],
                text=list(elem_dist.values()),
                textposition="auto",
            ))
            fig_el.update_layout(
                title=dict(text="Element Distribution (Fire, Earth, Air, Water)", font=dict(color="#F8FAFC")),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#CBD5E1"), height=320,
                xaxis=dict(gridcolor="rgba(48,55,80,0.5)"),
                yaxis=dict(gridcolor="rgba(48,55,80,0.5)"),
            )
            st.plotly_chart(fig_el, use_container_width=True)

        with b_col2:
            mod_dist = chart.modality_distribution
            m_dict = {"Cardinal": "#8B5CF6", "Fixed": "#EC4899", "Mutable": "#06B6D4"}
            fig_mo = go.Figure(go.Bar(
                x=list(mod_dist.keys()),
                y=list(mod_dist.values()),
                marker_color=[m_dict.get(m, "#A78BFA") for m in mod_dist.keys()],
                text=list(mod_dist.values()),
                textposition="auto",
            ))
            fig_mo.update_layout(
                title=dict(text="Modality Distribution (Cardinal, Fixed, Mutable)", font=dict(color="#F8FAFC")),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#CBD5E1"), height=320,
                xaxis=dict(gridcolor="rgba(48,55,80,0.5)"),
                yaxis=dict(gridcolor="rgba(48,55,80,0.5)"),
            )
            st.plotly_chart(fig_mo, use_container_width=True)

    # Next Steps CTA
    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
    st.info("💡 **Ready to run predictions?** Your birth chart features are cached in memory. Proceed to **Prediction** to classify your life themes!")
    st.page_link("pages/2_Prediction.py", label="Proceed to Machine Learning Predictions →", icon="🔮")
