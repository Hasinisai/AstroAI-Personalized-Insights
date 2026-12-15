"""
Page 2 – Automated ML Prediction & Four-Section Analysis
=========================================================
End-to-End Astrology Machine Learning Pipeline:
  1. User Input & Validation
  2. Birth Chart Calculation & Planetary Astrometry
  3. Automatic Best-Model Inference (No manual model selection)
  4. Personalized 4-Section Interpretation Profile
  5. Interactive User Feedback Collection
  6. Real-time Q-Learning Bellman Policy Updates
  7. Q-Learning Transparency Dashboard
"""

import datetime
import os
import sys
import streamlit as st
import plotly.express as px
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import ZODIAC_SIGNS
from src.ml.predict import predict_best_model
from src.ml.model_manager import (
    models_are_trained,
    get_best_model_info,
)
from src.astrology.birth_chart import (
    generate_birth_chart,
    CITY_COORDS,
    BirthChartResult,
)
from src.astrology.interpretation import (
    generate_personality_analysis,
    generate_career_guidance,
    generate_relationship_analysis,
    generate_personalized_advice,
)
from src.astrology.zodiac import get_sign_symbol, get_planet_symbol
from src.data.validation import validate_birth_date
from src.database.repository import (
    save_prediction,
    create_or_get_user,
    has_feedback_for_prediction,
    get_feedback_statistics,
)
from src.reinforcement_learning.recommendation_engine import (
    get_recommendation,
    process_user_feedback,
    get_or_create_agent,
)
from src.utils.theme import (
    apply_custom_theme,
    render_header,
    render_sidebar,
    render_sidebar_footer,
)

# ── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="AstroAI – Prediction & Analysis",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()
render_sidebar()
render_sidebar_footer()

render_header(
    title="🔮 Astrology Prediction & Analysis",
    subtitle="Automated Best-Model Inference, 4-Theme Profiling & Reinforcement Learning",
    badge="AI Prediction Engine",
)

# ── Verify Model Availability ────────────────────────────────────────────────
if not models_are_trained():
    st.error(
        "⚠️ Machine learning models or preprocessing artefacts have not been trained yet. "
        "Please run `python -m src.ml.train_models` from the project root to generate all required models."
    )
    st.stop()

# Retrieve dynamic best model info
try:
    best_key, best_accuracy, best_display_name = get_best_model_info()
except Exception as e:
    st.error(f"⚠️ Error resolving top model from evaluation benchmarks: {e}")
    st.stop()

# ── Banner: Automatic Model Selection Indicator ──────────────────────────────
st.markdown(
    f"""
    <div class="model-selected-badge">
        <span class="badge-tag">Auto-Selected Model</span>
        <span>Using <strong>{best_display_name}</strong> (Highest Validated Benchmark)</span>
        <span class="badge-acc">★ {best_accuracy * 100:.1f}% Accuracy</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Workflow Process Stepper ─────────────────────────────────────────────────
st.markdown(
    """
    <div class="process-stepper">
        <div class="step-item active"><span class="step-num">1</span> Birth Input</div>
        <span class="step-divider">›</span>
        <div class="step-item active"><span class="step-num">2</span> Astrometry</div>
        <span class="step-divider">›</span>
        <div class="step-item active"><span class="step-num">3</span> Best-Model ML</div>
        <span class="step-divider">›</span>
        <div class="step-item active"><span class="step-num">4</span> 4-Theme Profile</div>
        <span class="step-divider">›</span>
        <div class="step-item active"><span class="step-num">5</span> RL Feedback</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: USER INPUT FORM
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    "<p style='font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; "
    "color:#CBD5E1; font-weight:700; margin-bottom:12px;'>Step 1: Birth Information</p>",
    unsafe_allow_html=True,
)

# Check if active chart exists from Birth Chart Generator page
has_cached_chart = "current_chart" in st.session_state and st.session_state["current_chart"] is not None
use_cached = False

if has_cached_chart:
    cached_info = st.session_state["current_chart"]
    sun_c = cached_info.get("sun_sign", "—")
    moon_c = cached_info.get("moon_sign", "—")
    asc_c = cached_info.get("ascendant_sign", "—")
    use_cached = st.checkbox(
        f"⚡ Fast-load active birth chart from Step 1 (Sun: {sun_c}, Moon: {moon_c}, Ascendant: {asc_c})",
        value=True,
    )

with st.form("prediction_input_form"):
    sec1, sec2 = st.columns(2)

    with sec1:
        st.markdown("##### 👤 Personal & Temporal Details")
        user_name = st.text_input("Full Name (optional)", placeholder="e.g. Alex Vance", value="Cosmic Explorer")
        birth_date = st.date_input(
            "Date of Birth *",
            value=datetime.date(1998, 5, 15),
            min_value=datetime.date(1900, 1, 1),
            max_value=datetime.date.today(),
        )
        has_time = st.checkbox("Exact birth time is known", value=True)
        birth_time = (
            st.time_input("Time of Birth (Local Time)", value=datetime.time(14, 30))
            if has_time else None
        )

    with sec2:
        st.markdown("##### 🌍 Geographic Birthplace")
        city_options = ["(Manual Coordinates)"] + sorted(c.title() for c in CITY_COORDS.keys())
        default_city = "London"
        city_idx = city_options.index(default_city) if default_city in city_options else 0
        city_choice = st.selectbox("Birthplace City", city_options, index=city_idx)

        if city_choice == "(Manual Coordinates)":
            lat_in = st.number_input("Latitude (°N / -°S)", value=51.5074, min_value=-90.0, max_value=90.0, format="%.4f")
            lon_in = st.number_input("Longitude (°E / -°W)", value=-0.1278, min_value=-180.0, max_value=180.0, format="%.4f")
            tz_in = st.text_input("Timezone Identifier", value="Europe/London", placeholder="e.g. America/New_York")
        else:
            lat_in, lon_in, tz_in = None, None, None

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    submitted = st.form_submit_button("🚀 Run Complete Pipeline (Prediction & Analysis)", use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 & 3: BIRTH CHART GENERATION & AUTOMATIC PREDICTION EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
if submitted or ("prediction_results" in st.session_state and st.session_state.get("prediction_results")):
    if submitted:
        # 1. Validation
        valid, msg = validate_birth_date(birth_date)
        if not valid:
            st.error(f"❌ Input Validation Error: {msg}")
            st.stop()

        # 2. Astrometry computation
        with st.spinner("Calculating orbital mechanics & planetary longitudes..."):
            if use_cached and has_cached_chart:
                chart_data = st.session_state["current_chart"]
                chart = None
            else:
                try:
                    if city_choice != "(Manual Coordinates)":
                        chart: BirthChartResult = generate_birth_chart(
                            birth_date=birth_date,
                            birth_time=birth_time,
                            city=city_choice,
                        )
                    else:
                        chart: BirthChartResult = generate_birth_chart(
                            birth_date=birth_date,
                            birth_time=birth_time,
                            latitude=lat_in,
                            longitude=lon_in,
                            timezone_name=tz_in,
                        )
                except Exception as e:
                    st.error(f"❌ Failed to calculate birth chart: {e}")
                    st.stop()

                if chart.error:
                    st.error(f"❌ Birth Chart Calculation Error: {chart.error}")
                    st.stop()

                chart_data = chart.to_dict()
                chart_data["element_distribution"] = chart.element_distribution
                chart_data["modality_distribution"] = chart.modality_distribution
                st.session_state["current_chart"] = chart_data

        # 3. Automatic ML Prediction
        with st.spinner(f"Running inference using automatically selected top model ({best_display_name})..."):
            try:
                prediction_res = predict_best_model(chart_data)
            except Exception as e:
                st.error(f"❌ Prediction pipeline failed: {e}")
                st.stop()

        # 4. Q-Learning Policy Recommendation
        rl_recommendation = get_recommendation(
            predicted_category=prediction_res["predicted_category"],
            chart_data=chart_data,
        )

        # 5. Database Persistence
        try:
            uid = create_or_get_user(
                display_name=user_name,
                birth_date=str(birth_date),
                birth_time=str(birth_time) if birth_time else "12:00:00",
                birthplace=city_choice if city_choice != "(Manual Coordinates)" else f"{lat_in}, {lon_in}",
            )
            chart_summary = (
                f"Sun: {chart_data.get('sun_sign')}, "
                f"Moon: {chart_data.get('moon_sign')}, "
                f"Asc: {chart_data.get('ascendant_sign')}"
            )
            pred_id = save_prediction(
                user_id=uid,
                model_name=prediction_res["model_used"],
                predicted_category=prediction_res["predicted_category"],
                probabilities=prediction_res["probabilities"],
                chart_summary=chart_summary,
                model_accuracy=best_accuracy,
                recommended_action=rl_recommendation["action_name"],
                state_key=rl_recommendation["state_key"],
            )
        except Exception:
            pred_id = "temp-" + datetime.datetime.now().strftime("%Y%m%d%H%M%S")

        # 6. Generate 4 Structured Analysis Sections
        personality = generate_personality_analysis(chart_data, prediction_res)
        career = generate_career_guidance(chart_data, prediction_res)
        relationships = generate_relationship_analysis(chart_data, prediction_res)
        advice = generate_personalized_advice(
            chart_data, prediction_res, personality, career, relationships
        )

        # Cache in session state
        st.session_state["prediction_results"] = {
            "prediction_id": pred_id,
            "chart_data": chart_data,
            "prediction": prediction_res,
            "recommendation": rl_recommendation,
            "personality": personality,
            "career": career,
            "relationships": relationships,
            "advice": advice,
            "user_name": user_name,
        }

    # Retrieve cached result
    results = st.session_state["prediction_results"]
    p_id = results["prediction_id"]
    c_data = results["chart_data"]
    p_data = results["prediction"]
    r_data = results["recommendation"]
    pers = results["personality"]
    car = results["career"]
    rel = results["relationships"]
    adv = results["advice"]

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2 DISPLAY: BIRTH CHART SUMMARY
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(
        "<p style='font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; "
        "color:#CBD5E1; font-weight:700; margin-bottom:10px;'>Step 2: Celestial Coordinates Summary</p>",
        unsafe_allow_html=True,
    )

    key_planets = ["Sun", "Moon", "Mercury", "Venus", "Mars", "Jupiter", "Saturn"]
    planet_cols = st.columns(len(key_planets))
    for col, p_name in zip(planet_cols, key_planets):
        sign = c_data.get(f"{p_name.lower()}_sign", "—")
        house_num = c_data.get(f"{p_name.lower()}_house")
        house_str = f"House {house_num}" if house_num else None
        with col:
            st.metric(
                label=f"{get_planet_symbol(p_name)} {p_name}",
                value=f"{get_sign_symbol(sign)} {sign}",
                delta=house_str,
            )

    asc_val = c_data.get("ascendant_sign", "Aries")
    dom_el = c_data.get("dominant_element", "Fire")
    dom_mod = c_data.get("dominant_modality", "Cardinal")

    st.markdown(
        f"""
        <div style="background: rgba(255,255,255,0.03); border: 1px solid #2B334D; border-radius: 8px; padding: 10px 16px; margin: 10px 0 20px 0; font-size: 0.88rem; color: #CBD5E1;">
            ⬆️ <strong>Ascendant:</strong> <span style="color:#F8FAFC;">{asc_val}</span> &nbsp;•&nbsp;
            🔥 <strong>Dominant Element:</strong> <span style="color:#A78BFA;">{dom_el}</span> &nbsp;•&nbsp;
            ⚙️ <strong>Dominant Modality:</strong> <span style="color:#38BDF8;">{dom_mod}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3 DISPLAY: AUTOMATIC ML PREDICTION & PROBABILITIES
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown(
        "<p style='font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; "
        "color:#CBD5E1; font-weight:700; margin-bottom:10px;'>Step 3: Machine Learning Classification Output</p>",
        unsafe_allow_html=True,
    )

    pred_c1, pred_c2, pred_c3 = st.columns(3)
    with pred_c1:
        st.metric(
            label="Predicted Core Archetype",
            value=p_data["predicted_category"],
        )
    with pred_c2:
        st.metric(
            label="Inference Confidence",
            value=f"{p_data['confidence'] * 100:.1f}%",
        )
    with pred_c3:
        st.metric(
            label="Automatically Selected Model",
            value=p_data.get("model_display_name", best_display_name),
            delta=f"Benchmark: {best_accuracy * 100:.1f}% Acc",
        )

    # Probability Distribution Bar Chart
    prob_dict = p_data["probabilities"]
    prob_df = pd.DataFrame({
        "Archetype Category": list(prob_dict.keys()),
        "Probability (%)": [round(val * 100, 2) for val in prob_dict.values()],
    })

    fig = px.bar(
        prob_df,
        x="Probability (%)",
        y="Archetype Category",
        orientation="h",
        color="Archetype Category",
        color_discrete_sequence=["#8B5CF6", "#06B6D4", "#EC4899", "#10B981"],
        text=[f"{v:.1f}%" for v in prob_df["Probability (%)"]],
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC"),
        title=dict(text="Class Probability Distribution", font=dict(color="#F8FAFC", size=14)),
        xaxis=dict(range=[0, 100], gridcolor="rgba(48,55,80,0.5)", tickfont=dict(color="#CBD5E1")),
        yaxis=dict(gridcolor="rgba(48,55,80,0.5)", tickfont=dict(color="#F8FAFC", size=12)),
        showlegend=False,
        height=240,
        margin=dict(l=15, r=15, t=35, b=15),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4 DISPLAY: FOUR PERSONALIZED ANALYSIS SECTIONS
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; "
        "color:#CBD5E1; font-weight:700; margin-bottom:10px;'>Step 4: Personalized Astrological Analysis</p>",
        unsafe_allow_html=True,
    )

    tab_pers, tab_car, tab_rel, tab_adv = st.tabs([
        "🌟 Personality",
        "💼 Career",
        "💞 Relationships",
        "✨ Personalized Advice",
    ])

    # 1. Personality
    with tab_pers:
        st.markdown(f"#### 🌟 Personality Profile — {c_data.get('sun_sign')} Sun & {c_data.get('moon_sign')} Moon")
        st.write(pers["summary"])

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown("**Core Strengths**")
            for item in pers.get("strengths", []):
                st.markdown(f"• {item}")
        with p_col2:
            st.markdown("**Potential Challenges**")
            for item in pers.get("challenges", []):
                st.markdown(f"• {item}")

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        st.markdown("**Suggestions for Growth**")
        for item in pers.get("growth_suggestions", []):
            st.markdown(f"• {item}")

    # 2. Career
    with tab_car:
        st.markdown(f"#### 💼 Professional Guidance — Mars in {c_data.get('mars_sign')} & Saturn in {c_data.get('saturn_sign')}")
        st.write(car["work_style"])

        c_col1, c_col2 = st.columns(2)
        with c_col1:
            st.markdown("**Professional Strengths**")
            for item in car.get("strengths", []):
                st.markdown(f"• {item}")

            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            st.markdown("**Career Fields to Explore**")
            for item in car.get("career_fields", []):
                st.markdown(f"• {item.title()}")

        with c_col2:
            st.markdown("**Key Skills to Cultivate**")
            for item in car.get("skills_to_develop", []):
                st.markdown(f"• {item}")

            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            st.markdown("**Actionable Career Steps**")
            for item in car.get("next_steps", []):
                st.markdown(f"• {item}")

    # 3. Relationships
    with tab_rel:
        st.markdown(f"#### 💞 Relationship Insights — Venus in {c_data.get('venus_sign')} & Moon in {c_data.get('moon_sign')}")
        st.write(rel["communication_style"])

        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.markdown("**Emotional Needs**")
            for item in rel.get("emotional_needs", []):
                st.markdown(f"• {item}")

            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            st.markdown("**Strengths in Partnerships**")
            for item in rel.get("strengths", []):
                st.markdown(f"• {item}")

        with r_col2:
            st.markdown("**Growth Opportunities**")
            for item in rel.get("areas_for_growth", []):
                st.markdown(f"• {item}")

            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            st.markdown("**Healthy Relationship Practices**")
            for item in rel.get("suggestions", []):
                st.markdown(f"• {item}")

    # 4. Personalized Advice
    with tab_adv:
        st.markdown("#### ✨ Synthesized Action Plan & Growth Advice")

        # Mention Q-learning recommendation highlight
        st.markdown(
            f"""
            <div style="background: rgba(139, 92, 246, 0.12); border-left: 3px solid #8B5CF6; border-radius: 6px; padding: 10px 14px; margin-bottom: 14px; font-size: 0.9rem;">
                🎯 <strong>Adaptive Personalization Focus:</strong> The Q-learning policy recommends prioritizing 
                <strong>{r_data['action_name']}</strong> for your current chart state.
            </div>
            """,
            unsafe_allow_html=True,
        )

        a_col1, a_col2 = st.columns(2)
        with a_col1:
            st.markdown("**Personal Growth Actions**")
            for item in adv.get("personal_growth", []):
                st.markdown(f"• {item}")

            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            st.markdown("**Career Directives**")
            for item in adv.get("career_actions", []):
                st.markdown(f"• {item}")

        with a_col2:
            st.markdown("**Relationship Suggestions**")
            for item in adv.get("relationship_tips", []):
                st.markdown(f"• {item}")

            st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
            st.markdown("**Immediate Priority Next Steps**")
            for item in adv.get("immediate_actions", []):
                st.markdown(f"• {item}")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5 & 6: USER FEEDBACK & Q-LEARNING UPDATE
    # ─────────────────────────────────────────────────────────────────────────
    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    already_submitted = has_feedback_for_prediction(p_id) or st.session_state.get(f"feedback_done_{p_id}", False)

    if not already_submitted:
        st.markdown("""
        <div class="feedback-card">
            <div class="feedback-title">💬 Step 5: Was this analysis helpful to you?</div>
            <div class="feedback-sub">
                Your feedback provides numerical rewards directly to our tabular Q-learning agent,
                updating state-action values via the Bellman equation to personalize future readings.
            </div>
        </div>
        """, unsafe_allow_html=True)

        with st.form(f"feedback_form_{p_id}"):
            fb_col1, fb_col2 = st.columns([1, 2])
            with fb_col1:
                feedback_choice = st.radio(
                    "Select Your Rating:",
                    options=["Helpful", "Neutral", "Not Helpful"],
                    index=0,
                    help="Helpful (+1 Reward), Neutral (0 Reward), Not Helpful (-1 Reward)",
                )
            with fb_col2:
                notes = st.text_input(
                    "What would you like us to improve? (optional)",
                    placeholder="e.g. Provide more specific career project ideas",
                )

            submit_fb = st.form_submit_button("Submit Rating & Update Q-Table", use_container_width=True)

            if submit_fb:
                try:
                    update_res = process_user_feedback(
                        prediction_id=p_id,
                        feedback_label=feedback_choice,
                        improvement_notes=notes,
                        state=r_data["state"],
                        action_idx=r_data["action_idx"],
                        recommended_action=r_data["action_name"],
                    )
                    st.session_state[f"feedback_done_{p_id}"] = True
                    st.session_state["latest_rl_update"] = update_res
                    st.success(
                        f"✅ Feedback recorded successfully! Q-table updated: "
                        f"`{update_res['old_q_value']:.4f}` → `{update_res['new_q_value']:.4f}` "
                        f"(Reward: {update_res['reward']:+.0f}, ΔQ: {update_res['delta_q']:+.4f}, "
                        f"Total Agent Updates: {update_res['total_updates']})"
                    )
                except Exception as ex:
                    st.error(f"❌ Feedback submission failed: {ex}")
    else:
        st.markdown(
            f"""
            <div style="background: rgba(34, 197, 94, 0.12); border: 1px solid rgba(34, 197, 94, 0.4); border-radius: 10px; padding: 14px 20px; margin: 15px 0;">
                <span style="color:#4ADE80; font-weight:700;">✓ Feedback Recorded:</span>
                <span style="color:#CBD5E1;"> Thank you! Your response has updated the Q-learning policy in SQLite and persistent model storage.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: Q-LEARNING TRANSPARENCY SECTION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

with st.expander("🧠 Learning from Your Feedback (Q-Learning Transparency)", expanded=False):
    st.markdown(
        """
        <p style="font-size:0.9rem; color:#CBD5E1; line-height:1.55;">
        AstroAI implements an online tabular <strong>Q-Learning Reinforcement Learning agent</strong>.
        User feedback produces rewards (<strong>+1</strong> for Helpful, <strong>0</strong> for Neutral, <strong>-1</strong> for Not Helpful).
        The agent updates its policy matrix using the Bellman equation:
        </p>
        <p style="font-family: monospace; background: #121728; padding: 8px 12px; border-radius: 6px; color: #A78BFA; font-size: 0.85rem;">
        Q(s, a) ← Q(s, a) + α [ r + γ · max Q(s', a') - Q(s, a) ]
        </p>
        """,
        unsafe_allow_html=True,
    )

    stats = get_feedback_statistics()
    agent = get_or_create_agent()

    q_col1, q_col2, q_col3, q_col4 = st.columns(4)
    with q_col1:
        st.metric("Total User Feedbacks", stats["total_feedback"])
    with q_col2:
        st.metric("Helpful (+1)", stats["helpful_count"])
    with q_col3:
        st.metric("Neutral / Negative", f"{stats['neutral_count']} / {stats['not_helpful_count']}")
    with q_col4:
        st.metric("Agent Q-Updates", agent.total_updates)

    q_col5, q_col6 = st.columns(2)
    with q_col5:
        st.metric("Exploration Rate (ε)", f"{agent.epsilon:.4f}")
    with q_col6:
        latest = stats.get("latest_update")
        if latest:
            st.metric(
                "Latest Q-Value Shift (ΔQ)",
                f"{latest['delta']:+.4f}",
                delta=f"{latest['old_q']} → {latest['new_q']}",
            )
        else:
            st.metric("Latest Q-Value Shift (ΔQ)", "0.0000", delta="No feedback logged yet")

# ─────────────────────────────────────────────────────────────────────────────
# ACADEMIC DISCLAIMER FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="disclaimer-card">
        <strong>Academic & Curriculum Notice:</strong> AstroAI is an educational machine learning demonstration
        integrating Astrometry, Supervised Multi-Class Ensemble Learning, and Reinforcement Learning.
        Astrological archetypes are synthetic heuristics and are not scientifically established facts.
    </div>
    """,
    unsafe_allow_html=True,
)
