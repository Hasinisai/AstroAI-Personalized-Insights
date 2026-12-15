"""
AstroAI Theme & UI Styling System
==================================
Centralized CSS styles, color palette, responsive layout rules, and reusable UI
components for a modern, high-contrast AI SaaS dashboard aesthetic.
"""

import streamlit as st


# ── COLOR PALETTE CONSTANTS ──────────────────────────────────────────────────
THEME = {
    "bg_main": "#0B1020",
    "bg_sidebar": "#111827",
    "bg_card": "#171C30",
    "bg_card_hover": "#1F2747",
    "border": "#303750",
    "border_focus": "#8B5CF6",
    "primary_purple": "#8B5CF6",
    "secondary_purple": "#A78BFA",
    "soft_violet": "#C4B5FD",
    "text_primary": "#FFFFFF",
    "text_secondary": "#E2E8F0",
    "text_muted": "#94A3B8",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "error": "#EF4444",
}


def apply_custom_theme():
    """
    Inject global high-contrast CSS overrides into the Streamlit app.
    Ensures 100% visible text, crisp sidebar navigation, dark table cards,
    and polished UI components across all pages.
    """
    st.markdown("""
    <style>
        /* ── Google Fonts: Inter ────────────────────────────────────────── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

        html, body, [class*="css"], [class*="st-"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
            color: #F8FAFC !important;
        }

        /* ── Main Application Container ─────────────────────────────────── */
        .stApp {
            background-color: #0B1020 !important;
            background-image: 
                radial-gradient(at 0% 0%, rgba(139, 92, 246, 0.12) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(59, 130, 246, 0.08) 0px, transparent 50%) !important;
            color: #F8FAFC !important;
        }

        .main .block-container {
            max-width: 1200px !important;
            padding-top: 1.5rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }

        /* ── Universal High-Contrast Typography ─────────────────────────── */
        h1, h2, h3, h4, h5, h6 {
            color: #FFFFFF !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em !important;
        }

        p, span, div, li {
            color: #E2E8F0 !important;
        }

        strong, b {
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }

        /* ── Streamlit Form Labels & Widget Text ────────────────────────── */
        label[data-testid="stWidgetLabel"] p,
        label[data-testid="stWidgetLabel"] span,
        .stSelectbox label, 
        .stTextInput label, 
        .stDateInput label, 
        .stTimeInput label, 
        .stNumberInput label,
        .stRadio label,
        .stCheckbox label span {
            color: #F8FAFC !important;
            font-size: 0.95rem !important;
            font-weight: 600 !important;
            margin-bottom: 4px !important;
        }

        /* ── Sidebar Styling ────────────────────────────────────────────── */
        section[data-testid="stSidebar"] {
            background-color: #111827 !important;
            border-right: 1px solid #303750 !important;
        }

        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem !important;
            padding-left: 1.2rem !important;
            padding-right: 1.2rem !important;
        }

        /* ── CRITICAL: Sidebar Navigation Links (Streamlit 1.43) ──────────── */
        [data-testid="stSidebarNav"] {
            background-color: transparent !important;
            padding-top: 0.5rem !important;
            padding-bottom: 1rem !important;
        }

        [data-testid="stSidebarNavItems"] {
            padding: 0 !important;
            margin: 0 !important;
        }

        /* ── Primary selector for Streamlit 1.43 nav links ── */
        [data-testid="stSidebarNavLink"] {
            background-color: #1A2035 !important;
            border: 1px solid #303750 !important;
            border-radius: 8px !important;
            padding: 9px 14px !important;
            margin-bottom: 5px !important;
            display: flex !important;
            align-items: center !important;
            text-decoration: none !important;
            transition: all 0.2s ease !important;
        }

        /* Text / span inside nav links */
        [data-testid="stSidebarNavLink"] span,
        [data-testid="stSidebarNavLink"] p {
            color: #F0F4FF !important;
            font-size: 0.93rem !important;
            font-weight: 600 !important;
        }

        /* Hover */
        [data-testid="stSidebarNavLink"]:hover {
            background-color: #1F2747 !important;
            border-color: #8B5CF6 !important;
            transform: translateX(3px) !important;
        }

        [data-testid="stSidebarNavLink"]:hover span,
        [data-testid="stSidebarNavLink"]:hover p {
            color: #FFFFFF !important;
        }

        /* Active / current page */
        [data-testid="stSidebarNavLink"][aria-current="page"] {
            background: linear-gradient(90deg, rgba(139,92,246,0.35) 0%, rgba(139,92,246,0.12) 100%) !important;
            border: 1px solid #8B5CF6 !important;
            border-left: 4px solid #8B5CF6 !important;
            font-weight: 700 !important;
            box-shadow: 0 4px 12px rgba(139,92,246,0.2) !important;
        }

        [data-testid="stSidebarNavLink"][aria-current="page"] span,
        [data-testid="stSidebarNavLink"][aria-current="page"] p {
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }

        /* Fallback: catch all <a> tags inside sidebar nav */
        section[data-testid="stSidebar"] nav a,
        [data-testid="stSidebarNav"] a {
            color: #F0F4FF !important;
            text-decoration: none !important;
        }

        section[data-testid="stSidebar"] nav a span,
        [data-testid="stSidebarNav"] a span {
            color: #F0F4FF !important;
        }

        /* ── Tables & DataFrames (Dark Card Theme) ───────────────────────── */
        [data-testid="stDataFrame"],
        [data-testid="stTable"],
        div[data-testid="stDataFrame"] > div,
        div[data-testid="stDataFrame"] iframe {
            border: 1px solid #303750 !important;
            border-radius: 10px !important;
            background-color: #171C30 !important;
        }

        /* st.table HTML tables */
        table, thead, tbody, tr, th, td {
            background-color: #171C30 !important;
            color: #F8FAFC !important;
            border-color: #303750 !important;
        }

        th {
            background-color: #1E2540 !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            font-size: 0.9rem !important;
            border-bottom: 2px solid #303750 !important;
            padding: 12px 14px !important;
        }

        td {
            color: #E2E8F0 !important;
            font-size: 0.88rem !important;
            border-bottom: 1px solid #303750 !important;
            padding: 10px 14px !important;
        }

        /* Streamlit dataframe glide-data-grid wrapper */
        .stDataFrame [class*="gdg-"],
        .stDataFrame canvas {
            background-color: #171C30 !important;
            color: #F8FAFC !important;
        }

        /* ── Input Controls & Form Fields ───────────────────────────────── */
        div[data-baseweb="input"],
        div[data-baseweb="select"] > div,
        input, select {
            background-color: #171C30 !important;
            border: 1px solid #303750 !important;
            color: #FFFFFF !important;
            border-radius: 8px !important;
        }

        div[data-baseweb="input"]:focus-within,
        div[data-baseweb="select"] > div:focus-within {
            border-color: #8B5CF6 !important;
            box-shadow: 0 0 0 1px #8B5CF6 !important;
        }

        /* ── Buttons ────────────────────────────────────────────────────── */
        .stButton > button {
            background: linear-gradient(135deg, #8B5CF6 0%, #6D28D9 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(167, 139, 250, 0.4) !important;
            border-radius: 8px !important;
            padding: 9px 22px !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
            box-shadow: 0 4px 14px rgba(139, 92, 246, 0.3) !important;
            transition: all 0.2s ease !important;
        }

        .stButton > button:hover {
            background: linear-gradient(135deg, #9333EA 0%, #7C3AED 100%) !important;
            box-shadow: 0 6px 20px rgba(139, 92, 246, 0.45) !important;
            transform: translateY(-1px) !important;
            border-color: rgba(167, 139, 250, 0.6) !important;
        }

        .stButton > button:active {
            transform: translateY(0) !important;
        }

        /* ── Streamlit Metrics ──────────────────────────────────────────── */
        [data-testid="stMetric"] {
            background-color: #171C30 !important;
            border: 1px solid #303750 !important;
            border-radius: 12px !important;
            padding: 16px 20px !important;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25) !important;
        }

        [data-testid="stMetricLabel"] p {
            color: #CBD5E1 !important;
            font-size: 0.88rem !important;
            font-weight: 600 !important;
        }

        [data-testid="stMetricValue"] {
            color: #FFFFFF !important;
            font-size: 1.75rem !important;
            font-weight: 800 !important;
        }

        /* ── Tabs ───────────────────────────────────────────────────────── */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px !important;
            background-color: transparent !important;
            border-bottom: 1px solid #303750 !important;
            padding-bottom: 4px !important;
        }

        .stTabs [data-baseweb="tab"] {
            background-color: transparent !important;
            color: #CBD5E1 !important;
            border-radius: 6px 6px 0 0 !important;
            padding: 8px 18px !important;
            font-weight: 500 !important;
            border: none !important;
        }

        .stTabs [aria-selected="true"] {
            background-color: rgba(139, 92, 246, 0.18) !important;
            color: #FFFFFF !important;
            border-bottom: 2px solid #8B5CF6 !important;
            font-weight: 700 !important;
        }

        /* ── Custom Cards & Badges ──────────────────────────────────────── */
        .app-header {
            text-align: center;
            margin-bottom: 2rem;
            padding: 1rem 0 0.5rem 0;
        }

        .app-title-badge-wrapper {
            margin-bottom: 8px;
        }

        .app-title-badge {
            font-size: 0.75rem;
            background: linear-gradient(135deg, #8B5CF6 0%, #6D28D9 100%);
            color: #FFFFFF !important;
            padding: 4px 12px;
            border-radius: 20px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            display: inline-block;
            box-shadow: 0 2px 8px rgba(139, 92, 246, 0.35);
        }

        .app-title {
            font-size: 2.3rem;
            font-weight: 800;
            color: #FFFFFF !important;
            letter-spacing: -0.03em;
            margin-bottom: 0.4rem;
            line-height: 1.2;
        }

        .app-subtitle {
            font-size: 1.05rem;
            color: #CBD5E1 !important;
            font-weight: 400;
            margin: 0;
            line-height: 1.5;
        }

        /* Welcome Card */
        .welcome-card {
            background: linear-gradient(135deg, #171C30 0%, #1E2542 100%);
            border: 1px solid #303750;
            border-radius: 12px;
            padding: 22px 26px;
            margin-bottom: 1.8rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
        }

        .welcome-title {
            font-size: 1.3rem;
            font-weight: 700;
            color: #FFFFFF !important;
            margin-bottom: 8px;
        }

        .welcome-desc {
            font-size: 0.98rem;
            color: #E2E8F0 !important;
            line-height: 1.6;
            margin: 0;
        }

        /* Stat Card */
        .stat-card {
            background-color: #171C30;
            border: 1px solid #303750;
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
        }

        .stat-label {
            font-size: 0.88rem;
            color: #CBD5E1 !important;
            font-weight: 600;
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .stat-value {
            font-size: 1.75rem;
            font-weight: 800;
            color: #FFFFFF !important;
            line-height: 1.2;
        }

        .stat-subtext {
            font-size: 0.82rem;
            color: #A78BFA !important;
            margin-top: 4px;
            font-weight: 500;
        }

        /* Feature Card */
        .feature-card {
            background-color: #171C30;
            border: 1px solid #303750;
            border-radius: 12px;
            padding: 22px;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
            transition: all 0.2s ease;
        }

        .feature-card:hover {
            border-color: rgba(139, 92, 246, 0.7);
            background-color: #1A213B;
            transform: translateY(-2px);
        }

        .feature-header {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 10px;
        }

        .feature-icon-box {
            width: 40px;
            height: 40px;
            border-radius: 8px;
            background: rgba(139, 92, 246, 0.2);
            border: 1px solid rgba(139, 92, 246, 0.4);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.3rem;
            flex-shrink: 0;
        }

        .feature-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #FFFFFF !important;
            margin: 0;
        }

        .feature-desc {
            font-size: 0.92rem;
            color: #E2E8F0 !important;
            line-height: 1.55;
            margin-bottom: 14px;
        }

        /* Disclaimer Card */
        .disclaimer-card {
            background-color: rgba(245, 158, 11, 0.1);
            border: 1px solid rgba(245, 158, 11, 0.4);
            border-radius: 10px;
            padding: 16px 20px;
            margin-top: 2rem;
            color: #FEF08A !important;
            font-size: 0.9rem;
            line-height: 1.55;
        }

        .disclaimer-card strong {
            color: #FDE047 !important;
        }

        /* Sidebar Brand */
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding-bottom: 14px;
            border-bottom: 1px solid #303750;
            margin-bottom: 16px;
        }

        .sidebar-brand-title {
            font-size: 1.4rem;
            font-weight: 800;
            color: #FFFFFF !important;
            margin: 0;
            letter-spacing: -0.02em;
        }

        .sidebar-brand-subtitle {
            font-size: 0.82rem;
            color: #A78BFA !important;
            margin: 0;
            font-weight: 500;
        }

        /* Status Badge */
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(34, 197, 94, 0.15);
            border: 1px solid rgba(34, 197, 94, 0.4);
            color: #4ADE80 !important;
            font-size: 0.82rem;
            font-weight: 700;
            padding: 5px 12px;
            border-radius: 20px;
        }

        /* Auto-Model Selected Badge */
        .model-selected-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.25) 0%, rgba(59, 130, 246, 0.2) 100%);
            border: 1px solid rgba(139, 92, 246, 0.55);
            border-radius: 12px;
            padding: 10px 16px;
            margin: 8px 0 16px 0;
            color: #FFFFFF !important;
            font-size: 0.95rem;
            font-weight: 600;
            box-shadow: 0 4px 14px rgba(139, 92, 246, 0.15);
        }

        .model-selected-badge .badge-tag {
            background: #8B5CF6;
            color: #FFFFFF !important;
            font-size: 0.72rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            padding: 3px 8px;
            border-radius: 6px;
        }

        .model-selected-badge .badge-acc {
            color: #4ADE80 !important;
            font-weight: 700;
            margin-left: auto;
        }

        /* Feedback Section Card */
        .feedback-card {
            background: linear-gradient(145deg, #171C30 0%, #1A213B 100%);
            border: 1px solid #303750;
            border-radius: 14px;
            padding: 24px;
            margin: 20px 0;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
        }

        .feedback-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #FFFFFF !important;
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .feedback-sub {
            font-size: 0.9rem;
            color: #CBD5E1 !important;
            margin-bottom: 16px;
        }

        /* Q-Learning Dashboard Card */
        .q-stat-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 12px;
            margin-top: 12px;
        }

        .q-stat-card {
            background-color: #121728;
            border: 1px solid #2B334D;
            border-radius: 10px;
            padding: 14px;
            text-align: center;
        }

        .q-stat-num {
            font-size: 1.5rem;
            font-weight: 800;
            color: #A78BFA !important;
        }

        .q-stat-label {
            font-size: 0.78rem;
            color: #94A3B8 !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-top: 4px;
            font-weight: 600;
        }

        /* Step Process Banner */
        .process-stepper {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: #141A2D;
            border: 1px solid #2E3856;
            border-radius: 10px;
            padding: 10px 16px;
            margin-bottom: 20px;
            overflow-x: auto;
        }

        .step-item {
            display: flex;
            align-items: center;
            gap: 8px;
            color: #94A3B8 !important;
            font-size: 0.82rem;
            font-weight: 600;
            white-space: nowrap;
        }

        .step-item.active {
            color: #A78BFA !important;
            font-weight: 700;
        }

        .step-item.active .step-num {
            background: #8B5CF6;
            color: #FFFFFF !important;
        }

        .step-num {
            width: 22px;
            height: 22px;
            border-radius: 50%;
            background: #252D47;
            color: #CBD5E1 !important;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.75rem;
        }

        .step-divider {
            color: #3B4668 !important;
            font-size: 0.9rem;
        }

        /* Hide Default Streamlit Menu & Footer */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: rgba(11, 16, 32, 0.85) !important;
            backdrop-filter: blur(8px) !important;
        }
    </style>
    """, unsafe_allow_html=True)


def render_header(title: str, subtitle: str = "", badge: str = "AstroAI"):
    """Render a clean, modern page header with a centered chip badge and high-contrast text."""
    subtitle_html = f'<p class="app-subtitle">{subtitle}</p>' if subtitle else ''
    badge_html = f'<div class="app-title-badge-wrapper"><span class="app-title-badge">{badge}</span></div>' if badge else ''
    st.markdown(f"""
    <div class="app-header">
        {badge_html}
        <div class="app-title">{title}</div>
        {subtitle_html}
    </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Render a clean, professional sidebar header with brand logo and system health status."""
    import os
    from config import RAW_DATASET_PATH, MODEL_RESULTS_PATH
    from src.ml.model_manager import models_are_trained

    with st.sidebar:
        st.markdown("""
        <div class="sidebar-brand">
            <span style="font-size: 1.9rem;">🔮</span>
            <div>
                <div class="sidebar-brand-title">AstroAI</div>
                <div class="sidebar-brand-subtitle">Intelligent Astrology Platform</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # System Health Indicators
        dataset_ok = os.path.exists(RAW_DATASET_PATH)
        models_ok = models_are_trained()
        results_ok = os.path.exists(MODEL_RESULTS_PATH)

        st.markdown("<p style='font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; color:#CBD5E1; font-weight:700; margin: 12px 0 6px 0;'>System Health</p>", unsafe_allow_html=True)

        if dataset_ok and models_ok and results_ok:
            st.markdown('<div class="status-badge">● All Systems Operational</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="color:#F59E0B; font-size:0.85rem; font-weight:700;">⚠ Setup / Training Needed</div>', unsafe_allow_html=True)

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        st.markdown("<p style='font-size:0.75rem; text-transform:uppercase; letter-spacing:0.08em; color:#CBD5E1; font-weight:700; margin: 10px 0 6px 0;'>Platform Navigation</p>", unsafe_allow_html=True)


def render_sidebar_footer():
    """Render clean, compact disclaimer at the bottom of the sidebar."""
    with st.sidebar:
        st.markdown("<div style='margin-top: 2rem;'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div style="background: rgba(255,255,255,0.04); border: 1px solid #303750; border-radius: 8px; padding: 12px; margin-top: 1rem;">
            <p style="font-size: 0.8rem; color: #CBD5E1 !important; margin: 0; line-height: 1.45;">
                <strong style="color: #F8FAFC !important;">Academic Notice:</strong> Predictions & interpretations are synthetic heuristics for ML education and demonstration only.
            </p>
        </div>
        <p style="font-size: 0.78rem; color: #94A3B8 !important; text-align: center; margin-top: 12px;">
            AstroAI v1.0 • Advanced ML
        </p>
        """, unsafe_allow_html=True)
