import streamlit as st


def inject_atelier_css():
    """Inject classic white, soft cream-blue, and Oxford navy editorial CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Libre+Baskerville:ital,wght@0,400;0,700;1,400&display=swap');

        :root {
            --bg-white: #FFFFFF;
            --bg-cream: #FAF8F4;
            --bg-tint: #F4F7FB;
            --ink-navy: #13263E;
            --ink-royal: #1E3A5F;
            --cobalt: #2B5B9E;
            --slate-blue: #5A718B;
            --mist-blue: #E8EFF7;
            --rule-blue: rgba(30, 58, 95, 0.13);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
            color: var(--ink-navy);
        }

        .stApp {
            background-color: var(--bg-white);
        }

        #MainMenu, footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(8px);
            border-bottom: 1px solid var(--rule-blue);
        }

        .block-container {
            padding-top: 2.0rem !important;
            padding-bottom: 4rem !important;
            padding-left: 2.6rem !important;
            padding-right: 2.6rem !important;
            max-width: 1360px !important;
        }

        /* Classic Alabaster-Cream Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #F7F8FA;
            border-right: 1px solid var(--rule-blue);
        }
        section[data-testid="stSidebar"] * {
            color: var(--ink-navy);
        }

        /* Classic Typographic Hierarchy */
        h1, h2 {
            font-family: 'Libre Baskerville', Georgia, serif !important;
            letter-spacing: -0.015em;
            color: var(--ink-navy);
        }
        h3, h4 {
            font-family: 'Inter', sans-serif !important;
            font-weight: 600 !important;
            color: var(--ink-royal);
        }

        @keyframes classicFadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to   { opacity: 1; transform: translateY(0); }
        }

        /* Classic Editorial Underline Tab Navigation */
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
            background: transparent;
            padding: 0;
            border-bottom: 1px solid rgba(30, 58, 95, 0.16);
            margin-top: 0.4rem;
            margin-bottom: 1.8rem;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label {
            background: transparent;
            border: none;
            border-bottom: 2.5px solid transparent;
            border-radius: 6px 6px 0 0;
            padding: 10px 18px !important;
            transition: background 0.18s ease, border-color 0.18s ease, color 0.18s ease;
            cursor: pointer;
            margin: 0 0 -1px 0 !important;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
            background: #F4F7FB;
            border-bottom-color: rgba(43, 91, 158, 0.45);
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-checked="true"],
        div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
            background: #EEF3F9 !important;
            border-bottom: 2.5px solid #1E3A5F !important;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label p {
            font-family: 'Inter', sans-serif !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            color: #5A718B !important;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-checked="true"] p,
        div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {
            color: #13263E !important;
            font-weight: 700 !important;
        }

        /* Clean Classic Paper Cards on White Canvas */
        .kpi-card {
            position: relative;
            background: #FAF9F6;
            border: 1px solid rgba(30, 58, 95, 0.13);
            border-top: 3px solid #2B5B9E;
            border-radius: 8px;
            padding: 18px 20px;
            box-shadow: 0 2px 10px rgba(19, 38, 62, 0.035);
            transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
            animation: classicFadeIn 0.35s ease both;
            height: 100%;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            background: #FFFFFF;
            border-color: rgba(43, 91, 158, 0.42);
            box-shadow: 0 8px 22px rgba(19, 38, 62, 0.07);
        }
        .kpi-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.69rem;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: var(--slate-blue);
            font-weight: 600;
            margin-bottom: 8px;
        }
        .kpi-value {
            font-family: 'Libre Baskerville', Georgia, serif;
            font-size: 1.56rem;
            font-weight: 700;
            color: var(--ink-navy);
            line-height: 1.2;
        }
        .kpi-delta {
            display: inline-block;
            margin-top: 9px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.71rem;
            font-weight: 600;
            padding: 3px 9px;
            border-radius: 4px;
        }

        .classic-card {
            background: #FAF9F6;
            border: 1px solid rgba(30, 58, 95, 0.13);
            border-radius: 8px;
            padding: 20px 22px;
            margin-bottom: 18px;
            box-shadow: 0 2px 10px rgba(19, 38, 62, 0.03);
            animation: classicFadeIn 0.38s ease both;
            transition: background 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }
        .classic-card:hover {
            background: #FFFFFF;
            border-color: rgba(43, 91, 158, 0.38);
            box-shadow: 0 8px 20px rgba(19, 38, 62, 0.06);
        }

        .section-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: var(--cobalt);
            font-weight: 600;
            margin-bottom: 5px;
        }
        .section-title {
            font-family: 'Libre Baskerville', Georgia, serif;
            font-size: 1.52rem;
            font-weight: 700;
            color: var(--ink-navy);
            margin-bottom: 6px;
            line-height: 1.25;
        }
        .section-desc {
            color: var(--slate-blue);
            font-size: 0.92rem;
            margin-bottom: 0;
            line-height: 1.6;
            max-width: 840px;
        }

        /* Secondary Sub-Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background: #F4F6FA;
            padding: 5px;
            border-radius: 8px;
            border: 1px solid rgba(30, 58, 95, 0.11);
            margin-bottom: 14px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 6px;
            padding: 7px 15px;
            color: #5A718B;
            font-weight: 600;
            transition: all 0.18s ease;
        }
        .stTabs [aria-selected="true"] {
            background: #FFFFFF !important;
            color: #13263E !important;
            box-shadow: 0 2px 6px rgba(19, 38, 62, 0.08);
        }

        /* Classic Buttons */
        .stButton > button {
            background: #FAF9F6;
            border: 1px solid rgba(30, 58, 95, 0.22);
            color: #13263E;
            border-radius: 6px;
            font-weight: 600;
            padding: 0.45rem 0.9rem;
            transition: all 0.18s ease;
        }
        .stButton > button:hover {
            background: #1E3A5F;
            border-color: #1E3A5F;
            color: #FFFFFF;
            transform: translateY(-1px);
        }

        /* Chart Container */
        div[data-testid="stPlotlyChart"] {
            background: #FFFFFF;
            border: 1px solid rgba(30, 58, 95, 0.13);
            border-radius: 8px;
            padding: 12px 14px 6px 14px;
            box-shadow: 0 2px 10px rgba(19, 38, 62, 0.03);
            margin-bottom: 14px;
        }

        /* QA Highlight */
        .qa-highlight {
            background: #E8EFF7;
            border-bottom: 2px solid #2B5B9E;
            color: #13263E;
            padding: 2px 6px;
            border-radius: 3px;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str,
    accent: str = "#2B5B9E",
    delta_bg: str = "#E8EFF7",
    delta_fg: str = "#1E3A5F",
):
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent};">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
          <span class="kpi-delta" style="background:{delta_bg}; color:{delta_fg};">{delta}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(kicker: str, title: str, desc: str):
    st.markdown(
        f"""
        <div style="margin: 10px 0 20px 0; padding-bottom: 14px; border-bottom: 1px solid rgba(30, 58, 95, 0.14);">
          <div class="section-kicker">{kicker}</div>
          <div class="section-title">{title}</div>
          <div class="section-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_architecture_ribbon(nodes):
    """Render a classic horizontal architecture diagram on white canvas."""
    cards = []
    for i, (name, detail, color) in enumerate(nodes):
        cards.append(
            f'<div style="flex:1; min-width:125px; background:#FAF9F6; '
            f'border:1px solid rgba(30,58,95,0.13); border-top:3px solid {color}; border-radius:6px; '
            f'padding:11px 13px; text-align:center;">'
            f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.78rem; font-weight:700; color:#13263E;">{name}</div>'
            f'<div style="font-size:0.74rem; color:#5A718B; margin-top:4px;">{detail}</div>'
            f'</div>'
        )
        if i < len(nodes) - 1:
            cards.append('<div style="color:#2B5B9E; font-size:1.05rem; font-weight:700;">&#8594;</div>')
    html = (
        '<div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap; '
        'background:#FFFFFF; border:1px solid rgba(30,58,95,0.13); '
        'border-radius:8px; padding:14px 16px; margin-bottom:20px; box-shadow:0 2px 8px rgba(19,38,62,0.03);">'
        + "".join(cards)
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)
