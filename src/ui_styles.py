import streamlit as st
import streamlit.components.v1 as components


def inject_atelier_css():
    """Inject clean obsidian-black, dark-espresso brown, and crimson-red editorial CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        :root {
            --bg-canvas: #090707;
            --bg-espresso: #16100E;
            --bg-glass: rgba(22, 16, 14, 0.78);
            --border-subtle: rgba(181, 163, 155, 0.14);
            --border-red: rgba(220, 38, 38, 0.35);
            --red: #EF4444;
            --crimson: #DC2626;
            --deep-red: #991B1B;
            --bronze: #C2886D;
            --text-primary: #F5EFEA;
            --text-muted: #A8958D;
            --mx: 50%;
            --my: 15%;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif;
            color: var(--text-primary);
        }

        .stApp {
            background-color: var(--bg-canvas);
            background-image:
                radial-gradient(620px circle at var(--mx) var(--my), rgba(220, 38, 38, 0.11), transparent 58%),
                radial-gradient(ellipse 75% 45% at 12% 0%, rgba(92, 42, 30, 0.24), transparent 55%),
                radial-gradient(ellipse 65% 45% at 90% 8%, rgba(153, 27, 27, 0.16), transparent 55%),
                linear-gradient(rgba(181, 163, 155, 0.025) 1px, transparent 1px),
                linear-gradient(90deg, rgba(181, 163, 155, 0.025) 1px, transparent 1px);
            background-size: 100% 100%, 100% 100%, 100% 100%, 48px 48px, 48px 48px;
        }

        #MainMenu, footer { visibility: hidden; }
        header[data-testid="stHeader"] {
            background: rgba(9, 7, 7, 0.65);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid rgba(181, 163, 155, 0.08);
        }

        .block-container {
            padding-top: 1.9rem !important;
            padding-bottom: 3rem !important;
            max-width: 1360px !important;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #120C0B 0%, #090707 100%);
            border-right: 1px solid rgba(220, 38, 38, 0.16);
        }

        h1, h2, h3, h4 {
            font-family: 'Space Grotesk', sans-serif !important;
            letter-spacing: -0.02em;
            color: var(--text-primary);
        }

        @keyframes atelierRise {
            from { opacity: 0; transform: translateY(10px); }
            to   { opacity: 1; transform: translateY(0); }
        }

        /* Horizontal Editorial Navigation Pills */
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            background: rgba(20, 14, 13, 0.85);
            padding: 7px;
            border-radius: 14px;
            border: 1px solid rgba(181, 163, 155, 0.14);
            backdrop-filter: blur(14px);
            margin-bottom: 1.15rem;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label {
            background: rgba(14, 10, 9, 0.72);
            border: 1px solid rgba(181, 163, 155, 0.12);
            border-radius: 9px;
            padding: 7px 15px !important;
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.2s ease, background 0.2s ease, box-shadow 0.2s ease;
            cursor: pointer;
            margin: 0 !important;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
            border-color: rgba(239, 68, 68, 0.55);
            transform: translateY(-1px);
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-checked="true"],
        div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(135deg, rgba(153, 27, 27, 0.45), rgba(68, 28, 22, 0.65)) !important;
            border-color: rgba(239, 68, 68, 0.80) !important;
            box-shadow: 0 4px 16px rgba(220, 38, 38, 0.20);
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }
        div[data-testid="stRadio"] > div[role="radiogroup"] > label p {
            font-family: 'Space Grotesk', sans-serif !important;
            font-size: 0.86rem !important;
            font-weight: 600 !important;
            color: #F5EFEA !important;
        }

        /* KPI Cards */
        .kpi-card {
            position: relative;
            background: linear-gradient(145deg, rgba(24, 17, 15, 0.86), rgba(14, 10, 9, 0.90));
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 15px 17px;
            backdrop-filter: blur(12px);
            transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.25s ease;
            animation: atelierRise 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
            height: 100%;
            transform-style: preserve-3d;
        }
        .kpi-card:hover {
            transform: translateY(-3px);
            border-color: rgba(239, 68, 68, 0.52);
            box-shadow: 0 12px 26px rgba(0, 0, 0, 0.45), 0 0 18px rgba(220, 38, 38, 0.12);
        }
        .kpi-accent {
            position: absolute;
            top: 0; left: 16px; right: 16px; height: 2px;
            border-radius: 2px;
        }
        .kpi-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.71rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--text-muted);
            font-weight: 600;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.52rem;
            font-weight: 700;
            color: #F5EFEA;
            line-height: 1.2;
        }
        .kpi-delta {
            display: inline-block;
            margin-top: 7px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 2px 8px;
            border-radius: 999px;
        }

        /* Clean Espresso Glass Panels */
        .glass-panel {
            background: linear-gradient(145deg, rgba(24, 17, 15, 0.84), rgba(13, 9, 9, 0.88));
            border: 1px solid var(--border-subtle);
            border-radius: 15px;
            padding: 17px 19px;
            backdrop-filter: blur(12px);
            margin-bottom: 14px;
            animation: atelierRise 0.48s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.25s ease;
        }
        .glass-panel:hover {
            border-color: rgba(220, 38, 38, 0.38);
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.38);
        }

        .section-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.71rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #EF4444;
            margin-bottom: 3px;
        }
        .section-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.42rem;
            font-weight: 700;
            color: #F5EFEA;
            margin-bottom: 4px;
        }
        .section-desc {
            color: var(--text-muted);
            font-size: 0.89rem;
            margin-bottom: 14px;
            line-height: 1.5;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(20, 14, 13, 0.75);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid rgba(181, 163, 155, 0.14);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 6px 14px;
            color: #A8958D;
            font-weight: 600;
            transition: all 0.18s ease;
        }
        .stTabs [aria-selected="true"] {
            background: rgba(185, 28, 28, 0.28) !important;
            color: #F5EFEA !important;
            border-bottom: 2px solid #EF4444 !important;
        }

        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, rgba(153, 27, 27, 0.35), rgba(38, 22, 18, 0.85));
            border: 1px solid rgba(220, 38, 38, 0.42);
            color: #F5EFEA;
            border-radius: 9px;
            font-weight: 600;
            transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.2s ease, box-shadow 0.2s ease;
        }
        .stButton > button:hover {
            border-color: #EF4444;
            box-shadow: 0 0 18px rgba(220, 38, 38, 0.24);
            transform: translateY(-1px);
            color: #FFFFFF;
        }

        /* QA Highlight */
        .qa-highlight {
            background: linear-gradient(90deg, rgba(220, 38, 38, 0.32), rgba(194, 136, 109, 0.28));
            border-bottom: 2px solid #EF4444;
            color: #F5EFEA;
            padding: 1px 6px;
            border-radius: 4px;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_mouse_motion_fx():
    """Attach smooth mouse-tracking spotlight and 3D tilt hover physics to the parent viewport."""
    components.html(
        """
        <script>
        (function() {
          try {
            const doc = window.parent.document;
            if (doc.__atelierMotionBound) return;
            doc.__atelierMotionBound = true;

            let targetX = 50, targetY = 15, curX = 50, curY = 15;
            doc.addEventListener("mousemove", function(e) {
              targetX = (e.clientX / window.parent.innerWidth) * 100;
              targetY = (e.clientY / window.parent.innerHeight) * 100;
              const card = e.target && e.target.closest ? e.target.closest(".kpi-card, .glass-panel") : null;
              if (card) {
                const r = card.getBoundingClientRect();
                const rx = ((0.5 - (e.clientY - r.top) / r.height) * 4).toFixed(2);
                const ry = (((e.clientX - r.left) / r.width - 0.5) * 4).toFixed(2);
                card.style.transform = `perspective(900px) rotateX(${rx}deg) rotateY(${ry}deg) translateY(-2px)`;
              }
            }, { passive: true });

            doc.addEventListener("mouseout", function(e) {
              const card = e.target && e.target.closest ? e.target.closest(".kpi-card, .glass-panel") : null;
              if (card) card.style.transform = "";
            }, { passive: true });

            function step() {
              curX += (targetX - curX) * 0.08;
              curY += (targetY - curY) * 0.08;
              doc.documentElement.style.setProperty("--mx", curX.toFixed(2) + "%");
              doc.documentElement.style.setProperty("--my", curY.toFixed(2) + "%");
              window.parent.requestAnimationFrame(step);
            }
            window.parent.requestAnimationFrame(step);
          } catch (err) {}
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def render_kpi_card(
    label: str,
    value: str,
    delta: str,
    accent: str = "#EF4444",
    delta_bg: str = "rgba(220, 38, 38, 0.16)",
    delta_fg: str = "#FCA5A5",
):
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-accent" style="background: linear-gradient(90deg, {accent}, transparent);"></div>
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
        <div style="margin: 6px 0 12px 0;">
          <div class="section-kicker">{kicker}</div>
          <div class="section-title">{title}</div>
          <div class="section-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_architecture_ribbon(nodes):
    """Render a clean horizontal architecture pipeline strip."""
    cards = []
    for i, (name, detail, color) in enumerate(nodes):
        cards.append(
            f'<div style="flex:1; min-width:120px; background:rgba(16,11,10,0.85); '
            f'border:1px solid {color}44; border-top:2px solid {color}; border-radius:10px; '
            f'padding:10px 12px; text-align:center;">'
            f'<div style="font-family:\'JetBrains Mono\',monospace; font-size:0.78rem; font-weight:700; color:{color};">{name}</div>'
            f'<div style="font-size:0.72rem; color:#A8958D; margin-top:3px;">{detail}</div>'
            f'</div>'
        )
        if i < len(nodes) - 1:
            cards.append('<div style="color:#78655E; font-size:1.05rem; font-weight:700;">&#8594;</div>')
    html = (
        '<div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; '
        'background:rgba(16,11,10,0.65); border:1px solid rgba(181,163,155,0.14); '
        'border-radius:14px; padding:12px 14px; margin-bottom:14px;">'
        + "".join(cards)
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)
