"""Vexor-inspired dark coral/crimson fintech design system and animations."""

import base64
from pathlib import Path


def _load_smoke_data_uri(assets_dir: Path) -> str:
    """Return a base64 PNG data URI for the coral/crimson hero smoke backdrop."""
    smoke_path = assets_dir / "coral_smoke_bg.png"
    if not smoke_path.exists():
        return ""
    encoded = base64.b64encode(smoke_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def get_global_css(assets_dir: Path) -> str:
    """Build the global stylesheet with glassmorphism, animations, and reduced-motion rules."""
    smoke_uri = _load_smoke_data_uri(assets_dir)
    smoke_bg_css = (
        f'url("{smoke_uri}") center/cover no-repeat,' if smoke_uri else ""
    )

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {{
    --fg-bg: #050507;
    --fg-surface: rgba(14, 14, 19, 0.76);
    --fg-surface-strong: rgba(18, 18, 25, 0.92);
    --fg-border: rgba(255, 255, 255, 0.08);
    --fg-border-coral: rgba(255, 90, 95, 0.28);
    --fg-coral: #FF5A5F;
    --fg-crimson: #E11D48;
    --fg-rose: #FB7185;
    --fg-emerald: #10B981;
    --fg-amber: #F59E0B;
    --fg-text: #F8FAFC;
    --fg-muted: #A1A1AA;
    --fg-dim: #71717A;
}}

/* ---------- KEYFRAMES ---------- */
@keyframes fgHeroEnter {{
    0% {{
        opacity: 0;
        transform: translateY(18px) scale(0.988);
    }}
    100% {{
        opacity: 1;
        transform: translateY(0) scale(1);
    }}
}}

@keyframes fgHeadlineRise {{
    0% {{
        opacity: 0;
        transform: translateY(20px);
        filter: blur(4px);
    }}
    100% {{
        opacity: 1;
        transform: translateY(0);
        filter: blur(0);
    }}
}}

@keyframes fgSmokeDrift {{
    0% {{
        transform: scale(1.04) translate3d(-1.5%, -1%, 0) rotate(0deg);
        opacity: 0.82;
    }}
    50% {{
        transform: scale(1.12) translate3d(1.8%, -2.2%, 0) rotate(0.8deg);
        opacity: 0.95;
    }}
    100% {{
        transform: scale(1.08) translate3d(-0.8%, 1.5%, 0) rotate(-0.6deg);
        opacity: 0.86;
    }}
}}

@keyframes fgBorderSweep {{
    0% {{
        background-position: 0% 50%;
    }}
    50% {{
        background-position: 100% 50%;
    }}
    100% {{
        background-position: 0% 50%;
    }}
}}

@keyframes fgStaggerUp {{
    0% {{
        opacity: 0;
        transform: translateY(14px);
    }}
    100% {{
        opacity: 1;
        transform: translateY(0);
    }}
}}

@keyframes fgPulseScan {{
    0%, 100% {{
        opacity: 0.45;
        transform: scaleX(0.96);
    }}
    50% {{
        opacity: 1;
        transform: scaleX(1);
    }}
}}

/* ---------- BASE CANVAS ---------- */
html, body, .stApp {{
    background-color: var(--fg-bg) !important;
    background-image:
        radial-gradient(ellipse 80% 50% at 50% -10%, rgba(225, 29, 72, 0.10), transparent 65%),
        radial-gradient(ellipse 60% 40% at 90% 10%, rgba(255, 90, 95, 0.06), transparent 60%) !important;
    color: var(--fg-text) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] {{
    background: transparent !important;
}}

[data-testid="stHeader"] {{
    background: transparent !important;
    border-bottom: none !important;
    height: 2.25rem !important;
    min-height: 0 !important;
}}

[data-testid="stMainBlockContainer"],
.stMainBlockContainer,
section[data-testid="stMain"] .block-container {{
    max-width: 1320px !important;
    width: 100% !important;
    padding-top: 1.0rem !important;
    padding-left: 2.25rem !important;
    padding-right: 2.25rem !important;
    padding-bottom: 2.0rem !important;
}}

[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > style) {{
    display: none !important;
    margin: 0 !important;
    padding: 0 !important;
}}

[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #09090E 0%, #06060A 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
}}

[data-testid="stSidebarHeader"] {{
    height: 2.1rem !important;
    min-height: 0 !important;
    padding: 0.45rem 0.9rem 0 !important;
    margin-bottom: 0 !important;
}}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
    padding-top: 0.25rem !important;
}}

.fg-sidebar-brand {{
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.2rem 0.25rem 0.35rem 0.25rem;
}}

.fg-sidebar-sub {{
    font-size: 0.72rem;
    color: #A1A1AA;
    letter-spacing: 0.02em;
}}

[data-testid="stSidebarNav"] {{
    padding-top: 0.1rem !important;
    padding-bottom: 0.25rem !important;
}}

[data-testid="stSidebarNav"] ul,
[data-testid="stSidebarNavItems"] {{
    display: flex !important;
    flex-direction: column !important;
    gap: 0.22rem !important;
    padding-top: 0 !important;
    margin-top: 0 !important;
}}

[data-testid="stSidebarNavLink"] {{
    border-radius: 10px !important;
    padding: 0.52rem 0.75rem !important;
    border: 1px solid transparent !important;
    color: #CBD5E1 !important;
    transition: background 0.18s ease, border-color 0.18s ease, color 0.18s ease !important;
}}

[data-testid="stSidebarNavLink"] span,
[data-testid="stSidebarNavLink"] p {{
    color: inherit !important;
    font-size: 0.89rem !important;
    font-weight: 500 !important;
}}

[data-testid="stSidebarNavLink"]:hover {{
    background: rgba(255, 255, 255, 0.05) !important;
    border-color: rgba(255, 90, 95, 0.24) !important;
    color: #FFFFFF !important;
}}

[data-testid="stSidebarNavLink"][aria-current="page"] {{
    background: linear-gradient(90deg, rgba(255, 90, 95, 0.18) 0%, rgba(225, 29, 72, 0.10) 100%) !important;
    border: 1px solid rgba(255, 90, 95, 0.42) !important;
    border-left: 3px solid #FF5A5F !important;
    color: #FFFFFF !important;
}}

[data-testid="stSidebarNavLink"][aria-current="page"] span,
[data-testid="stSidebarNavLink"][aria-current="page"] p {{
    color: #FFFFFF !important;
    font-weight: 600 !important;
}}

.fg-sidebar-status {{
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 12px;
    padding: 0.75rem 0.85rem;
}}

.fg-sidebar-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #FF5A5F;
    margin-bottom: 0.2rem;
}}

.fg-sidebar-active {{
    font-size: 0.88rem;
    font-weight: 600;
    color: #FFFFFF;
    margin-bottom: 0.35rem;
}}

.fg-sidebar-meta {{
    font-size: 0.75rem;
    color: #A1A1AA;
    line-height: 1.45;
}}

/* Landing Page Focused Typography & Upload Meta */
.fg-landing-head {{
    padding: 0.5rem 0 1.15rem 0;
}}

.fg-landing-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #FF5A5F;
    margin-bottom: 0.45rem;
}}

.fg-landing-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(1.85rem, 3vw, 2.45rem);
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #FFFFFF;
    margin: 0 0 0.55rem 0;
    line-height: 1.14;
}}

.fg-landing-desc {{
    color: #B4B4BD;
    font-size: 0.98rem;
    line-height: 1.6;
    margin: 0;
    max-width: 660px;
}}

.fg-upload-meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem 1.4rem;
    margin: 0.75rem 0 1.1rem 0;
    font-size: 0.80rem;
    color: #A1A1AA;
}}

.fg-upload-meta span {{
    color: #E4E4E7;
    font-weight: 500;
}}

/* Hide built-in footer clutter */
footer {{
    visibility: hidden;
    height: 0;
}}

/* ---------- TYPOGRAPHY ---------- */
h1, h2, h3, h4 {{
    font-family: 'Space Grotesk', 'Inter', sans-serif !important;
    color: #FFFFFF !important;
    letter-spacing: -0.025em;
}}

p, label, span, li, .stMarkdown, [data-testid="stCaptionContainer"] {{
    color: var(--fg-muted);
}}

/* ---------- TOP NAVIGATION BAR ---------- */
.st-key-top_navbar {{
    background: rgba(12, 12, 17, 0.80);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 0.7rem 1rem;
    margin-top: 1.15rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
}}

.fg-brand-wrap {{
    display: flex;
    align-items: center;
    gap: 0.65rem;
    height: 40px;
}}

.fg-brand-icon {{
    width: 32px;
    height: 32px;
    border-radius: 9px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, rgba(255, 90, 95, 0.22), rgba(225, 29, 72, 0.14));
    border: 1px solid rgba(255, 90, 95, 0.40);
    color: #FF5A5F;
    flex-shrink: 0;
}}

.fg-brand-name {{
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 1.08rem;
    color: #FFFFFF;
    letter-spacing: -0.02em;
}}

/* Nav buttons inside top_navbar */
.st-key-top_navbar [data-testid="stHorizontalBlock"] {{
    gap: 0.45rem !important;
}}

.st-key-top_navbar .stButton button {{
    background: transparent !important;
    border: 1px solid transparent !important;
    color: #B4B4BD !important;
    border-radius: 10px !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    padding: 0.42rem 0.35rem !important;
    min-height: 36px !important;
    white-space: nowrap !important;
    position: relative;
    transition: color 0.2s ease, background 0.2s ease, border-color 0.2s ease, transform 0.2s ease !important;
    box-shadow: none !important;
}}

.st-key-top_navbar .stButton button p,
.st-key-top_navbar .stButton button span {{
    color: inherit !important;
    white-space: nowrap !important;
}}

.st-key-top_navbar .stButton button:hover {{
    color: #FFFFFF !important;
    background: rgba(255, 255, 255, 0.06) !important;
    border-color: rgba(255, 90, 95, 0.28) !important;
    transform: translateY(-1px);
}}

.st-key-top_navbar .stButton button[kind="primary"] {{
    background: linear-gradient(135deg, rgba(255, 90, 95, 0.22), rgba(225, 29, 72, 0.24)) !important;
    border: 1px solid rgba(255, 90, 95, 0.52) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 16px rgba(225, 29, 72, 0.20) !important;
}}

/* ---------- FRAMED HERO CARD (OBSIDIAN FINTECH SAAS) ---------- */
.st-key-hero_frame {{
    position: relative;
    overflow: hidden;
    border-radius: 22px;
    background: #07070A;
    border: 1px solid rgba(255, 90, 95, 0.24);
    padding: clamp(1.2rem, 2.0vw, 1.75rem) clamp(1.5rem, 3.2vw, 2.5rem);
    margin-bottom: 0.85rem;
    box-shadow:
        0 20px 56px rgba(0, 0, 0, 0.70),
        inset 0 1px 0 rgba(255, 255, 255, 0.08);
    animation: fgHeroEnter 0.65s cubic-bezier(0.16, 1, 0.3, 1) both;
}}

/* Subtle coral/crimson atmospheric glow layer */
.st-key-hero_frame::before {{
    content: "";
    position: absolute;
    inset: -14%;
    z-index: 0;
    background:
        radial-gradient(circle at 76% 48%, rgba(255, 90, 95, 0.30), transparent 46%),
        radial-gradient(circle at 38% 76%, rgba(225, 29, 72, 0.24), transparent 48%),
        {smoke_bg_css}
        radial-gradient(circle at 50% 50%, #12060A 0%, #050507 100%);
    filter: saturate(1.12) contrast(1.04);
    animation: fgSmokeDrift 24s ease-in-out infinite alternate;
    pointer-events: none;
}}

/* Dark readability gradient overlay */
.st-key-hero_frame::after {{
    content: "";
    position: absolute;
    inset: 0;
    z-index: 1;
    background:
        linear-gradient(115deg, rgba(5, 5, 7, 0.92) 0%, rgba(5, 5, 7, 0.72) 54%, rgba(12, 6, 9, 0.50) 100%),
        linear-gradient(180deg, rgba(5, 5, 7, 0.22) 0%, rgba(5, 5, 7, 0.78) 100%);
    pointer-events: none;
}}

.st-key-hero_frame > div {{
    position: relative;
    z-index: 2;
}}

.fg-hero-wordmark {{
    display: inline-block;
    font-family: 'Syne', 'Syne ExtraBold', 'Bahnschrift', 'Avenir Next', 'Montserrat', 'DIN Alternate', 'SF Pro Display', system-ui, -apple-system, sans-serif;
    font-size: clamp(2.35rem, 4.3vw, 3.35rem);
    font-weight: 800;
    line-height: 0.96;
    letter-spacing: -0.045em;
    text-transform: uppercase;
    margin: 0 0 0.5rem 0;
    background: linear-gradient(102deg, #FF5A5F 0%, #FB7185 48%, #EC4899 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}}

.fg-hero-pill,
.fg-hero-brand {{
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.26rem 0.75rem;
    border-radius: 999px;
    background: rgba(255, 90, 95, 0.10);
    border: 1px solid rgba(255, 90, 95, 0.30);
    color: #FDA4AF;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    margin-bottom: 0.75rem;
}}

.fg-hero-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #FF5A5F;
    box-shadow: 0 0 8px rgba(255, 90, 95, 0.7);
}}

.fg-hero-title {{
    font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, system-ui, sans-serif !important;
    font-size: clamp(1.65rem, 2.8vw, 2.25rem);
    font-weight: 700;
    line-height: 1.14;
    letter-spacing: -0.025em;
    color: #FAFAFA !important;
    margin: 0 0 0.35rem 0;
    max-width: 740px;
}}

.fg-hero-title span {{
    color: #FAFAFA;
}}

.fg-hero-tagline {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(1.02rem, 1.55vw, 1.22rem);
    font-weight: 500;
    letter-spacing: -0.01em;
    color: #F4F4F5;
    margin: 0 0 0.45rem 0;
    line-height: 1.35;
}}

.fg-hero-sub {{
    font-size: clamp(0.94rem, 1.3vw, 1.03rem);
    line-height: 1.56;
    color: #C8C8D2;
    max-width: 640px;
    margin: 0 0 0.85rem 0;
}}

.fg-hero-microcopy {{
    font-family: 'Inter', sans-serif;
    font-size: 0.82rem;
    font-weight: 500;
    color: #D4D4D8;
    letter-spacing: 0.01em;
    margin: 0.5rem 0 0.2rem 0;
}}

.fg-hero-note {{
    font-size: 0.76rem;
    line-height: 1.45;
    color: #9CA3AF;
    margin: 0;
}}

.fg-hero-meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem 1.4rem;
    margin-top: 0.7rem;
    padding-top: 0.6rem;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    font-size: 0.79rem;
    color: #A1A1AA;
}}

.fg-hero-meta span {{
    color: #E4E4E7;
    font-family: 'JetBrains Mono', monospace;
}}

/* Hero CTA button */
.st-key-hero_frame .stButton button[kind="primary"],
.st-key-hero_frame .stButton button[data-testid="stBaseButton-primary"] {{
    background: linear-gradient(135deg, #FF5A5F 0%, #D91A42 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    border-radius: 12px !important;
    padding: 0.72rem 1.7rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    white-space: nowrap !important;
    min-width: fit-content !important;
    box-shadow: 0 8px 24px rgba(225, 29, 72, 0.34) !important;
    transition: transform 0.22s ease, box-shadow 0.22s ease, filter 0.22s ease !important;
}}

.st-key-hero_frame .stButton button[kind="primary"] *,
.st-key-hero_frame .stButton button[data-testid="stBaseButton-primary"] * {{
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}}

.st-key-hero_frame .stButton button[kind="primary"]:hover,
.st-key-hero_frame .stButton button[data-testid="stBaseButton-primary"]:hover {{
    transform: translateY(-2px);
    box-shadow: 0 12px 30px rgba(255, 90, 95, 0.45) !important;
    filter: brightness(1.06);
}}

/* ---------- GLASSMORPHISM CARDS & METRICS ---------- */
.fg-glass-card {{
    position: relative;
    background: var(--fg-surface);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--fg-border);
    border-radius: 18px;
    padding: 1.35rem 1.45rem;
    margin-bottom: 1rem;
    transition: border-color 0.25s ease, transform 0.25s ease;
    animation: fgStaggerUp 0.55s cubic-bezier(0.16, 1, 0.3, 1) both;
}}

.fg-glass-card:hover {{
    border-color: rgba(255, 90, 95, 0.28);
}}

.fg-animated-border {{
    position: relative;
    background: rgba(12, 12, 17, 0.86);
    border-radius: 18px;
    padding: 1.35rem 1.45rem;
    border: 1px solid transparent;
    background-clip: padding-box;
    margin-bottom: 1rem;
}}

.fg-animated-border::before {{
    content: "";
    position: absolute;
    inset: -1px;
    z-index: -1;
    border-radius: 19px;
    background: linear-gradient(120deg, rgba(255, 90, 95, 0.45), rgba(255, 255, 255, 0.08), rgba(225, 29, 72, 0.45));
    background-size: 220% 220%;
    animation: fgBorderSweep 8s ease infinite;
}}

/* Native Streamlit Metric Cards */
[data-testid="stMetric"] {{
    background: var(--fg-surface) !important;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    padding: 1.15rem 1.25rem !important;
    border-radius: 16px !important;
    border: 1px solid var(--fg-border) !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    transition: transform 0.22s ease, border-color 0.22s ease !important;
    animation: fgStaggerUp 0.55s cubic-bezier(0.16, 1, 0.3, 1) both;
}}

[data-testid="stMetric"]:hover {{
    transform: translateY(-2px);
    border-color: rgba(255, 90, 95, 0.34) !important;
}}

[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] {{ animation-delay: 0.04s; }}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {{ animation-delay: 0.11s; }}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {{ animation-delay: 0.18s; }}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] {{ animation-delay: 0.25s; }}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {{
    color: #A1A1AA !important;
    font-size: 0.74rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.3 !important;
}}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {{
    font-family: 'JetBrains Mono', 'Space Grotesk', monospace !important;
    font-size: clamp(1.1rem, 1.55vw, 1.65rem) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
}}

/* Native Streamlit bordered containers styled as glassmorphic cards */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]),
.fg-card-panel {{
    background: var(--fg-surface) !important;
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 18px !important;
    padding: 1.25rem 1.35rem !important;
    transition: border-color 0.25s ease;
}}

[data-testid="stVerticalBlockBorderWrapper"]:hover {{
    border-color: rgba(255, 90, 95, 0.28) !important;
}}

/* Section headers */
.fg-section-head {{
    margin: 0.15rem 0 0.75rem 0;
    animation: fgHeadlineRise 0.5s ease both;
}}

.fg-section-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #FF5A5F;
    margin-bottom: 0.25rem;
}}

.fg-section-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(1.5rem, 2.6vw, 2.05rem);
    font-weight: 700;
    color: #FFFFFF;
    margin: 0;
}}

.fg-section-desc {{
    color: #A1A1AA;
    font-size: 0.94rem;
    margin-top: 0.25rem;
}}

/* ---------- WIDGETS & BUTTONS ---------- */
.stButton button,
.stDownloadButton button {{
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease, background 0.2s ease !important;
}}

.stButton button[kind="primary"],
.stButton button[data-testid="stBaseButton-primary"],
.stDownloadButton button {{
    background: linear-gradient(135deg, #FF5A5F 0%, #D91A42 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.20) !important;
    box-shadow: 0 6px 18px rgba(225, 29, 72, 0.28) !important;
}}

.stButton button[kind="primary"] *,
.stButton button[data-testid="stBaseButton-primary"] *,
.stDownloadButton button * {{
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
}}

.stButton button[kind="primary"]:hover,
.stDownloadButton button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 10px 24px rgba(255, 90, 95, 0.36) !important;
}}

.stButton button[kind="secondary"] {{
    background: rgba(20, 20, 27, 0.88) !important;
    color: #F4F4F5 !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
}}

.stButton button[kind="secondary"] * {{
    color: inherit !important;
}}

.stButton button[kind="secondary"]:hover {{
    border-color: rgba(255, 90, 95, 0.42) !important;
    color: #FFFFFF !important;
    transform: translateY(-1px);
}}

/* File uploader */
[data-testid="stFileUploader"] {{
    background: rgba(14, 14, 20, 0.80) !important;
    border: 1px dashed rgba(255, 90, 95, 0.42) !important;
    border-radius: 16px !important;
    padding: 1rem !important;
    transition: border-color 0.25s ease, background 0.25s ease;
}}

[data-testid="stFileUploader"]:hover {{
    border-color: rgba(255, 90, 95, 0.72) !important;
    background: rgba(20, 14, 18, 0.85) !important;
}}

/* Inputs & Selects */
.stTextInput input,
.stNumberInput input {{
    background: rgba(20, 20, 28, 0.95) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
}}

.stTextInput input::placeholder {{
    color: #71717A !important;
    opacity: 1 !important;
}}

.stSelectbox div[data-baseweb="select"] > div {{
    background: rgba(20, 20, 28, 0.95) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
}}

.stSelectbox div[data-baseweb="select"] span,
.stSelectbox div[data-baseweb="select"] div,
.stSelectbox div[data-baseweb="select"] svg {{
    color: #F4F4F5 !important;
    fill: #F4F4F5 !important;
}}

.stTextInput input:focus {{
    border-color: #FF5A5F !important;
    box-shadow: 0 0 0 1px rgba(255, 90, 95, 0.35) !important;
}}

/* Dataframes */
[data-testid="stDataFrame"] {{
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 14px !important;
    overflow: hidden;
}}

hr {{
    border-color: rgba(255, 255, 255, 0.08) !important;
}}

/* Loading scan banner */
.fg-loading-banner {{
    background: rgba(18, 12, 16, 0.88);
    border: 1px solid rgba(255, 90, 95, 0.35);
    border-radius: 14px;
    padding: 1rem 1.25rem;
    margin: 0.75rem 0;
}}

.fg-loading-bar {{
    height: 4px;
    width: 100%;
    border-radius: 999px;
    margin-top: 0.65rem;
    background: linear-gradient(90deg, #E11D48, #FF5A5F, #FDA4AF);
    animation: fgPulseScan 1.3s ease-in-out infinite;
}}

/* Badges for transaction detail card */
.fg-badge-fraud {{
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    background: rgba(225, 29, 72, 0.18);
    border: 1px solid rgba(255, 90, 95, 0.48);
    color: #FDA4AF;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
}}

.fg-badge-normal {{
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(16, 185, 129, 0.42);
    color: #6EE7B7;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
}}

/* ---------- MINIMAL FOOTER ---------- */
.st-key-fg_footer {{
    margin-top: 2.5rem;
    padding-top: 1.15rem;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
}}

.fg-footer-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem 1.25rem;
}}

.fg-footer-brand {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.95rem;
    font-weight: 700;
    color: #FFFFFF;
}}

.fg-footer-tagline {{
    font-size: 0.82rem;
    color: #A1A1AA;
}}

.fg-footer-copy {{
    font-size: 0.76rem;
    color: #71717A;
}}

/* ---------- REDUCED MOTION ACCESSIBILITY ---------- */
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 0.001ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.001ms !important;
    }}
    .hero-video-bg,
    .hero-smoke-animated,
    .st-key-hero_frame::before {{
        display: none !important;
        animation: none !important;
    }}
    .st-key-hero_frame {{
        background: linear-gradient(135deg, #0D090B 0%, #050507 100%) !important;
    }}
}}

/* ---------- RESPONSIVE BREAKPOINTS ---------- */
@media (max-width: 1024px) {{
    [data-testid="stMainBlockContainer"],
    .stMainBlockContainer,
    section[data-testid="stMain"] .block-container {{
        padding-top: 2.35rem !important;
        padding-left: 1.1rem !important;
        padding-right: 1.1rem !important;
    }}
    .st-key-hero_frame {{
        border-radius: 20px;
    }}
}}

@media (max-width: 768px) {{
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {{
        overflow-x: hidden !important;
    }}
    [data-testid="stHorizontalBlock"] {{
        flex-direction: column !important;
        gap: 0.75rem !important;
    }}
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 0 !important;
    }}
}}

@media (max-width: 640px) {{
    [data-testid="stMainBlockContainer"],
    .stMainBlockContainer,
    section[data-testid="stMain"] .block-container {{
        padding-top: 2.35rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
    }}
    .st-key-top_navbar {{
        padding: 0.6rem 0.65rem;
    }}
    .st-key-hero_frame {{
        border-radius: 18px;
        padding: 1.25rem 1.05rem;
    }}
}}
</style>
"""
