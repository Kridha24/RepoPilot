"""Design tokens, icons, inline brand SVG, and scoped light/dark theme styling."""

from __future__ import annotations

import html
from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True, slots=True)
class ThemePalette:
    """Semantic design tokens inspired by Linear, Vercel, and GitHub."""

    accent: str
    accent_hover: str
    ink: str
    muted: str
    border: str
    wash: str
    soft: str
    card: str
    canvas: str
    mesh: str
    green: str
    mint: str
    amber: str
    amber_soft: str
    red: str
    red_soft: str


LIGHT_PALETTE = ThemePalette(
    accent="#6245DD",
    accent_hover="#5031BD",
    ink="#191C2B",
    muted="#666D80",
    border="#E3E5EC",
    wash="#F7F8FC",
    soft="#EEEBFF",
    card="#FFFFFF",
    canvas="#FAFBFE",
    mesh="#DCDFE9",
    green="#147958",
    mint="#E6F7EF",
    amber="#B86119",
    amber_soft="#FFF1E0",
    red="#B42318",
    red_soft="#FEE4E2",
)

DARK_PALETTE = ThemePalette(
    accent="#B9ADFF",
    accent_hover="#9B8AFA",
    ink="#F0F1FB",
    muted="#AFB7CF",
    border="#35384A",
    wash="#151722",
    soft="#352C59",
    card="#1D202F",
    canvas="#171A28",
    mesh="#34394B",
    green="#6CE4BB",
    mint="#193933",
    amber="#F5B87A",
    amber_soft="#3A2918",
    red="#FDA29B",
    red_soft="#3D1D1E",
)


def get_palette(theme_mode: str) -> ThemePalette:
    """Return active color palette for `'light'` or `'dark'` mode."""
    return DARK_PALETTE if theme_mode == "dark" else LIGHT_PALETTE


def brand_logo_svg() -> str:
    """Return the compact geometric violet RepoPilot brand mark."""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 36 36" '
        'aria-hidden="true">'
        '<rect width="36" height="36" rx="10" fill="#6245DD"/>'
        '<path d="M5 17 30 6 20 31l-4-10 8-9-11 7z" fill="#FFFFFF"/>'
        '<path d="m13 21 2 2-5 5z" fill="#DFD8FF"/>'
        "</svg>"
    )


def apply_theme_css(theme_mode: str) -> None:
    """Inject project-scoped CSS tokens for light or dark developer workspace styling."""
    p = get_palette(theme_mode)
    btn_fg = "#FFFFFF"
    primary_bg = "#6245DD"
    primary_hover = "#5031BD"

    css = f"""
    <style>
      :root {{
        --rp-accent: {p.accent};
        --rp-ink: {p.ink};
        --rp-mut: {p.muted};
        --rp-line: {p.border};
        --rp-wash: {p.wash};
        --rp-soft: {p.soft};
        --rp-card: {p.card};
        --rp-canvas: {p.canvas};
        --rp-mesh: {p.mesh};
        --rp-green: {p.green};
        --rp-mint: {p.mint};
        --rp-amber: {p.amber};
        --rp-amber-soft: {p.amber_soft};
        --rp-red: {p.red};
        --rp-red-soft: {p.red_soft};
      }}
      .stApp {{
        background-color: var(--rp-card);
        color: var(--rp-ink);
        overflow-x: hidden;
      }}
      section[data-testid="stSidebar"] {{
        background-color: var(--rp-wash);
        border-right: 1px solid var(--rp-line);
      }}
      section[data-testid="stSidebar"] * {{
        color: var(--rp-ink);
      }}
      .block-container {{
        max-width: 1320px;
        padding-top: 2.8rem;
        padding-bottom: 2.5rem;
      }}
      .rp-brand {{
        display: flex;
        align-items: center;
        gap: 10px;
        font-weight: 700;
        font-size: 20px;
        letter-spacing: -0.6px;
        color: var(--rp-ink);
        padding: 4px 2px 12px 2px;
      }}
      .rp-nav-cap {{
        margin: 14px 2px 6px 2px;
        font-size: 11px;
        font-weight: 650;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: var(--rp-mut);
      }}
      .rp-topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        padding-bottom: 14px;
        margin-bottom: 18px;
        border-bottom: 1px solid var(--rp-line);
      }}
      .rp-breadcrumb {{
        font-size: 13px;
        color: var(--rp-mut);
      }}
      .rp-breadcrumb b {{
        color: var(--rp-ink);
      }}
      .rp-hero-title {{
        font-size: 28px;
        font-weight: 700;
        letter-spacing: -0.8px;
        line-height: 1.25;
        color: var(--rp-ink);
        margin: 0;
        overflow-wrap: anywhere;
      }}
      .rp-hero-owner {{
        color: var(--rp-mut);
        font-weight: 450;
      }}
      .rp-meta-row {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 8px;
        font-size: 13px;
        color: var(--rp-mut);
      }}
      .rp-badge {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 10px;
        border-radius: 999px;
        border: 1px solid var(--rp-line);
        background: var(--rp-wash);
        color: var(--rp-mut);
        font-size: 12px;
        font-weight: 550;
      }}
      .rp-badge-ok {{
        background: var(--rp-mint);
        color: var(--rp-green);
        border-color: transparent;
      }}
      .rp-badge-warn {{
        background: var(--rp-amber-soft);
        color: var(--rp-amber);
        border-color: transparent;
      }}
      .rp-badge-err {{
        background: var(--rp-red-soft);
        color: var(--rp-red);
        border-color: transparent;
      }}
      .rp-badge-soft {{
        background: var(--rp-soft);
        color: var(--rp-accent);
        border-color: transparent;
      }}
      .rp-statbar {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        border: 1px solid var(--rp-line);
        border-radius: 13px;
        background: var(--rp-card);
        margin: 16px 0 20px 0;
        overflow: hidden;
      }}
      .rp-stat {{
        padding: 16px 18px;
        border-right: 1px solid var(--rp-line);
      }}
      .rp-stat:last-child {{
        border-right: none;
      }}
      .rp-stat-label {{
        font-size: 12px;
        color: var(--rp-mut);
      }}
      .rp-stat-val {{
        font-size: 22px;
        font-weight: 700;
        letter-spacing: -0.5px;
        color: var(--rp-ink);
        margin-top: 3px;
      }}
      .rp-diagram-scroll {{
        border: 1px solid var(--rp-line);
        border-radius: 13px;
        background: radial-gradient(var(--rp-mesh) 1px, transparent 1.3px) 0 0 / 16px 16px,
          var(--rp-canvas);
        padding: 14px;
        overflow-x: auto;
      }}
      .rp-citation {{
        display: inline-block;
        padding: 3px 9px;
        margin: 4px 6px 0 0;
        border-radius: 6px;
        background: var(--rp-soft);
        color: var(--rp-accent);
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 12px;
      }}
      .stButton > button[kind="primary"] {{
        background-color: {primary_bg};
        border-color: {primary_bg};
        color: {btn_fg};
        border-radius: 8px;
      }}
      .stButton > button[kind="primary"]:hover {{
        background-color: {primary_hover};
        border-color: {primary_hover};
      }}
      @media (max-width: 740px) {{
        .rp-statbar {{
          grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
        .rp-stat:nth-child(2) {{
          border-right: none;
        }}
        .rp-stat:nth-child(1), .rp-stat:nth-child(2) {{
          border-bottom: 1px solid var(--rp-line);
        }}
        .rp-hero-title {{
          font-size: 22px;
        }}
      }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def status_badge_html(label: str, *, tone: str = "neutral") -> str:
    """Render an accessible status pill (`ok`, `warn`, `err`, `soft`, or `neutral`)."""
    cls = {
        "ok": "rp-badge rp-badge-ok",
        "warn": "rp-badge rp-badge-warn",
        "err": "rp-badge rp-badge-err",
        "soft": "rp-badge rp-badge-soft",
    }.get(tone, "rp-badge")
    return f'<span class="{cls}">{html.escape(label)}</span>'
