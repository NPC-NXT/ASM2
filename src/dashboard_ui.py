"""Verity V14-inspired luxury coral & obsidian UI kit with smooth motion for HOSE Analytics."""
from __future__ import annotations

from html import escape
import re
from typing import Any, Sequence
import streamlit as st


SELVO_COLORS = {
    "canvas": "#F4F5F8",
    "surface": "#FFFFFF",
    "ink": "#14151A",
    "ink_soft": "#27272A",
    "muted": "#64748B",
    "subtle": "#94A3B8",
    "border": "#E8EAF0",
    "border_strong": "#D5D9E4",
    "coral": "#F15A29",
    "coral_deep": "#D83B18",
    "coral_soft": "#FFF1EC",
    "coral_border": "#FFD4C6",
    "mint_bg": "#ECFDF5",
    "mint_bg_soft": "#F0FDF4",
    "mint_border": "#A7F3D0",
    "mint_accent": "#10B981",
    "mint_ink": "#047857",
    "mint_bar": "#6EE7B7",
    "indigo": "#4F46E5",
    "indigo_soft": "#EEF2FF",
    "rose_bg": "#FEF2F2",
    "rose_ink": "#DC2626",
    "amber_bg": "#FFFBEB",
    "amber_ink": "#D97706",
    "neutral_bar": "#E2E8F0",
}

SELVO_CHART_PALETTE = [
    "#F15A29",
    "#18181B",
    "#10B981",
    "#6366F1",
    "#F59E0B",
    "#EC4899",
    "#64748B",
]

# (material_icon_name, chip_bg, chip_color)
_KPI_ICON_META: dict[str, tuple[str, str, str]] = {
    "layers": ("layers", "#EEF2FF", "#4F46E5"),
    "database": ("database", "#FFF1EC", "#F15A29"),
    "trending": ("trending_up", "#ECFDF5", "#059669"),
    "calendar": ("calendar_today", "#FFFBEB", "#D97706"),
    "shield": ("verified_user", "#ECFDF5", "#059669"),
    "wallet": ("account_balance_wallet", "#FFF1EC", "#F15A29"),
    "activity": ("show_chart", "#F5F3FF", "#7C3AED"),
    "sparkles": ("auto_awesome", "#FFF1EC", "#F15A29"),
}

_COUNTUP_PATTERN = re.compile(r"^([+\-$₫]*\s*)(\d[\d,]*\.?\d*)(.*)$")


def _extract_countup_attrs(value_str: str) -> str:
    """Return data-countup attributes preserving exact spacing via template placeholder."""
    s = value_str.strip()
    if "/" in s or ":" in s or "–" in s or "→" in s:
        return ""
    if s.count("-") > 1:
        return ""
    m = _COUNTUP_PATTERN.match(s)
    if not m:
        return ""
    prefix, num_raw, suffix = m.group(1), m.group(2), m.group(3)
    if suffix and suffix[0] in "/-:":
        return ""
    try:
        target = float(num_raw.replace(",", ""))
    except ValueError:
        return ""
    decimals = len(num_raw.split(".")[1]) if "." in num_raw else 0
    has_comma = "1" if "," in num_raw else "0"
    template = f"{prefix}__NUM__{suffix}"
    return (
        f' data-countup="{target}" data-template="{escape(template)}" '
        f'data-decimals="{decimals}" data-comma="{has_comma}"'
    )


def apply_dashboard_style(theme: str = "light") -> None:
    """Apply Verity V14 luxury coral + obsidian + motion styling layer (light or dark)."""
    is_dark = str(theme).strip().lower() == "dark"
    st.html("""
    <style>
    :root {
      --sv-canvas: #FFFFFF;
      --sv-surface: #FFFFFF;
      --sv-soft: #F4F5F8;
      --sv-ink: #14151A;
      --sv-muted: #64748B;
      --sv-subtle: #94A3B8;
      --sv-border: #E8EAF0;
      --sv-border-hover: #FFD2C2;
      --sv-coral: #F15A29;
      --sv-coral-deep: #D83B18;
      --sv-coral-soft: #FFF1EC;
      --sv-coral-border: #FFD4C6;
      --sv-mint-bg: #ECFDF5;
      --sv-mint-border: #A7F3D0;
      --sv-mint-ink: #047857;
      --sv-mint-sub: #059669;
      --sv-radius: 20px;
      --sv-shadow: 0 2px 6px rgba(15, 23, 42, 0.03), 0 10px 26px -12px rgba(15, 23, 42, 0.06);
      --sv-shadow-hover: 0 8px 24px -6px rgba(241, 90, 41, 0.14), 0 4px 12px rgba(15, 23, 42, 0.05);
      --sv-ease: cubic-bezier(0.22, 1, 0.36, 1);
    }

    /* Keyframe animations (Framer-Motion inspired) */
    @keyframes svFadeUp {
      0% { opacity: 0; transform: translateY(14px) scale(0.992); }
      100% { opacity: 1; transform: translateY(0) scale(1); }
    }
    @keyframes svFadeIn {
      0% { opacity: 0; }
      100% { opacity: 1; }
    }
    @keyframes svGrowX {
      0% { transform: scaleX(0); }
      100% { transform: scaleX(1); }
    }
    @keyframes svGrowY {
      0% { transform: scaleY(0); }
      100% { transform: scaleY(1); }
    }
    @keyframes svPulseDot {
      0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.45); }
      50% { box-shadow: 0 0 0 5px rgba(16, 185, 129, 0); }
    }
    @keyframes svTopProgress {
      0% { background-position: 200% 0; }
      100% { background-position: -200% 0; }
    }

    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        animation-duration: 0.01ms !important;
        transition-duration: 0.01ms !important;
      }
    }

    html, body, [class*="css"] {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      -webkit-font-smoothing: antialiased;
      font-feature-settings: "cv02", "cv03", "cv04", "cv11";
    }

    /* Prevent jarring dimmed/washed-out screen flash during quick reruns & page switches */
    [data-stale="true"],
    [data-testid="stAppViewBlockContainer"] [data-stale="true"],
    .stElementContainer[data-stale="true"] {
      opacity: 1 !important;
      transition: none !important;
    }

    /* Sleek 3px top progress bar during page transitions (instant click feedback, no screen blur) */
    [data-testid="stAppViewContainer"]:has([data-testid="stMain"] [data-stale="true"])::before {
      content: "";
      position: fixed;
      top: 0;
      left: 0;
      right: 0;
      height: 3px;
      z-index: 1000001;
      pointer-events: none;
      background: linear-gradient(90deg, rgba(241, 90, 41, 0.12) 0%, #FF6D3F 35%, #F15A29 55%, rgba(241, 90, 41, 0.12) 100%);
      background-size: 200% 100%;
      animation: svTopProgress 1.1s linear infinite;
    }

    /* Compact icon-only Light/Dark toggle button in top bar */
    .st-key-workspace_theme_toggle {
      display: flex !important;
      justify-content: flex-end !important;
    }
    .st-key-workspace_theme_toggle button {
      width: 40px !important;
      min-width: 40px !important;
      max-width: 40px !important;
      height: 40px !important;
      min-height: 40px !important;
      padding: 0 !important;
      border-radius: 999px !important;
      display: inline-flex !important;
      align-items: center !important;
      justify-content: center !important;
    }
    .st-key-workspace_theme_toggle button > div {
      gap: 0 !important;
      justify-content: center !important;
      align-items: center !important;
    }
    .st-key-workspace_theme_toggle button [data-testid="stIconMaterial"] {
      font-size: 20px !important;
      margin: 0 !important;
    }

    /* Floating Bottom-Right HOSE AI Chat Bubble */
    .st-key-hose_ai_fab_btn {
      position: fixed !important;
      right: 26px !important;
      bottom: 26px !important;
      width: auto !important;
      z-index: 9999 !important;
      margin: 0 !important;
    }
    .st-key-hose_ai_fab_btn button {
      width: 56px !important;
      min-width: 56px !important;
      max-width: 56px !important;
      height: 56px !important;
      min-height: 56px !important;
      padding: 0 !important;
      border-radius: 999px !important;
      background: linear-gradient(135deg, #FF6D3F 0%, #F14B24 55%, #D43418 100%) !important;
      color: #FFFFFF !important;
      border: 2px solid rgba(255, 255, 255, 0.32) !important;
      box-shadow: 0 12px 28px -6px rgba(241, 90, 41, 0.56), 0 4px 12px rgba(15, 23, 42, 0.18) !important;
      display: inline-flex !important;
      align-items: center !important;
      justify-content: center !important;
      transition: transform 0.2s var(--sv-ease), box-shadow 0.2s ease !important;
    }
    .st-key-hose_ai_fab_btn button:hover {
      transform: translateY(-3px) scale(1.07) !important;
      box-shadow: 0 16px 34px -6px rgba(241, 90, 41, 0.68), 0 6px 16px rgba(15, 23, 42, 0.24) !important;
    }
    .st-key-hose_ai_fab_btn button > div {
      gap: 0 !important;
      justify-content: center !important;
      align-items: center !important;
    }
    .st-key-hose_ai_fab_btn button [data-testid="stIconMaterial"] {
      font-size: 25px !important;
      margin: 0 !important;
      color: #FFFFFF !important;
    }

    [data-testid="stAppViewContainer"] {
      background:
        radial-gradient(740px 360px at 94% -4%, rgba(241, 90, 41, 0.09), transparent 68%),
        radial-gradient(560px 280px at 6% 8%, rgba(99, 102, 241, 0.055), transparent 68%),
        var(--sv-canvas);
      color: var(--sv-ink);
    }

    header[data-testid="stHeader"],
    [data-testid="stHeader"],
    [data-testid="stToolbar"] {
      background: transparent !important;
      border: none !important;
      box-shadow: none !important;
      height: 0 !important;
      min-height: 0 !important;
      overflow: visible !important;
      pointer-events: none !important;
    }

    [data-testid="stToolbarActions"],
    [data-testid="stAppDeployButton"],
    [data-testid="stMainMenu"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    #MainMenu {
      display: none !important;
      height: 0 !important;
      min-height: 0 !important;
      visibility: hidden !important;
    }

    /* Keep sidebar reopen (>>) button cleanly visible and floating when sidebar is collapsed */
    [data-testid="stExpandSidebarButton"],
    [data-testid="stExpandSidebarButton"] button {
      pointer-events: auto !important;
      visibility: visible !important;
      display: inline-flex !important;
      align-items: center !important;
      justify-content: center !important;
    }
    [data-testid="stExpandSidebarButton"] {
      position: fixed !important;
      top: 14px !important;
      left: 14px !important;
      width: 38px !important;
      height: 38px !important;
      border-radius: 12px !important;
      background: #FFFFFF !important;
      border: 1px solid #E5E7EB !important;
      box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12) !important;
      z-index: 999999 !important;
      color: #F15A29 !important;
      transition: transform 0.16s var(--sv-ease), border-color 0.16s ease !important;
    }
    [data-testid="stExpandSidebarButton"]:hover {
      border-color: #F15A29 !important;
      transform: scale(1.06);
    }
    [data-testid="stExpandSidebarButton"] button {
      width: 100% !important;
      height: 100% !important;
      padding: 0 !important;
      color: #F15A29 !important;
      background: transparent !important;
    }
    [data-testid="stApp"]:has([data-testid="stExpandSidebarButton"]) .sv-topbar {
      padding-left: 3.1rem !important;
    }

    [data-testid="stMain"] .block-container {
      max-width: 100% !important;
      width: 100%;
      padding-top: 1.05rem !important;
      padding-left: 2rem;
      padding-right: 2rem;
    }

    /* Hide default multipage nav; app.py owns the slim icon rail */
    [data-testid="stSidebarNav"] { display: none !important; }

    /* =========================================================================
       SLIM ICON-ONLY SIDEBAR RAIL (78px wide, Verity V14 style)
       ========================================================================= */
    [data-testid="stSidebar"] {
      background: #FFFFFF;
      border-right: 1px solid #ECEEF3;
      box-shadow: 4px 0 24px -16px rgba(15, 23, 42, 0.08);
      transition: width 0.22s var(--sv-ease), min-width 0.22s var(--sv-ease), max-width 0.22s var(--sv-ease);
    }
    [data-testid="stSidebar"][data-collapsed="false"] {
      min-width: 78px !important;
      max-width: 78px !important;
      width: 78px !important;
    }
    [data-testid="stSidebar"][data-collapsed="true"],
    [data-testid="stSidebar"][data-collapsed=""] {
      min-width: 0 !important;
      max-width: 0 !important;
      width: 0 !important;
      border-right: 0 !important;
      padding: 0 !important;
      margin: 0 !important;
      box-shadow: none !important;
      overflow: hidden !important;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"],
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] > div {
      padding-left: 0 !important;
      padding-right: 0 !important;
      width: 100% !important;
      box-sizing: border-box !important;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
      gap: 0.42rem;
      align-items: center !important;
      width: 100% !important;
      padding-left: 0 !important;
      padding-right: 0 !important;
    }
    [data-testid="stSidebar"] .stElementContainer,
    [data-testid="stSidebar"] [data-testid="stHtml"] {
      display: flex !important;
      justify-content: center !important;
      width: 100% !important;
      padding: 0 !important;
      margin: 0 !important;
    }

    /* Unified Rail Brand Emblem + User Monogram Badge */
    .sv-rail-brand-wrap {
      position: relative;
      width: 46px;
      height: 46px;
      margin: 0.15rem auto 0.65rem;
      display: grid;
      place-items: center;
      cursor: default;
    }
    .sv-rail-logo {
      width: 44px;
      height: 44px;
      border-radius: 14px;
      background: linear-gradient(135deg, #FF6D3F 0%, #F14B24 55%, #D83619 100%);
      color: #FFFFFF;
      display: grid;
      place-items: center;
      font-family: 'Material Symbols Rounded', sans-serif;
      font-size: 22px;
      font-weight: 400;
      box-shadow: 0 8px 18px -4px rgba(241, 90, 41, 0.45);
      transition: transform 0.2s var(--sv-ease), box-shadow 0.2s var(--sv-ease);
    }
    .sv-rail-brand-wrap:hover .sv-rail-logo {
      transform: scale(1.06) rotate(-3deg);
      box-shadow: 0 10px 22px -4px rgba(241, 90, 41, 0.55);
    }
    .sv-rail-user-badge {
      position: absolute;
      right: -5px;
      bottom: -4px;
      min-width: 22px;
      height: 22px;
      padding: 0 4px;
      border-radius: 999px;
      background: linear-gradient(135deg, #14151A 0%, #3F3F46 100%);
      color: #FFFFFF;
      display: grid;
      place-items: center;
      font-family: 'Inter', -apple-system, sans-serif;
      font-size: 0.58rem;
      font-weight: 800;
      letter-spacing: 0.02em;
      border: 2px solid #FFFFFF;
      box-shadow: 0 3px 8px rgba(15, 23, 42, 0.24);
    }
    .sv-rail-divider {
      width: 28px;
      height: 1px;
      background: #E8EAF0;
      margin: 0.35rem auto;
    }

    /* Rail Icon-Only Buttons (exact 44x44 centered luxury squircle matching top logo) */
    [data-testid="stSidebar"] .stButton {
      display: flex !important;
      justify-content: center !important;
      width: 100% !important;
      margin: 0 auto !important;
    }
    [data-testid="stSidebar"] button[data-testid^="stBaseButton-"],
    [data-testid="stSidebar"] .stButton > button {
      width: 44px !important;
      min-width: 44px !important;
      max-width: 44px !important;
      height: 44px !important;
      min-height: 44px !important;
      padding: 0 !important;
      margin: 0 auto !important;
      border: 0 !important;
      border-radius: 14px !important;
      background: transparent !important;
      color: #64748B !important;
      display: inline-flex !important;
      align-items: center !important;
      justify-content: center !important;
      box-shadow: none !important;
      transition: transform 0.18s var(--sv-ease), background 0.18s ease, color 0.18s ease, box-shadow 0.18s ease !important;
    }
    [data-testid="stSidebar"] .stButton > button > div {
      justify-content: center !important;
      align-items: center !important;
      gap: 0 !important;
    }
    [data-testid="stSidebar"] .stButton > button [data-testid="stIconMaterial"] {
      font-size: 21px !important;
      margin: 0 !important;
    }
    [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
      background: #FFF1EC !important;
      color: #F15A29 !important;
      transform: translateY(-1px) scale(1.06);
    }
    [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"],
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
      background: linear-gradient(135deg, #FF6D3F 0%, #F14B24 55%, #DC3A1A 100%) !important;
      color: #FFFFFF !important;
      box-shadow: 0 8px 18px -4px rgba(241, 90, 41, 0.48) !important;
    }
    [data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover,
    [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
      background: linear-gradient(135deg, #FF794D 0%, #E5451F 100%) !important;
      color: #FFFFFF !important;
      transform: translateY(-1px) scale(1.06);
    }

    /* =========================================================================
       TOP FLOATING HEADER BAR
       ========================================================================= */
    .sv-topbar {
      display: flex;
      align-items: center;
      justify-content: flex-start;
      padding: 0.15rem 0;
      margin: 0;
      gap: 10px;
      flex-wrap: wrap;
    }
    .sv-top-brand {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 0.92rem;
      font-weight: 800;
      letter-spacing: -0.03em;
      color: #14151A;
      margin-right: 4px;
    }
    .sv-top-brand-dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      background: linear-gradient(135deg, #FF6D3F, #E03D1A);
      display: inline-block;
    }
    .sv-crumbs {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 0.8rem;
      color: var(--sv-muted);
      background: #FFFFFF;
      border: 1px solid var(--sv-border);
      padding: 4px 11px;
      border-radius: 999px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .sv-crumbs .sv-crumb-sep {
      color: #CBD5E1;
      font-weight: 400;
    }
    .sv-crumbs .sv-crumb-active {
      color: var(--sv-ink);
      font-weight: 650;
    }
    .sv-top-meta {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .sv-status-pill {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 11px;
      border-radius: 999px;
      background: #FFFFFF;
      border: 1px solid var(--sv-border);
      font-size: 0.74rem;
      font-weight: 550;
      color: #475569;
    }
    .sv-dot-green {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #10B981;
      display: inline-block;
      animation: svPulseDot 2.2s infinite;
    }
    .sv-dot-amber {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #F59E0B;
      display: inline-block;
    }
    .sv-alert-count {
      display: inline-grid;
      place-items: center;
      min-width: 18px;
      height: 18px;
      padding: 0 5px;
      border-radius: 999px;
      background: #F15A29;
      color: #FFFFFF;
      font-size: 0.68rem;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }

    /* =========================================================================
       PAGE HEADER & TYPOGRAPHY
       ========================================================================= */
    h1, h2, h3 {
      color: var(--sv-ink);
      letter-spacing: -0.03em;
    }
    .sv-page-header {
      margin: 0.2rem 0 1.15rem;
    }
    .sv-page-eyebrow {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.72rem;
      font-weight: 650;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: #E54B1F;
      background: #FFF1EC;
      border: 1px solid #FFD8CB;
      padding: 3px 10px;
      border-radius: 999px;
      margin-bottom: 0.45rem;
    }
    .sv-page-title {
      font-size: 1.95rem;
      font-weight: 800;
      letter-spacing: -0.038em;
      color: var(--sv-ink);
      line-height: 1.15;
      margin: 0;
    }
    .sv-page-subtitle {
      font-size: 0.89rem;
      color: var(--sv-muted);
      margin-top: 0.38rem;
      line-height: 1.5;
      max-width: 860px;
    }

    .sv-card-head {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 0.8rem;
    }
    .sv-card-title {
      font-size: 1rem;
      font-weight: 700;
      color: var(--sv-ink);
      letter-spacing: -0.02em;
      line-height: 1.25;
    }
    .sv-card-caption {
      font-size: 0.78rem;
      color: var(--sv-muted);
      margin-top: 2px;
    }
    .sv-card-stat {
      font-size: 1.45rem;
      font-weight: 800;
      color: #F15A29;
      background: #FFF1EC;
      border: 1px solid #FFD8CB;
      border-radius: 12px;
      padding: 4px 11px;
      letter-spacing: -0.03em;
      font-variant-numeric: tabular-nums;
      line-height: 1.1;
    }

    /* =========================================================================
       VERITY HERO BANNER CARD (Sunset Coral Gradient + Glass Pills)
       ========================================================================= */
    .sv-hero-card {
      position: relative;
      overflow: hidden;
      border-radius: 22px;
      padding: 1.45rem 1.65rem;
      background: linear-gradient(135deg, #FF6D3F 0%, #F14B24 52%, #D43418 100%);
      color: #FFFFFF;
      box-shadow: 0 18px 38px -16px rgba(241, 90, 41, 0.52), 0 4px 12px rgba(212, 52, 24, 0.18);
      margin-bottom: 1.2rem;
      transition: transform 0.2s var(--sv-ease), box-shadow 0.2s var(--sv-ease);
    }
    .sv-hero-card:hover {
      transform: translateY(-2px);
      box-shadow: 0 22px 44px -16px rgba(241, 90, 41, 0.58), 0 6px 16px rgba(212, 52, 24, 0.22);
    }
    .sv-hero-card::before {
      content: "";
      position: absolute;
      width: 260px;
      height: 260px;
      border-radius: 50%;
      background: radial-gradient(circle, rgba(255, 255, 255, 0.22) 0%, transparent 70%);
      top: -95px;
      right: -55px;
      pointer-events: none;
    }
    .sv-hero-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      position: relative;
      z-index: 1;
    }
    .sv-hero-badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 0.74rem;
      font-weight: 650;
      background: rgba(255, 255, 255, 0.18);
      border: 1px solid rgba(255, 255, 255, 0.25);
      backdrop-filter: blur(8px);
      padding: 4px 11px;
      border-radius: 999px;
      color: #FFFFFF;
    }
    .sv-hero-main {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 18px;
      flex-wrap: wrap;
      margin: 0.9rem 0 1rem;
      position: relative;
      z-index: 1;
    }
    .sv-hero-val {
      font-size: 2.45rem;
      font-weight: 800;
      letter-spacing: -0.04em;
      line-height: 1.05;
      font-variant-numeric: tabular-nums;
      color: #FFFFFF;
    }
    .sv-hero-sub {
      font-size: 0.84rem;
      color: rgba(255, 255, 255, 0.88);
      margin-top: 0.3rem;
    }
    .sv-hero-chips {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    .sv-hero-chip {
      background: rgba(255, 255, 255, 0.15);
      border: 1px solid rgba(255, 255, 255, 0.22);
      backdrop-filter: blur(8px);
      border-radius: 14px;
      padding: 0.55rem 0.9rem;
      min-width: 118px;
    }
    .sv-hero-chip-label {
      font-size: 0.69rem;
      color: rgba(255, 255, 255, 0.78);
      font-weight: 500;
    }
    .sv-hero-chip-val {
      font-size: 1.02rem;
      font-weight: 750;
      color: #FFFFFF;
      margin-top: 2px;
      font-variant-numeric: tabular-nums;
    }
    .sv-hero-bar-wrap {
      position: relative;
      z-index: 1;
      height: 7px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.24);
      overflow: hidden;
    }
    .sv-hero-bar-fill {
      height: 100%;
      border-radius: 999px;
      background: #FFFFFF;
      transform-origin: left center;
      animation: svGrowX 0.9s var(--sv-ease) 0.2s both;
    }

    /* =========================================================================
       VERITY KPI CARD STRIP (Staggered Motion + Colorful Icon Chips + Coral Hero)
       ========================================================================= */
    .sv-kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 15px;
      margin-bottom: 1.25rem;
    }
    .sv-kpi-grid.cols-3 {
      grid-template-columns: repeat(3, minmax(0, 1fr));
    }
    .sv-kpi-card {
      position: relative;
      overflow: hidden;
      background: var(--sv-surface);
      border: 1px solid var(--sv-border);
      border-radius: var(--sv-radius);
      padding: 1.1rem 1.25rem 1.15rem;
      box-shadow: var(--sv-shadow);
      transition: transform 0.18s var(--sv-ease), box-shadow 0.18s var(--sv-ease), border-color 0.18s ease;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      min-height: 136px;
    }
    .sv-kpi-card:nth-child(1) { animation-delay: 0.04s; }
    .sv-kpi-card:nth-child(2) { animation-delay: 0.10s; }
    .sv-kpi-card:nth-child(3) { animation-delay: 0.16s; }
    .sv-kpi-card:nth-child(4) { animation-delay: 0.22s; }
    .sv-kpi-card:hover {
      transform: translateY(-3px);
      border-color: var(--sv-border-hover);
      box-shadow: var(--sv-shadow-hover);
    }

    /* Hero Coral KPI Card (matches Dashboard V14 highlighted orange card!) */
    .sv-kpi-card.coral,
    .sv-kpi-card.mint {
      background: linear-gradient(135deg, #FF6D3F 0%, #F14B24 55%, #D83619 100%);
      border-color: transparent;
      color: #FFFFFF;
      box-shadow: 0 14px 30px -12px rgba(241, 90, 41, 0.48);
    }
    .sv-kpi-card.coral::before,
    .sv-kpi-card.mint::before {
      content: "";
      position: absolute;
      width: 140px;
      height: 140px;
      border-radius: 50%;
      background: radial-gradient(circle, rgba(255, 255, 255, 0.24) 0%, transparent 70%);
      top: -55px;
      right: -35px;
      pointer-events: none;
    }
    .sv-kpi-card.coral:hover,
    .sv-kpi-card.mint:hover {
      border-color: transparent;
      box-shadow: 0 18px 36px -10px rgba(241, 90, 41, 0.56);
    }

    /* Optional soft emerald accent card */
    .sv-kpi-card.emerald {
      background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
      border-color: #A7F3D0;
    }

    .sv-kpi-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      font-size: 0.8rem;
      font-weight: 600;
      color: var(--sv-muted);
      position: relative;
      z-index: 1;
    }
    .sv-kpi-card.coral .sv-kpi-top,
    .sv-kpi-card.mint .sv-kpi-top {
      color: rgba(255, 255, 255, 0.9);
    }
    .sv-kpi-ic-chip {
      width: 32px;
      height: 32px;
      border-radius: 10px;
      display: grid;
      place-items: center;
      flex-shrink: 0;
    }
    .sv-kpi-card.coral .sv-kpi-ic-chip,
    .sv-kpi-card.mint .sv-kpi-ic-chip {
      background: rgba(255, 255, 255, 0.2) !important;
      color: #FFFFFF !important;
    }
    .sv-kpi-ic {
      font-family: 'Material Symbols Rounded', sans-serif;
      font-size: 17px;
      line-height: 1;
      font-weight: 400;
      font-style: normal;
      display: inline-flex;
      align-items: center;
    }
    .sv-kpi-value {
      font-size: 1.9rem;
      font-weight: 800;
      letter-spacing: -0.038em;
      color: var(--sv-ink);
      font-variant-numeric: tabular-nums;
      line-height: 1.15;
      margin: 0.55rem 0 0.4rem;
      position: relative;
      z-index: 1;
    }
    .sv-kpi-card.coral .sv-kpi-value,
    .sv-kpi-card.mint .sv-kpi-value {
      color: #FFFFFF;
    }
    .sv-kpi-foot {
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 0.76rem;
      color: var(--sv-muted);
      flex-wrap: wrap;
      position: relative;
      z-index: 1;
    }
    .sv-kpi-card.coral .sv-kpi-foot,
    .sv-kpi-card.mint .sv-kpi-foot {
      color: rgba(255, 255, 255, 0.86);
    }
    .sv-delta-pos {
      color: #059669;
      background: #ECFDF5;
      padding: 2px 7px;
      border-radius: 999px;
      font-weight: 650;
      font-variant-numeric: tabular-nums;
    }
    .sv-delta-neg {
      color: #DC2626;
      background: #FEF2F2;
      padding: 2px 7px;
      border-radius: 999px;
      font-weight: 650;
      font-variant-numeric: tabular-nums;
    }
    .sv-delta-neu {
      color: #475569;
      background: #F1F5F9;
      padding: 2px 7px;
      border-radius: 999px;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
    }
    .sv-kpi-card.coral .sv-delta-pos,
    .sv-kpi-card.coral .sv-delta-neg,
    .sv-kpi-card.coral .sv-delta-neu,
    .sv-kpi-card.mint .sv-delta-pos,
    .sv-kpi-card.mint .sv-delta-neg,
    .sv-kpi-card.mint .sv-delta-neu {
      background: rgba(255, 255, 255, 0.22);
      color: #FFFFFF;
      backdrop-filter: blur(6px);
    }

    /* =========================================================================
       NATIVE STREAMLIT CONTAINERS, TABS, BUTTONS & SEGMENTED CONTROL
       ========================================================================= */
    [data-testid="stVerticalBlockBorderWrapper"] {
      background: var(--sv-surface);
      border: 1px solid var(--sv-border) !important;
      border-radius: var(--sv-radius) !important;
      box-shadow: var(--sv-shadow);
      padding: 0.35rem 0.45rem;
      transition: border-color 0.18s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
      border-color: #DFE3EE !important;
    }

    [data-testid="stMetric"] {
      background: var(--sv-surface);
      border: 1px solid var(--sv-border);
      border-radius: 16px;
      padding: 0.95rem 1.1rem;
      box-shadow: var(--sv-shadow);
      min-height: 100px;
      transition: transform 0.18s var(--sv-ease), border-color 0.18s ease, box-shadow 0.18s ease;
    }
    [data-testid="stMetric"]:hover {
      transform: translateY(-2px);
      border-color: var(--sv-border-hover);
      box-shadow: var(--sv-shadow-hover);
    }
    [data-testid="stMetricLabel"] p {
      color: var(--sv-muted);
      font-size: 0.77rem;
      font-weight: 600;
    }
    [data-testid="stMetricValue"] {
      color: var(--sv-ink);
      font-size: 1.65rem;
      font-weight: 750;
      letter-spacing: -0.03em;
      font-variant-numeric: tabular-nums;
    }

    /* Underline Tabs with Coral Active Indicator */
    .stTabs [data-baseweb="tab-list"] {
      gap: 1.45rem;
      border-bottom: 1px solid var(--sv-border);
      background: transparent;
      padding-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
      padding: 0.65rem 0.15rem;
      font-size: 0.87rem;
      font-weight: 550;
      color: var(--sv-muted);
      background: transparent !important;
      transition: color 0.15s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
      color: #F15A29;
    }
    .stTabs [aria-selected="true"] {
      color: var(--sv-ink) !important;
      font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
      background: linear-gradient(90deg, #FF6D3F, #E03D1A) !important;
      height: 2.5px !important;
      border-radius: 999px;
    }

    /* Main Area Buttons (Coral Primary CTA + Clean White Secondary) */
    [data-testid="stMain"] .stButton > button,
    [data-testid="stMain"] .stDownloadButton > button,
    [data-testid="stMain"] .stFormSubmitButton > button {
      border-radius: 999px !important;
      min-height: 2.4rem;
      font-size: 0.83rem;
      font-weight: 650;
      padding: 0.45rem 1.15rem;
      box-shadow: none !important;
      transition: transform 0.16s var(--sv-ease), box-shadow 0.16s ease, background 0.16s ease !important;
    }
    [data-testid="stMain"] .stButton > button[kind="primary"],
    [data-testid="stMain"] .stButton > button[data-testid="stBaseButton-primary"],
    [data-testid="stMain"] .stFormSubmitButton > button[kind="primary"],
    [data-testid="stMain"] .stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"] {
      background: linear-gradient(135deg, #FF6D3F 0%, #E8471E 100%) !important;
      border: 0 !important;
      color: #FFFFFF !important;
      box-shadow: 0 6px 16px -4px rgba(241, 90, 41, 0.42) !important;
    }
    [data-testid="stMain"] .stButton > button[kind="primary"]:hover,
    [data-testid="stMain"] .stButton > button[data-testid="stBaseButton-primary"]:hover,
    [data-testid="stMain"] .stFormSubmitButton > button[kind="primary"]:hover,
    [data-testid="stMain"] .stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
      background: linear-gradient(135deg, #FF7B52 0%, #DA3D16 100%) !important;
      transform: translateY(-1px);
      box-shadow: 0 10px 22px -5px rgba(241, 90, 41, 0.5) !important;
    }
    [data-testid="stMain"] .stButton > button[kind="secondary"],
    [data-testid="stMain"] .stDownloadButton > button {
      background: #FFFFFF;
      border: 1px solid var(--sv-border);
      color: var(--sv-ink);
    }
    [data-testid="stMain"] .stButton > button[kind="secondary"]:hover,
    [data-testid="stMain"] .stDownloadButton > button:hover {
      background: #FFF7F4;
      border-color: #FFD4C6;
      color: #E54B1F;
      transform: translateY(-1px);
    }

    /* Segmented control (Streamlit 1.68 React Aria DOM) */
    [data-testid="stSegmentedControl"],
    [data-testid="stButtonGroup"] {
      background: transparent !important;
      border: 0 !important;
      border-radius: 0 !important;
      padding: 0 !important;
      max-width: 100%;
    }
    [data-testid="stButtonGroup"] [data-testid="stWidgetLabel"] {
      margin-bottom: 0.35rem;
    }
    [data-testid="stButtonGroup"] [data-testid="stWidgetLabel"] p {
      font-size: 0.78rem;
      color: var(--sv-muted);
      font-weight: 600;
    }
    [data-testid="stButtonGroup"] [role="radiogroup"] {
      display: inline-flex !important;
      flex-wrap: wrap !important;
      align-items: center;
      background: #FFFFFF !important;
      border: 1px solid var(--sv-border) !important;
      border-radius: 14px !important;
      padding: 3px !important;
      gap: 3px !important;
      width: fit-content !important;
      max-width: 100% !important;
      overflow: visible !important;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
      box-sizing: border-box;
    }
    [data-testid="stButtonGroup"] [role="radiogroup"] button[data-variant="segmented_control"] {
      border-radius: 10px !important;
      border: 0 !important;
      background: transparent !important;
      color: #64748B !important;
      font-size: 0.8rem !important;
      font-weight: 550 !important;
      padding: 0.34rem 0.88rem !important;
      min-height: 2rem !important;
      height: auto !important;
      white-space: nowrap !important;
      line-height: 1.25 !important;
      box-shadow: none !important;
      transition: background 0.16s ease, color 0.16s ease, transform 0.16s ease;
    }
    [data-testid="stButtonGroup"] [role="radiogroup"] button[data-variant="segmented_control"]:hover {
      background: #FFF1EC !important;
      color: #F15A29 !important;
    }
    [data-testid="stButtonGroup"] [role="radiogroup"] button[data-variant="segmented_control"][data-selected="true"],
    [data-testid="stButtonGroup"] [role="radiogroup"] button[data-variant="segmented_control"][aria-checked="true"] {
      background: #14151A !important;
      color: #FFFFFF !important;
      font-weight: 650 !important;
      box-shadow: 0 3px 10px rgba(20, 21, 26, 0.18) !important;
    }
    [data-testid="stButtonGroup"] [role="radiogroup"] button[data-variant="segmented_control"][data-selected="true"] p,
    [data-testid="stButtonGroup"] [role="radiogroup"] button[data-variant="segmented_control"][aria-checked="true"] p {
      color: #FFFFFF !important;
    }

    /* Dataframes, expanders, alerts */
    [data-testid="stDataFrame"] {
      border: 1px solid var(--sv-border);
      border-radius: 14px;
      overflow: hidden;
      background: #FFFFFF;
    }
    [data-testid="stExpander"] {
      border: 1px solid var(--sv-border) !important;
      border-radius: 16px !important;
      background: #FFFFFF;
      box-shadow: var(--sv-shadow);
    }
    [data-testid="stAlert"] {
      border-radius: 14px;
      border: 1px solid var(--sv-border);
      animation: svFadeIn 0.35s var(--sv-ease) both;
    }
    [data-testid="stPlotlyChart"] {
      border-radius: 12px;
    }
    [data-testid="stSelectbox"] label,
    [data-testid="stTextInput"] label,
    [data-testid="stNumberInput"] label,
    [data-testid="stMultiSelect"] label,
    [data-testid="stDateInput"] label,
    [data-testid="stSlider"] label {
      font-size: 0.78rem;
      color: var(--sv-muted);
      font-weight: 600;
    }

    /* =========================================================================
       ANIMATED SEGMENTED BAR, RANKED LIST & PODIUM (Verity Coral + Obsidian)
       ========================================================================= */
    .sv-segbar-track {
      display: flex;
      width: 100%;
      height: 28px;
      border-radius: 12px;
      background: #F1F3F8;
      overflow: hidden;
      margin: 0.65rem 0 1rem;
      gap: 3px;
      padding: 3px;
      box-sizing: border-box;
    }
    .sv-segbar-part {
      height: 100%;
      border-radius: 8px;
      transform-origin: left center;
      animation: svGrowX 0.75s var(--sv-ease) both;
      transition: width 0.35s ease, filter 0.15s ease;
    }
    .sv-segbar-part:hover { filter: brightness(1.06); }
    .sv-legend-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.55rem 1.4rem;
    }
    .sv-legend-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-size: 0.82rem;
    }
    .sv-legend-left {
      display: flex;
      align-items: center;
      gap: 8px;
      color: #475569;
    }
    .sv-legend-dot {
      width: 9px;
      height: 9px;
      border-radius: 50%;
      flex-shrink: 0;
    }
    .sv-legend-val {
      font-weight: 700;
      color: var(--sv-ink);
      font-variant-numeric: tabular-nums;
    }

    /* Ranked List with Staggered Slide-Up */
    .sv-rank-list {
      display: flex;
      flex-direction: column;
    }
    .sv-rank-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0.62rem 0.4rem;
      border-bottom: 1px solid #F1F3F8;
      gap: 10px;
      border-radius: 12px;
      transition: background 0.15s ease, transform 0.15s var(--sv-ease);
    }
    .sv-rank-row:nth-child(1) { animation-delay: 0.04s; }
    .sv-rank-row:nth-child(2) { animation-delay: 0.08s; }
    .sv-rank-row:nth-child(3) { animation-delay: 0.12s; }
    .sv-rank-row:nth-child(4) { animation-delay: 0.16s; }
    .sv-rank-row:nth-child(5) { animation-delay: 0.20s; }
    .sv-rank-row:nth-child(6) { animation-delay: 0.24s; }
    .sv-rank-row:nth-child(7) { animation-delay: 0.28s; }
    .sv-rank-row:nth-child(8) { animation-delay: 0.32s; }
    .sv-rank-row:last-child { border-bottom: 0; }
    .sv-rank-row:hover {
      background: #FFF7F4;
      transform: translateX(3px);
    }
    .sv-rank-left {
      display: flex;
      align-items: center;
      gap: 10px;
      flex: 1 1 0;
      min-width: 0;
      overflow: hidden;
    }
    .sv-rank-num {
      width: 18px;
      font-size: 0.78rem;
      font-weight: 700;
      color: #94A3B8;
      text-align: center;
      font-variant-numeric: tabular-nums;
      flex-shrink: 0;
    }
    .sv-mono-avatar {
      width: 34px;
      height: 34px;
      border-radius: 11px;
      background: #F4F5F8;
      border: 1px solid #E8EAF0;
      color: #14151A;
      display: grid;
      place-items: center;
      font-size: 0.7rem;
      font-weight: 750;
      letter-spacing: -0.02em;
      flex-shrink: 0;
    }
    .sv-mono-avatar.top1 {
      background: linear-gradient(135deg, #FF6D3F, #E8471E);
      border-color: transparent;
      color: #FFFFFF;
      box-shadow: 0 4px 10px rgba(241, 90, 41, 0.32);
    }
    .sv-rank-title {
      font-size: 0.86rem;
      font-weight: 700;
      color: var(--sv-ink);
      line-height: 1.2;
    }
    .sv-rank-sub {
      font-size: 0.73rem;
      color: var(--sv-muted);
      margin-top: 2px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }
    .sv-rank-right {
      display: flex;
      align-items: center;
      gap: 9px;
      flex-shrink: 0;
    }
    .sv-pill {
      display: inline-flex;
      align-items: center;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.73rem;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
    }
    .sv-pill.pos { background: #ECFDF5; color: #059669; }
    .sv-pill.neg { background: #FEF2F2; color: #DC2626; }
    .sv-pill.neu { background: #F1F5F9; color: #475569; }
    .sv-rank-metric {
      font-size: 0.87rem;
      font-weight: 750;
      color: var(--sv-ink);
      font-variant-numeric: tabular-nums;
      min-width: 58px;
      text-align: right;
    }

    /* 3-Column Animated Podium (Coral #1, Obsidian #2, Peach #3) */
    .sv-podium {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      align-items: end;
      padding-top: 0.7rem;
    }
    .sv-podium-col {
      display: flex;
      flex-direction: column;
      align-items: center;
      text-align: center;
    }
    .sv-podium-avatar {
      position: relative;
      width: 52px;
      height: 52px;
      border-radius: 16px;
      background: #F4F5F8;
      border: 2px solid #FFFFFF;
      box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
      display: grid;
      place-items: center;
      font-size: 0.82rem;
      font-weight: 800;
      color: #14151A;
      margin-bottom: 0.5rem;
    }
    .sv-podium-avatar.first {
      width: 58px;
      height: 58px;
      background: linear-gradient(135deg, #FF6D3F, #E03E1A);
      color: #FFFFFF;
      box-shadow: 0 10px 22px -6px rgba(241, 90, 41, 0.48);
    }
    .sv-podium-badge {
      position: absolute;
      bottom: -5px;
      right: -5px;
      width: 21px;
      height: 21px;
      border-radius: 50%;
      background: #14151A;
      color: #FFFFFF;
      font-size: 0.66rem;
      font-weight: 800;
      display: grid;
      place-items: center;
      border: 2px solid #FFFFFF;
    }
    .sv-podium-avatar.first .sv-podium-badge {
      background: #14151A;
    }
    .sv-podium-name {
      font-size: 0.88rem;
      font-weight: 750;
      color: var(--sv-ink);
    }
    .sv-podium-meta {
      font-size: 0.72rem;
      color: var(--sv-muted);
      margin: 2px 0 0.65rem;
      font-variant-numeric: tabular-nums;
    }
    .sv-podium-bar {
      width: 100%;
      border-radius: 14px 14px 10px 10px;
      display: flex;
      align-items: flex-end;
      justify-content: center;
      padding: 0.68rem 0.4rem;
      font-size: 0.8rem;
      font-weight: 750;
      font-variant-numeric: tabular-nums;
      transform-origin: bottom center;
      animation: svGrowY 0.72s var(--sv-ease) both;
    }
    .sv-podium-bar.rank-1 {
      height: 122px;
      background: linear-gradient(180deg, #FF6D3F 0%, #E5421D 100%);
      color: #FFFFFF;
      box-shadow: 0 10px 24px -8px rgba(241, 90, 41, 0.45);
      animation-delay: 0.12s;
    }
    .sv-podium-bar.rank-2 {
      height: 88px;
      background: linear-gradient(180deg, #1E1F26 0%, #343642 100%);
      color: #FFFFFF;
      animation-delay: 0.05s;
    }
    .sv-podium-bar.rank-3 {
      height: 66px;
      background: linear-gradient(180deg, #FFE4DA 0%, #FFF3EE 100%);
      color: #C23616;
      border: 1px solid #FFC9B8;
      animation-delay: 0.18s;
    }

    /* Ticker chips */
    .ticker {
      display: inline-block;
      background: #FFF1EC;
      color: #C23616;
      border: 1px solid #FFD4C6;
      border-radius: 999px;
      padding: 0.22rem 0.65rem;
      margin: 0.14rem;
      font-weight: 650;
      font-size: 0.76rem;
    }

    /* Responsive */
    @media (max-width: 1024px) {
      .sv-kpi-grid, .sv-kpi-grid.cols-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 700px) {
      [data-testid="stMain"] .block-container { padding-left: 1rem; padding-right: 1rem; }
      .sv-kpi-grid, .sv-kpi-grid.cols-3 { grid-template-columns: 1fr; }
      .sv-legend-grid { grid-template-columns: 1fr; }
      .sv-podium { grid-template-columns: 1fr; }
    }
    </style>
    """)

    if is_dark:
        st.html("""
        <style>
        :root {
          color-scheme: dark;
          --sv-canvas: #090B10;
          --sv-surface: #12151E;
          --sv-soft: #181C28;
          --sv-ink: #F3F5F9;
          --sv-muted: #9AA4B8;
          --sv-subtle: #64748B;
          --sv-border: #232838;
          --sv-border-hover: rgba(241, 90, 41, 0.52);
          --sv-coral-soft: rgba(241, 90, 41, 0.16);
          --sv-coral-border: rgba(241, 90, 41, 0.34);
          --sv-shadow: 0 4px 14px rgba(0, 0, 0, 0.38), 0 14px 32px -14px rgba(0, 0, 0, 0.55);
          --sv-shadow-hover: 0 10px 28px -8px rgba(241, 90, 41, 0.28), 0 6px 18px rgba(0, 0, 0, 0.45);
        }

        html, body,
        [data-testid="stApp"],
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
          background-color: #090B10 !important;
          color: #F3F5F9 !important;
        }
        [data-testid="stAppViewContainer"] {
          background:
            radial-gradient(760px 380px at 94% -4%, rgba(241, 90, 41, 0.11), transparent 68%),
            radial-gradient(560px 280px at 6% 8%, rgba(99, 102, 241, 0.08), transparent 68%),
            #090B10 !important;
          color: #F3F5F9 !important;
        }

        /* Dark Slim Sidebar Rail */
        [data-testid="stSidebar"] {
          background: #0E1118 !important;
          border-right: 1px solid #1E2331 !important;
          box-shadow: 4px 0 28px -12px rgba(0, 0, 0, 0.65) !important;
        }
        [data-testid="stExpandSidebarButton"] {
          background: #141822 !important;
          border-color: #2A3142 !important;
          color: #FF8259 !important;
        }
        [data-testid="stExpandSidebarButton"] button {
          color: #FF8259 !important;
        }
        .sv-rail-user-badge {
          background: linear-gradient(135deg, #272D3D 0%, #141822 100%) !important;
          border-color: #0E1118 !important;
          color: #F8FAFC !important;
        }
        .sv-rail-divider {
          background: #232838 !important;
        }
        [data-testid="stSidebar"] button[data-testid^="stBaseButton-"],
        [data-testid="stSidebar"] .stButton > button {
          color: #9AA4B8 !important;
        }
        [data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
          background: rgba(241, 90, 41, 0.16) !important;
          color: #FF8259 !important;
        }

        /* Topbar & Typography */
        .sv-top-brand { color: #F8FAFC !important; }
        .sv-crumbs, .sv-status-pill {
          background: #12151E !important;
          border-color: #232838 !important;
          color: #9AA4B8 !important;
          box-shadow: none !important;
        }
        .sv-crumbs .sv-crumb-sep { color: #475569 !important; }
        .sv-crumbs .sv-crumb-active { color: #F8FAFC !important; }

        .sv-page-eyebrow, .sv-card-stat {
          background: rgba(241, 90, 41, 0.15) !important;
          border-color: rgba(241, 90, 41, 0.35) !important;
          color: #FF8259 !important;
        }
        h1, h2, h3, h4, h5, h6,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] strong,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stCaptionContainer"] {
          color: #E2E8F0;
        }
        [data-testid="stCaptionContainer"] p,
        [data-testid="stCaptionContainer"] {
          color: #9AA4B8 !important;
        }
        [data-testid="stMarkdownContainer"] code {
          background: #1A1F2E !important;
          color: #FF9470 !important;
          border: 1px solid #2A3042;
        }

        /* Containers, Cards, Metrics, Expanders, Alerts */
        [data-testid="stVerticalBlockBorderWrapper"] {
          background: #12151E !important;
          border-color: #232838 !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:hover {
          border-color: #31384D !important;
        }
        .sv-kpi-card {
          background: #12151E !important;
          border-color: #232838 !important;
        }
        .sv-kpi-card.coral, .sv-kpi-card.mint {
          background: linear-gradient(135deg, #FF6D3F 0%, #F14B24 55%, #D83619 100%) !important;
          border-color: transparent !important;
        }
        .sv-kpi-card:not(.coral):not(.mint) .sv-kpi-ic-chip {
          background: rgba(255, 255, 255, 0.07) !important;
        }
        .sv-delta-pos { background: rgba(16, 185, 129, 0.16) !important; color: #34D399 !important; }
        .sv-delta-neg { background: rgba(239, 68, 68, 0.16) !important; color: #F87171 !important; }
        .sv-delta-neu { background: #1C2130 !important; color: #CBD5E1 !important; }

        [data-testid="stMetric"] {
          background: #12151E !important;
          border-color: #232838 !important;
        }
        [data-testid="stMetricLabel"] p { color: #9AA4B8 !important; }
        [data-testid="stMetricValue"] { color: #F8FAFC !important; }

        [data-testid="stExpander"] {
          background: #12151E !important;
          border-color: #232838 !important;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary svg {
          color: #F1F5F9 !important;
          fill: #F1F5F9 !important;
        }
        [data-testid="stAlert"] {
          background: #161A26 !important;
          border-color: #282F42 !important;
          color: #E2E8F0 !important;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
          border-bottom-color: #232838 !important;
        }
        .stTabs [data-baseweb="tab"] {
          color: #9AA4B8 !important;
        }
        .stTabs [aria-selected="true"] {
          color: #FFFFFF !important;
        }

        /* Main Buttons, Icon Theme Button, Tooltips & Popover Trigger */
        [data-testid="stMain"] .stButton > button:not([data-testid="stBaseButton-primary"]):not([kind="primary"]),
        [data-testid="stMain"] .stDownloadButton > button,
        [data-testid="stMain"] [data-testid="stPopover"] > button,
        [data-testid="stMain"] [data-testid="stPopoverButton"] {
          background: #161A26 !important;
          border: 1px solid #2A3042 !important;
          color: #F1F5F9 !important;
        }
        [data-testid="stMain"] .stButton > button:not([data-testid="stBaseButton-primary"]):not([kind="primary"]):hover,
        [data-testid="stMain"] .stDownloadButton > button:hover,
        [data-testid="stMain"] [data-testid="stPopover"] > button:hover,
        [data-testid="stMain"] [data-testid="stPopoverButton"]:hover {
          background: rgba(241, 90, 41, 0.14) !important;
          border-color: #F15A29 !important;
          color: #FF8A65 !important;
        }
        .st-key-workspace_theme_toggle button {
          background: #161A26 !important;
          border: 1px solid #2E3548 !important;
          color: #FBBF24 !important;
        }
        .st-key-workspace_theme_toggle button:hover {
          background: rgba(251, 191, 36, 0.14) !important;
          border-color: #FBBF24 !important;
          color: #FDE68A !important;
        }
        [data-testid="stTooltipContent"],
        [data-baseweb="tooltip"] [data-baseweb="popover"] > div,
        [data-baseweb="tooltip"] > div {
          background: #181D2B !important;
          color: #F1F5F9 !important;
          border: 1px solid #2E3548 !important;
        }

        /* Segmented Control & Pills */
        [data-testid="stButtonGroup"] [role="radiogroup"] {
          background: #12151E !important;
          border-color: #262C3D !important;
          box-shadow: none !important;
        }
        [data-testid="stButtonGroup"] [role="radiogroup"] button[data-variant="segmented_control"],
        [data-testid="stButtonGroup"] button[data-variant="pills"] {
          color: #9AA4B8 !important;
        }
        [data-testid="stButtonGroup"] button[data-variant="pills"] {
          background: #161A26 !important;
          border-color: #2A3042 !important;
        }
        [data-testid="stButtonGroup"] [role="radiogroup"] button[data-variant="segmented_control"]:hover,
        [data-testid="stButtonGroup"] button[data-variant="pills"]:hover {
          background: rgba(241, 90, 41, 0.16) !important;
          color: #FF8A65 !important;
        }
        [data-testid="stButtonGroup"] [role="radiogroup"] button[data-variant="segmented_control"][data-selected="true"],
        [data-testid="stButtonGroup"] [role="radiogroup"] button[data-variant="segmented_control"][aria-checked="true"],
        [data-testid="stButtonGroup"] button[data-variant="pills"][data-selected="true"],
        [data-testid="stButtonGroup"] button[data-variant="pills"][aria-pressed="true"] {
          background: linear-gradient(135deg, #FF6D3F 0%, #E8471E 100%) !important;
          color: #FFFFFF !important;
          border-color: transparent !important;
          box-shadow: 0 4px 12px rgba(241, 90, 41, 0.35) !important;
        }

        /* BaseWeb Inputs, Selects, Dropdowns, Popovers, Dialogs */
        [data-baseweb="select"] > div,
        [data-baseweb="select"] > div > div,
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"],
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input,
        [data-testid="stDateInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-testid="stFileUploaderDropzone"] {
          background-color: #161A26 !important;
          border-color: #2A3042 !important;
          color: #F3F5F9 !important;
        }
        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        [data-baseweb="select"] input,
        [data-baseweb="input"] input,
        [data-baseweb="select"] svg {
          color: #F3F5F9 !important;
          fill: #9AA4B8 !important;
        }
        [data-baseweb="tag"] {
          background-color: rgba(241, 90, 41, 0.2) !important;
          color: #FFD0C0 !important;
        }
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [data-testid="stPopoverBody"],
        [data-baseweb="menu"],
        [role="listbox"],
        [data-testid="stDialog"] [role="dialog"] {
          background-color: #141822 !important;
          border: 1px solid #2A3042 !important;
          color: #F3F5F9 !important;
        }
        [role="option"] {
          background-color: #141822 !important;
          color: #E2E8F0 !important;
        }
        [role="option"]:hover,
        [role="option"][aria-selected="true"] {
          background-color: #1E2436 !important;
          color: #FFFFFF !important;
        }
        [data-testid="stNumberInput"] button {
          background-color: #1D2231 !important;
          color: #E2E8F0 !important;
          border-color: #2A3042 !important;
        }
        [data-testid="stCheckbox"] label p,
        [data-testid="stToggle"] label p,
        [data-testid="stRadio"] label p {
          color: #E2E8F0 !important;
        }
        hr { border-color: #232838 !important; }

        /* DataFrames: deep dark surface + smart hue-preserving canvas inversion */
        [data-testid="stDataFrame"] {
          background: #12151E !important;
          border-color: #232838 !important;
        }
        [data-testid="stDataFrame"] canvas {
          filter: invert(0.925) hue-rotate(180deg) contrast(0.96);
        }

        /* Segmented Bar, Ranking List, Podium, Ticker Chips */
        .sv-segbar-track { background: #1A1F2E !important; }
        .sv-legend-left { color: #CBD5E1 !important; }
        .sv-rank-row { border-bottom-color: #1E2331 !important; }
        .sv-rank-row:hover { background: rgba(241, 90, 41, 0.1) !important; }
        .sv-mono-avatar {
          background: #1B2030 !important;
          border-color: #2A3042 !important;
          color: #F1F5F9 !important;
        }
        .sv-pill.pos { background: rgba(16, 185, 129, 0.16) !important; color: #34D399 !important; }
        .sv-pill.neg { background: rgba(239, 68, 68, 0.16) !important; color: #F87171 !important; }
        .sv-pill.neu { background: #1E2434 !important; color: #CBD5E1 !important; }
        .sv-podium-avatar {
          background: #1B2030 !important;
          border-color: #2A3042 !important;
          color: #F8FAFC !important;
        }
        .sv-podium-badge {
          background: #F15A29 !important;
          border-color: #12151E !important;
        }
        .sv-podium-bar.rank-2 {
          background: linear-gradient(180deg, #272D3F 0%, #1B202E 100%) !important;
          border: 1px solid #323950;
        }
        .sv-podium-bar.rank-3 {
          background: linear-gradient(180deg, rgba(241, 90, 41, 0.25) 0%, rgba(241, 90, 41, 0.12) 100%) !important;
          color: #FF9470 !important;
          border-color: rgba(241, 90, 41, 0.38) !important;
        }
        .ticker {
          background: rgba(241, 90, 41, 0.16) !important;
          color: #FF9470 !important;
          border-color: rgba(241, 90, 41, 0.35) !important;
        }
        </style>
        """)


    st.html(
        """
        <script>
        (function() {
          // Stop browser auto-translate from corrupting Vietnamese UI, Material icon ligatures, and SVG chart tooltips
          document.documentElement.setAttribute('translate', 'no');
          document.documentElement.classList.add('notranslate');
          if (!document.querySelector('meta[name="google"][content="notranslate"]')) {
            const m = document.createElement('meta');
            m.name = 'google';
            m.content = 'notranslate';
            document.head.appendChild(m);
          }
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _inject_countup_runner() -> None:
    """No-op kept for API compatibility (avoids 680ms rerun stutter on every switch)."""
    return None


def render_top_bar(
    group: str,
    page_label: str,
    *,
    status_text: str = "HOSE · CafeF Dataset",
    alert_count: int = 0,
) -> None:
    """Render Verity V14-style floating top workspace bar."""
    alert_html = ""
    if alert_count > 0:
        alert_html = (
            f'<span class="sv-status-pill">'
            f'<span class="sv-dot-amber"></span>Cảnh báo'
            f'<span class="sv-alert-count">{alert_count}</span>'
            f'</span>'
        )
    st.html(f"""
    <div class="sv-topbar">
      <span class="sv-top-brand notranslate" translate="no">
        <span class="sv-top-brand-dot"></span>HOSE Analytics
      </span>
      <div class="sv-crumbs">
        <span>{escape(group)}</span>
        <span class="sv-crumb-sep">/</span>
        <span class="sv-crumb-active">{escape(page_label)}</span>
      </div>
      <div class="sv-top-meta">
        {alert_html}
        <span class="sv-status-pill">
          <span class="sv-dot-green"></span>{escape(status_text)}
        </span>
      </div>
    </div>
    """)


def render_page_header(
    section: str,
    title: str,
    description: str,
    *,
    eyebrow: str | None = None,
) -> None:
    """Render Verity V14 animated page header with coral pill eyebrow."""
    top_line = eyebrow or section
    st.html(f"""
    <div class="sv-page-header">
      <div class="sv-page-eyebrow">{escape(top_line)}</div>
      <h1 class="sv-page-title">{escape(title)}</h1>
      <div class="sv-page-subtitle">{escape(description)}</div>
    </div>
    """)


def render_hero_card(
    badge: str,
    headline: str,
    subtitle: str,
    *,
    chips: Sequence[tuple[str, str]] = (),
    progress_pct: float = 0.0,
    progress_label: str = "",
) -> None:
    """Render signature Dashboard V14 sunset-coral hero card with frosted glass stat chips."""
    count_attrs = _extract_countup_attrs(headline)
    chips_html = "".join(
        f"""
        <div class="sv-hero-chip">
          <div class="sv-hero-chip-label">{escape(lbl)}</div>
          <div class="sv-hero-chip-val"{_extract_countup_attrs(val)}>{escape(val)}</div>
        </div>
        """
        for lbl, val in chips
    )
    pct = max(0.0, min(100.0, float(progress_pct)))
    bar_html = ""
    if progress_pct > 0:
        lbl_html = (
            f'<div style="display:flex;justify-content:space-between;font-size:0.74rem;'
            f'color:rgba(255,255,255,0.86);margin-bottom:6px;position:relative;z-index:1;">'
            f'<span>{escape(progress_label)}</span><b>{pct:.0f}%</b></div>'
            if progress_label
            else ""
        )
        bar_html = f'{lbl_html}<div class="sv-hero-bar-wrap"><div class="sv-hero-bar-fill" style="width:{pct:.1f}%;"></div></div>'

    st.html(f"""
    <div class="sv-hero-card">
      <div class="sv-hero-top">
        <span class="sv-hero-badge">
          <span class="sv-kpi-ic notranslate" translate="no" aria-hidden="true" style="font-size:15px;">bolt</span>{escape(badge)}
        </span>
      </div>
      <div class="sv-hero-main">
        <div>
          <div class="sv-hero-val"{count_attrs}>{escape(headline)}</div>
          <div class="sv-hero-sub">{escape(subtitle)}</div>
        </div>
        <div class="sv-hero-chips">{chips_html}</div>
      </div>
      {bar_html}
    </div>
    """)
    _inject_countup_runner()


def render_section_heading(
    title: str,
    caption: str | None = None,
    *,
    stat: str | None = None,
) -> None:
    """Render clean card heading with optional coral-tinted headline stat badge."""
    cap_html = f'<div class="sv-card-caption">{escape(caption)}</div>' if caption else ""
    stat_html = f'<div class="sv-card-stat">{escape(stat)}</div>' if stat else ""
    st.html(f"""
    <div class="sv-card-head">
      <div>
        <div class="sv-card-title">{escape(title)}</div>
        {cap_html}
      </div>
      {stat_html}
    </div>
    """)


def render_kpi_grid(cards: Sequence[dict[str, Any]]) -> None:
    """Render responsive Verity V14 KPI strip with staggered motion and live count-up."""
    cols_cls = " cols-3" if len(cards) == 3 else ""
    items_html: list[str] = []
    for card in cards:
        raw_variant = str(card.get("variant", ""))
        variant = f" {raw_variant}" if raw_variant in {"coral", "mint", "emerald"} else ""
        icon_key = str(card.get("icon", "layers"))
        ic_name, ic_bg, ic_fg = _KPI_ICON_META.get(icon_key, _KPI_ICON_META["layers"])
        delta_tone = str(card.get("delta_tone", "neu"))
        if icon_key == "trending" and delta_tone == "neg":
            ic_name, ic_bg, ic_fg = ("trending_down", "#FEF2F2", "#DC2626")
        label = escape(str(card.get("label", "")))
        value_raw = str(card.get("value", "—"))
        value_esc = escape(value_raw)
        count_attrs = _extract_countup_attrs(value_raw)
        delta = card.get("delta")
        caption = escape(str(card.get("caption", "")))
        delta_cls = {
            "pos": "sv-delta-pos",
            "neg": "sv-delta-neg",
            "neu": "sv-delta-neu",
        }.get(delta_tone, "sv-delta-neu")
        delta_html = f'<span class="{delta_cls}">{escape(str(delta))}</span>' if delta else ""
        cap_html = f'<span>{caption}</span>' if caption else ""
        items_html.append(f"""
        <div class="sv-kpi-card{variant}">
          <div class="sv-kpi-top">
            <span>{label}</span>
            <span class="sv-kpi-ic-chip" style="background:{ic_bg};color:{ic_fg};">
              <span class="sv-kpi-ic notranslate" translate="no" aria-hidden="true">{ic_name}</span>
            </span>
          </div>
          <div class="sv-kpi-value"{count_attrs}>{value_esc}</div>
          <div class="sv-kpi-foot">{delta_html}{cap_html}</div>
        </div>
        """)
    st.html(f'<div class="sv-kpi-grid{cols_cls}">{"".join(items_html)}</div>')
    _inject_countup_runner()


def render_segmented_bar(
    segments: Sequence[tuple[str, float, str]],
    legend_rows: Sequence[tuple[str, str, str]],
) -> None:
    """Render animated multi-segment progress bar with 2-column dot legend."""
    total = sum(max(0.0, float(v)) for _, v, _ in segments) or 1.0
    parts = []
    for idx, (name, val, color) in enumerate(segments):
        pct = max(0.0, float(val)) / total * 100.0
        if pct <= 0:
            continue
        parts.append(
            f'<div class="sv-segbar-part" title="{escape(name)}: {pct:.1f}%" '
            f'style="width:{pct:.2f}%;background:{color};animation-delay:{0.06 * idx:.2f}s;"></div>'
        )
    legends = []
    for label, value_text, dot_color in legend_rows:
        legends.append(f"""
        <div class="sv-legend-row">
          <div class="sv-legend-left">
            <span class="sv-legend-dot" style="background:{dot_color};"></span>
            <span>{escape(label)}</span>
          </div>
          <span class="sv-legend-val">{escape(value_text)}</span>
        </div>
        """)
    st.html(f"""
    <div class="sv-segbar-track">{"".join(parts)}</div>
    <div class="sv-legend-grid">{"".join(legends)}</div>
    """)


def render_ranking_list(rows: Sequence[dict[str, Any]]) -> None:
    """Render staggered animated ranked list with coral #1 highlight."""
    html_rows: list[str] = []
    for idx, row in enumerate(rows, start=1):
        code = escape(str(row.get("code", "")))
        title = escape(str(row.get("title", code)))
        subtitle = escape(str(row.get("subtitle", "")))
        badge = escape(str(row.get("badge", "")))
        tone = str(row.get("tone", "neu"))
        metric = escape(str(row.get("metric", "")))
        top_cls = " top1" if idx == 1 else ""
        pill_cls = tone if tone in {"pos", "neg", "neu"} else "neu"
        badge_html = f'<span class="sv-pill {pill_cls}">{badge}</span>' if badge else ""
        html_rows.append(f"""
        <div class="sv-rank-row">
          <div class="sv-rank-left">
            <span class="sv-rank-num">{idx}</span>
            <div class="sv-mono-avatar{top_cls}">{code[:4]}</div>
            <div style="min-width:0;">
              <div class="sv-rank-title">{title}</div>
              <div class="sv-rank-sub">{subtitle}</div>
            </div>
          </div>
          <div class="sv-rank-right">
            {badge_html}
            <span class="sv-rank-metric">{metric}</span>
          </div>
        </div>
        """)
    st.html(f'<div class="sv-rank-list">{"".join(html_rows)}</div>')


def render_podium(entries: Sequence[dict[str, Any]]) -> None:
    """Render 3-column animated podium (#2 obsidian, #1 coral gradient, #3 soft peach)."""
    if len(entries) < 3:
        render_ranking_list(entries)
        return
    ordered = [(2, entries[1], "rank-2", ""), (1, entries[0], "rank-1", " first"), (3, entries[2], "rank-3", "")]
    cols_html: list[str] = []
    for rank, item, bar_cls, av_cls in ordered:
        code = escape(str(item.get("code", "")))
        name = escape(str(item.get("title", code)))
        meta = escape(str(item.get("subtitle", "")))
        pill_val = escape(str(item.get("badge", "")))
        cols_html.append(f"""
        <div class="sv-podium-col">
          <div class="sv-podium-avatar{av_cls}">
            {code[:4]}
            <span class="sv-podium-badge">{rank}</span>
          </div>
          <div class="sv-podium-name">{name}</div>
          <div class="sv-podium-meta">{meta}</div>
          <div class="sv-podium-bar {bar_cls}">{pill_val}</div>
        </div>
        """)
    st.html(f'<div class="sv-podium">{"".join(cols_html)}</div>')


def render_attainment_table(rows: Sequence[dict[str, Any]], *, language: str = "vi") -> None:
    """Render clean coverage table with pure-CSS coral/emerald conic-gradient rings."""
    is_en = str(language).lower() == "en"
    col_ticker = "Ticker" if is_en else "Mã cổ phiếu"
    col_span = "Date range" if is_en else "Phạm vi phiên"
    col_obs = "Observations" if is_en else "Số quan sát"
    col_cov = "Coverage" if is_en else "Độ phủ"
    body_rows: list[str] = []
    for row in rows:
        code = escape(str(row.get("code", "")))
        subtitle = escape(str(row.get("subtitle", "")))
        col2 = escape(str(row.get("col2", "")))
        col3 = escape(str(row.get("col3", "")))
        pct = max(0.0, min(100.0, float(row.get("pct", 0.0))))
        stroke = "#F15A29" if pct >= 95 else ("#10B981" if pct >= 75 else "#F59E0B")
        body_rows.append(f"""
        <tr>
          <td style="padding:0.5rem 0.4rem;">
            <div style="display:flex;align-items:center;gap:10px;">
              <div class="sv-mono-avatar">{code[:4]}</div>
              <div>
                <div class="sv-rank-title">{code}</div>
                <div class="sv-rank-sub">{subtitle}</div>
              </div>
            </div>
          </td>
          <td style="padding:0.5rem 0.4rem;color:var(--sv-muted);font-variant-numeric:tabular-nums;">{col2}</td>
          <td style="padding:0.5rem 0.4rem;font-weight:700;color:var(--sv-ink);font-variant-numeric:tabular-nums;">{col3}</td>
          <td style="padding:0.5rem 0.4rem;text-align:right;">
            <div style="display:inline-grid;place-items:center;width:36px;height:36px;border-radius:50%;background:conic-gradient({stroke} {pct:.1f}%, var(--sv-border) 0);padding:3.5px;box-sizing:border-box;">
              <div style="width:100%;height:100%;border-radius:50%;background:var(--sv-surface);display:grid;place-items:center;font-size:0.62rem;font-weight:750;color:var(--sv-ink);font-variant-numeric:tabular-nums;">{pct:.0f}%</div>
            </div>
          </td>
        </tr>
        """)
    st.html(f"""
    <div style="overflow-x:auto;">
      <table style="width:100%;border-collapse:collapse;font-size:0.83rem;">
        <thead>
          <tr style="border-bottom:1px solid var(--sv-border);color:var(--sv-muted);font-size:0.74rem;text-align:left;">
            <th style="padding:0.55rem 0.4rem;font-weight:650;">{col_ticker}</th>
            <th style="padding:0.55rem 0.4rem;font-weight:650;">{col_span}</th>
            <th style="padding:0.55rem 0.4rem;font-weight:650;">{col_obs}</th>
            <th style="padding:0.55rem 0.4rem;font-weight:650;text-align:right;">{col_cov}</th>
          </tr>
        </thead>
        <tbody>
          {"".join(body_rows)}
        </tbody>
      </table>
    </div>
    """)


def style_plotly_fig(
    fig: Any,
    *,
    height: int = 340,
    show_legend: bool = False,
    title: str | None = None,
) -> Any:
    """Apply Verity V14 luxury coral & obsidian aesthetic to any Plotly figure."""
    layout_kwargs: dict[str, Any] = dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, sans-serif", color="#14151A", size=12),
        showlegend=show_legend,
        margin=dict(l=8, r=8, t=34 if title else 12, b=10),
        hoverlabel=dict(
            bgcolor="rgba(255, 255, 255, 0.98)",
            bordercolor="#F15A29",
            font=dict(color="#14151A", family="Inter, sans-serif", size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color="#475569"),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=14, color="#14151A", family="Inter, sans-serif"),
            x=0,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="#E8EAF0",
        tickfont=dict(color="#64748B", size=11),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#F1F3F8",
        zeroline=False,
        tickfont=dict(color="#64748B", size=11),
    )
    return fig


def render_empty_panel(title: str, description: str) -> None:
    """Render clean bordered empty state card."""
    with st.container(border=True):
        st.markdown(f"**{escape(title)}**")
        st.caption(description)
