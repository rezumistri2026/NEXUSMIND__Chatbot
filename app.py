import base64
import urllib.parse
import html
import io
import json
import os
import random
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from groq import Groq
from PIL import Image, ImageFilter

# ------------------------------------------------------------------ logo background remover
def make_logo_png(path: str, dark: bool, max_width: int = 900, pad: int = 14, strip_text: bool = False) -> str:
    """Return a base64 PNG string with the paper background removed."""
    img = Image.open(path).convert("RGB")
    w, h = img.size

    # 1) Estimate the (slightly uneven) background colour per channel.
    scale = 8
    small = img.resize((max(w // scale, 1), max(h // scale, 1)), Image.LANCZOS)
    channels = []
    for ch in small.split():
        ch = ch.filter(ImageFilter.MaxFilter(25)).filter(ImageFilter.GaussianBlur(5))
        channels.append(np.asarray(ch.resize((w, h), Image.BILINEAR), dtype=np.float32))
    bg = np.maximum(np.stack(channels, axis=2), 1.0)

    # 2) Anything darker than the background becomes "ink" (alpha).
    px = np.asarray(img, dtype=np.float32)
    alpha = np.clip(((bg - px) / bg).max(axis=2), 0, 1)
    alpha = np.clip((alpha - 0.03) * 1.4, 0, 1)
    a3 = alpha[..., None]

    # 3) Recover the ink colour (un-blend from the background).
    rgb = np.where(a3 > 0.02, (px - bg * (1 - a3)) / np.maximum(a3, 0.05), px)
    rgb = np.clip(rgb, 0, 255)

    if dark:
        # Lighten ink so grey text and thin lines stay readable on dark backgrounds.
        rgb = rgb * 0.65 + 255 * 0.35
        gated = np.clip((alpha - 0.10) / 0.90, 0, 1)  # drop faint background noise first
        alpha = np.clip(np.power(gated, 0.65) * 1.5, 0, 1)

    out = np.dstack([rgb, alpha * 255]).astype(np.uint8)
    im = Image.fromarray(out, "RGBA")

    # 4) Trim empty margins.
    ys, xs = np.where(alpha > 0.15)
    if len(xs):
        box = (
            max(int(xs.min()) - pad, 0),
            max(int(ys.min()) - pad, 0),
            min(int(xs.max()) + pad, w),
            min(int(ys.max()) + pad, h),
        )
        im = im.crop(box)

    if strip_text:
        # Cut off the printed name under the artwork (we show a styled title instead).
        rows = (np.asarray(im)[..., 3] > 51).sum(axis=1)
        lo, run_start = int(len(rows) * 0.6), None
        for y in range(lo, len(rows)):
            empty = rows[y] <= 2
            if empty and run_start is None:
                run_start = y
            if not empty and run_start is not None:
                if y - run_start >= 8:
                    im = im.crop((0, 0, im.width, run_start + 4))
                    break
                run_start = None

    if im.width > max_width:
        im = im.resize((max_width, int(im.height * max_width / im.width)), Image.LANCZOS)

    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "nexusmind_data.json"  # chat history + projects are saved here
load_dotenv(BASE_DIR / ".env", override=True, encoding="utf-8-sig")
if not os.getenv("GROQ_API_KEY") and (BASE_DIR / ".env.txt").exists():  # Notepad sometimes adds .txt
    load_dotenv(BASE_DIR / ".env.txt", override=True, encoding="utf-8-sig")

CSS = r"""
/* ===== NexusMind – ChatGPT-style theme =====
   Colours come from CSS variables injected by app.py (dark / light). */

html { font-size: 17px; }

.stApp {
    background: var(--bg);
    color: var(--text);
    font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
}

/* ---- Clean chrome ---- */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
[data-testid="stToolbarActions"], .stDeployButton { display: none !important; }
[data-testid="stHeader"], [data-testid="stToolbar"] { background: transparent !important; }
/* keep the sidebar open/close arrows always visible and readable */
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"] {
    visibility: visible !important; opacity: 1 !important; z-index: 1000002;
}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {
    display: flex !important;
}
[data-testid="stExpandSidebarButton"] button, [data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"] button, [data-testid="collapsedControl"] button {
    color: var(--text) !important; background: var(--surface) !important; border-radius: 10px !important;
}
[data-testid="stExpandSidebarButton"] svg, [data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg, [data-testid="collapsedControl"] svg {
    color: var(--text) !important; fill: currentColor !important;
}
[data-testid="stElementContainer"]:has(iframe[height="0"]) { display: none; }
.block-container { max-width: 880px; padding-top: 2.2rem; padding-bottom: 7rem; }

/* ---- Typography (bigger text) ---- */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { font-size: 1.08rem; line-height: 1.75; color: var(--text); }
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 { color: var(--text); font-weight: 600; letter-spacing: -0.01em; }
[data-testid="stWidgetLabel"] p, label p { color: var(--text) !important; font-size: 1rem !important; }
[data-testid="stMarkdownContainer"] code {
    background: var(--surface); color: var(--text); border-radius: 6px;
    padding: .15em .4em; font-size: .92em;
}
[data-testid="stMarkdownContainer"] pre,
[data-testid="stCode"] pre {
    background: var(--code-bg) !important; border: 1px solid var(--border);
    border-radius: 12px; padding: 1rem 1.1rem;
}
[data-testid="stMarkdownContainer"] pre code,
[data-testid="stCode"] pre code { background: transparent; padding: 0; color: var(--code-text); font-size: .95rem; }
hr { border-color: var(--border) !important; }

/* ---- Buttons (all) ---- */
[data-testid="stBaseButton-secondary"],
[data-testid="stBaseButton-secondaryFormSubmit"] {
    background: var(--surface) !important; color: var(--text) !important;
    border: 1px solid var(--border) !important; border-radius: 12px;
    font-weight: 500; font-size: 1rem; padding: .55rem 1.1rem;
    transition: background .15s ease, border-color .15s ease, transform .1s ease;
}
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stBaseButton-secondaryFormSubmit"]:hover {
    background: var(--hover) !important; border-color: var(--border-strong) !important; color: var(--text) !important;
}
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--btn-solid) !important; color: var(--btn-solid-text) !important;
    border: none !important; border-radius: 12px; font-weight: 600; font-size: 1rem; padding: .55rem 1.1rem;
}
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover { opacity: .88; }
[data-testid="stBaseButton-secondary"] p, [data-testid="stBaseButton-secondaryFormSubmit"] p,
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primaryFormSubmit"] p {
    color: inherit !important; font-size: 1rem;
}
[data-testid="stBaseButton-secondary"]:active, [data-testid="stBaseButton-primary"]:active { transform: scale(.98); }

/* ---- Sidebar ---- */
[data-testid="stSidebar"] { background: var(--sidebar); border-right: 1px solid var(--border); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1rem; }
.side-label {
    color: var(--sub); font-size: .8rem; font-weight: 600; letter-spacing: .06em;
    text-transform: uppercase; margin: 1.1rem 0 .3rem .4rem;
}
.side-empty { color: var(--sub); font-size: .95rem; margin: .1rem 0 .4rem .5rem; }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {
    background: transparent !important; border: none !important; justify-content: flex-start; text-align: left;
    width: 100%; padding: .5rem .8rem; border-radius: 10px; box-shadow: none;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover { background: var(--hover) !important; }
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: var(--surface) !important; color: var(--text) !important; border: none !important;
    justify-content: flex-start; text-align: left; width: 100%; padding: .5rem .8rem; font-weight: 500;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] p,
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: 1rem;
}
[class*="st-key-del_"] button { padding: .45rem .3rem !important; justify-content: center !important; color: var(--sub) !important; }
[class*="st-key-del_"] button:hover { color: #ff6b6b !important; }

/* ---- Chat messages ---- */
[data-testid="stChatMessage"] { background: transparent; padding: .6rem 0; gap: 0; }
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessageAvatarCustom"] { display: none !important; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--bubble); border-radius: 22px; padding: .75rem 1.2rem;
    width: fit-content; max-width: 80%; margin-left: auto; margin-bottom: .4rem;
}

/* ---- Chat input (floating pill, mic + send on the right) ---- */
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
    background: var(--bg) !important;
}
[data-testid="stChatInput"] {
    background: var(--input-bg); border: 1px solid var(--border); border-radius: 28px;
    box-shadow: 0 4px 20px rgba(0,0,0,.10); padding: .2rem .4rem;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--border-strong); }
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] textarea { background: transparent !important; border: none !important; box-shadow: none !important; }
[data-testid="stChatInput"] textarea { color: var(--text) !important; font-size: 1.08rem !important; caret-color: var(--text); }
[data-testid="stChatInput"] textarea::placeholder { color: var(--sub) !important; opacity: 1; }
[data-testid="stChatInput"] button {
    background: transparent !important; color: var(--text) !important; border-radius: 50%; border: none !important;
}
[data-testid="stChatInput"] button:hover { background: var(--hover) !important; }
[data-testid="stChatInput"] button svg { fill: currentColor !important; color: var(--text) !important; }
[data-testid="stChatInputSubmitButton"] { background: var(--btn-solid) !important; }
[data-testid="stChatInputSubmitButton"] svg { fill: var(--btn-solid-text) !important; color: var(--btn-solid-text) !important; }
[data-testid="stChatInput"] button:disabled { opacity: .3; }

/* ---- Text inputs & forms ---- */
[data-baseweb="input"] {
    background: var(--input-bg) !important; border: 1px solid var(--border) !important; border-radius: 12px !important;
}
[data-baseweb="input"] > div { background: transparent !important; }
[data-baseweb="input"]:focus-within { border-color: var(--border-strong) !important; }
.stTextInput input { color: var(--text) !important; font-size: 1.05rem !important; padding: .7rem .9rem; }
.stTextInput input::placeholder { color: var(--sub) !important; }
[data-testid="stForm"] { border: none !important; padding: 0 !important; background: transparent; }

/* ---- Cards (memes) ---- */
[class*="st-key-meme_"] {
    background: var(--surface); border: 1px solid var(--border) !important;
    border-radius: 18px; padding: 1rem 1rem .6rem; box-shadow: 0 6px 22px rgba(0,0,0,.10);
}
[class*="st-key-meme_"] img { border-radius: 12px; }
.meme-title { font-size: 1.15rem; font-weight: 600; color: var(--text); margin: 0 0 .6rem; line-height: 1.4; }
.meme-sub { color: var(--sub); font-size: .95rem; margin: .55rem 0 0; }

/* ---- Logo, hero & login ---- */
.nx-logo { display: block; margin: 0 auto; max-width: 100%; height: auto; user-select: none; }
.nx-logo.sidebar { width: 190px; margin: .2rem auto .8rem; }
.nx-logo.hero { width: min(380px, 80%); }
.nx-logo.login { width: min(320px, 80%); }
.nx-logo.small { width: 110px; margin: 0; }
.nx-logo.is-dark { filter: drop-shadow(0 0 22px rgba(120, 190, 255, .28)); }
.brand {
    font-weight: 800; letter-spacing: -0.02em; text-align: center; font-size: 1.7rem; line-height: 1.2;
    background: linear-gradient(90deg, #4aa8ff, #2dd4bf 55%, #a78bfa);
    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
    margin: .2rem 0 .8rem;
}
.brand-xl { font-size: 3rem; margin: 1rem 0 .4rem; }
[class*="st-key-like_"] button[data-testid="stBaseButton-primary"] {
    background: #e5254f !important; color: #fff !important; border: none !important;
}
.nx-wordmark { font-weight: 700; font-size: 1.5rem; color: var(--text); text-align: center; }

.hero { text-align: center; padding: 3vh 0 2.5rem; }
.hero h1 { font-size: 1.7rem; font-weight: 500; margin: .2rem 0 .3rem; color: var(--text); }
.hero p { color: var(--sub); font-size: 1.2rem; margin: 0; }

.login-head { text-align: center; margin: 4vh 0 1.5rem; }
.login-head h1 { font-size: 2.1rem; font-weight: 600; margin: 1.2rem 0 .4rem; color: var(--text); }
.login-head p { color: var(--sub); font-size: 1.1rem; margin: 0; }
.or-sep { display: flex; align-items: center; gap: .8rem; color: var(--sub); margin: 1rem 0; font-size: .95rem; }
.or-sep::before, .or-sep::after { content: ""; flex: 1; height: 1px; background: var(--border-strong); }
.st-key-google_btn button, .st-key-guest_btn button { width: 100%; padding: .75rem 1rem; font-size: 1.05rem; }
.st-key-google_btn button {
    background: var(--surface) !important; color: var(--text) !important;
    border: 1px solid var(--border-strong) !important; font-weight: 600;
}

.page-head { display: flex; align-items: center; gap: 1.1rem; margin-bottom: 1.2rem; }
.page-head h2 { margin: 0; font-size: 1.8rem; font-weight: 600; color: var(--text); }
.page-head p { margin: .15rem 0 0; color: var(--sub); font-size: 1.05rem; }

/* ---- Tables, bold text, links, quotes ---- */
[data-testid="stMarkdownContainer"] { color: var(--text); }
[data-testid="stMarkdownContainer"] strong,
[data-testid="stMarkdownContainer"] b,
[data-testid="stMarkdownContainer"] em,
[data-testid="stMarkdownContainer"] i,
[data-testid="stMarkdownContainer"] h5,
[data-testid="stMarkdownContainer"] h6 { color: var(--text); }
[data-testid="stMarkdownContainer"] a { color: #4aa8ff; }
[data-testid="stMarkdownContainer"] blockquote {
    border-left: 3px solid var(--border-strong); color: var(--sub); margin-left: 0; padding-left: 1rem;
}
[data-testid="stMarkdownContainer"] table {
    border-collapse: collapse; width: 100%; margin: .5rem 0 1rem; font-size: 1rem;
}
[data-testid="stMarkdownContainer"] th,
[data-testid="stMarkdownContainer"] td,
[data-testid="stMarkdownContainer"] th *,
[data-testid="stMarkdownContainer"] td * {
    color: var(--text) !important; background: transparent !important;
}
[data-testid="stMarkdownContainer"] th,
[data-testid="stMarkdownContainer"] td {
    border: 1px solid var(--border-strong) !important; padding: .65rem .85rem !important; text-align: left;
}
[data-testid="stMarkdownContainer"] th { background: var(--surface) !important; font-weight: 600; }

/* ---- Tabs, popover, expander ---- */
[data-baseweb="tab-list"] { gap: .5rem; }
[data-baseweb="tab"] { background: transparent !important; }
[data-baseweb="tab"] p { color: var(--sub) !important; font-size: 1.05rem; font-weight: 600; }
[data-baseweb="tab"][aria-selected="true"] p { color: var(--text) !important; }
[data-baseweb="tab-highlight"] { background: #4aa8ff !important; }
[data-baseweb="tab-border"] { background: var(--border) !important; }
[data-testid="stPopover"] button {
    background: var(--surface) !important; color: var(--text) !important;
    border: 1px solid var(--border) !important; border-radius: 12px;
}
[data-testid="stPopover"] button p { color: inherit !important; }
[data-testid="stPopoverBody"] { background: var(--sidebar) !important; border: 1px solid var(--border); border-radius: 14px; }
[data-testid="stExpander"] { border: 1px solid var(--border) !important; border-radius: 12px; background: transparent; }
[data-testid="stExpander"] summary p { color: var(--text) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--sub) !important; }

/* ---- Alerts & scrollbar ---- */
[data-testid="stAlert"] { border-radius: 12px; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 10px; border: 2px solid transparent; background-clip: content-box; }
"""

GLASS_CSS = r"""
/* =====================================================================
   GLASS THEME (purple, translucent, floating orb logo)
   Appended after the base CSS, so everything here wins.
   ===================================================================== */
html, body { background: #1a0f33; }
.stApp { background: var(--scene) center / cover no-repeat fixed, var(--bg) !important; }
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"],
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
    background: transparent !important;
}

/* ---- sidebar: frosted glass ---- */
[data-testid="stSidebar"] {
    background: var(--sidebar) !important;
    backdrop-filter: blur(28px) saturate(150%); -webkit-backdrop-filter: blur(28px) saturate(150%);
    border-right: 1px solid var(--border) !important;
    box-shadow: 0 0 70px rgba(10, 0, 30, .28);
}
[data-testid="stSidebar"] > div, [data-testid="stSidebarContent"], [data-testid="stSidebarUserContent"] {
    background: transparent !important;
}

/* ---- main area: transparent, content sits straight on the scene ---- */
[data-testid="stMain"] .block-container, [data-testid="stMainBlockContainer"] {
    max-width: 960px; margin: 0 auto; padding: 1.4rem 2rem 9rem; background: transparent;
}
[data-testid="stBottomBlockContainer"] { max-width: 880px !important; margin: 0 auto; padding-bottom: 1.4rem; }
[data-testid="stImage"] img { border-radius: 18px; border: 1px solid var(--border); box-shadow: 0 12px 40px rgba(10,0,30,.4); }

/* ---- buttons ---- */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--btn-solid) !important; color: var(--btn-solid-text) !important;
    box-shadow: 0 6px 22px rgba(140, 80, 255, .38);
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
    opacity: 1; filter: brightness(1.12);
}
[data-testid="stDownloadButton"] button {
    background: var(--surface) !important; color: var(--text) !important;
    border: 1px solid var(--border) !important; border-radius: 999px !important; font-weight: 500;
    padding: .45rem 1.1rem;
}
[data-testid="stDownloadButton"] button:hover { background: var(--hover) !important; border-color: var(--border-strong) !important; }
[data-testid="stDownloadButton"] button p { color: inherit !important; }
[data-testid="stDownloadButton"] button:disabled { opacity: .45; }

/* ---- sidebar items ---- */
.side-brand { display: flex; align-items: center; gap: .75rem; margin: .4rem 0 1.2rem .2rem; }
.brand-side { font-size: 1.55rem; margin: 0; text-align: left; }
.side-label { margin-top: 1.3rem; }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] { border-radius: 12px; }
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    background: linear-gradient(90deg, rgba(185, 138, 255, .30), rgba(185, 138, 255, .08)) !important;
    border: 1px solid var(--border) !important; box-shadow: none !important; border-radius: 12px;
}
.st-key-new_chat_btn button {
    background: var(--surface) !important; border: 1px solid var(--border-strong) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .1);
}
.st-key-profile_card {
    margin-top: 1.4rem; padding: .9rem; border-radius: 18px;
    background: var(--surface); border: 1px solid var(--border);
}
.st-key-profile_card button { border: 1px solid var(--border) !important; }
.who { font-size: 1.05rem; font-weight: 600; color: var(--text); margin: 0 0 .1rem; }
.who-sub { font-size: .82rem; color: var(--sub); margin: 0 0 .6rem; }

/* ---- top bar (model pill, project, configuration, export) ---- */
.st-key-topbar { margin-bottom: .4rem; }
.st-key-model [data-baseweb="select"] > div {
    background: var(--surface) !important; border: 1px solid var(--border) !important;
    border-radius: 999px !important; min-height: 2.5rem;
}
.st-key-model [data-baseweb="select"] * { color: var(--text) !important; fill: var(--text) !important; }
.st-key-topbar [data-testid="stPopover"] button, .st-key-topbar [data-testid="stDownloadButton"] button {
    border-radius: 999px !important; width: 100%;
}
[data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul {
    background: var(--solid) !important;
}
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: var(--text) !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background: var(--hover) !important; }
[data-testid="stPopoverBody"] {
    background: var(--solid) !important; backdrop-filter: blur(20px);
    border: 1px solid var(--border-strong); box-shadow: 0 20px 60px rgba(10, 0, 30, .5);
}
[data-testid="stToggle"] p, [data-testid="stCheckbox"] p { color: var(--text) !important; }

/* ---- chat ---- */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    border: 1px solid var(--border);
}
[data-testid="stChatInput"] {
    background: var(--input-bg); border: 1px solid var(--border-strong); border-radius: 26px;
    backdrop-filter: blur(22px) saturate(140%); -webkit-backdrop-filter: blur(22px) saturate(140%);
    box-shadow: 0 10px 40px rgba(10, 0, 30, .35), inset 0 1px 0 rgba(255, 255, 255, .08);
    padding: .45rem .6rem;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--accent); box-shadow: 0 10px 40px rgba(10, 0, 30, .35), 0 0 0 3px rgba(185, 138, 255, .22); }
[data-testid="stChatInputSubmitButton"] { background: var(--btn-solid) !important; box-shadow: 0 4px 16px rgba(140, 80, 255, .5); }
[data-testid="stChatInputSubmitButton"] svg { fill: #fff !important; color: #fff !important; }

/* ---- accents: links, tabs, brand ---- */
[data-testid="stMarkdownContainer"] a { color: var(--accent); }
[data-baseweb="tab-highlight"] { background: var(--accent) !important; }
.brand {
    background: linear-gradient(90deg, #d9b8ff, #a77bff 50%, #7cc4ff);
    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
}
[data-testid="stExpander"] { background: var(--surface); }
::selection { background: rgba(185, 138, 255, .4); }

/* ---- floating orb logo ---- */
.nx-orb-wrap {
    --s: 100px; --amp: 14px; position: relative; flex: none;
    width: var(--s); height: calc(var(--s) + var(--amp) * 2 + 8px); margin: 0 auto;
}
.nx-orb-wrap.o-xl { --s: 108px; --amp: 15px; }
.nx-orb-wrap.o-lg { --s: 92px; --amp: 13px; }
.nx-orb-wrap.o-md { --s: 54px; --amp: 6px; margin: 0; }
.nx-orb-wrap.o-sm { --s: 40px; --amp: 4px; margin: 0; }
.nx-orb {
    position: absolute; left: 0; top: var(--amp); width: var(--s); height: var(--s); border-radius: 50%;
    background: radial-gradient(circle at 34% 26%, rgba(255, 255, 255, .95) 0 3%, #f1d6ff 9%, #b985ff 28%, #7a3fe0 56%, #3b1a8c 82%, #22105c 100%);
    box-shadow:
        0 0 calc(var(--s) * .5) rgba(170, 105, 255, .55),
        0 0 calc(var(--s) * 1.1) rgba(120, 70, 255, .28),
        inset calc(var(--s) * -.07) calc(var(--s) * -.1) calc(var(--s) * .28) rgba(30, 200, 255, .45),
        inset calc(var(--s) * .05) calc(var(--s) * .06) calc(var(--s) * .18) rgba(255, 255, 255, .35);
    animation: nxfloat 4.2s ease-in-out infinite;
}
.nx-orb::after {
    content: ""; position: absolute; inset: 0; border-radius: 50%;
    background: radial-gradient(circle at 70% 88%, rgba(80, 200, 255, .55), transparent 46%); mix-blend-mode: screen;
}
.nx-orb-wrap.pink .nx-orb { filter: hue-rotate(55deg) saturate(1.2); }
.nx-orb-shadow {
    position: absolute; left: 50%; bottom: 0; width: calc(var(--s) * .72); height: calc(var(--s) * .12);
    transform: translateX(-50%); border-radius: 50%; filter: blur(3px);
    background: radial-gradient(ellipse, rgba(150, 90, 255, .5), transparent 70%);
    animation: nxshadow 4.2s ease-in-out infinite;
}
@keyframes nxfloat { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(calc(var(--amp) * -1)); } }
@keyframes nxshadow { 0%, 100% { transform: translateX(-50%) scale(1); opacity: .9; } 50% { transform: translateX(-50%) scale(.7); opacity: .45; } }
@media (prefers-reduced-motion: reduce) { .nx-orb, .nx-orb-shadow { animation: none; } }

/* ---- hero + quick actions ---- */
.hero { padding: 5vh 0 1rem; }
.hero .brand-xl { font-size: 2.6rem; margin: .8rem 0 .2rem; }
.hero h1 { font-size: 2.05rem; font-weight: 500; letter-spacing: -.01em; margin: .1rem 0 .5rem; }
.hero p { font-size: 1.08rem; }
[class*="st-key-chip_"] button {
    border-radius: 999px !important; padding: .4rem 1.05rem !important; font-size: .95rem !important;
    background: var(--surface) !important; border: 1px solid var(--border) !important;
}
[class*="st-key-chip_"] button:hover { border-color: var(--accent) !important; }
[class*="st-key-fcard_"] {
    background: var(--surface); border: 1px solid var(--border); border-radius: 18px; padding: 1rem 1rem .8rem;
    transition: border-color .18s ease, background-color .18s ease, box-shadow .18s ease;
}
[class*="st-key-fcard_"]:hover { border-color: var(--accent); background: var(--hover); box-shadow: 0 10px 30px rgba(120, 70, 255, .25); }
.fc-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: .8rem; }
.fc-ico {
    width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
    background: rgba(185, 138, 255, .18); border: 1px solid var(--border); color: var(--text);
}
.fc-tag { font-size: .75rem; color: var(--sub); padding: .22rem .65rem; border-radius: 999px; border: 1px solid var(--border); }
.fc-title { font-weight: 600; font-size: 1.08rem; color: var(--text); margin-bottom: .25rem; }
.fc-desc { font-size: .93rem; color: var(--sub); line-height: 1.5; margin-bottom: .6rem; min-height: 2.8em; }
[class*="st-key-fbtn_"] button { width: 100%; padding: .4rem .8rem !important; font-size: .92rem !important; border-radius: 12px; }

@media (max-width: 760px) {
    [data-testid="stMain"] .block-container, [data-testid="stMainBlockContainer"] {
        padding: 1rem 1rem 8rem;
    }
}
"""

MODEL = "openai/gpt-oss-20b"
MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
MODEL_NAMES = {"openai/gpt-oss-20b": "NexusMind Fast (gpt-oss 20B)",
               "openai/gpt-oss-120b": "NexusMind Pro (gpt-oss 120B)",
               "llama-3.3-70b-versatile": "NexusMind Llama 3.3 70B"}
MEME_URL = "https://meme-api.com/gimme/wholesomememes/6"

st.set_page_config(page_title="NexusMind", page_icon="✨", layout="wide", initial_sidebar_state="expanded")


# ------------------------------------------------------------------ saved data (chats + projects)
def load_db():
    try:
        return json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"users": {}}


def persist():
    """Save ONLY the signed-in Google account's data. Name/guest sessions are temporary and never written to disk."""
    key = st.session_state.get("account_id")
    if not key or key.startswith("temp:"):
        return
    try:
        on_disk = load_db()  # re-read, so two open sessions never overwrite each other's accounts
        on_disk.setdefault("users", {})[key] = st.session_state.db.get("users", {}).get(key, {"chats": {}, "projects": {}})
        DATA_FILE.write_text(json.dumps(on_disk, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as exc:
        st.toast(f"Couldn't save history: {exc}")


def user_data():
    users = st.session_state.db.setdefault("users", {})
    return users.setdefault(st.session_state.account_id or "temp:none", {"chats": {}, "projects": {}})


def attach_google_account(account):
    """Key the history by the verified Google e-mail (never by a typed name)."""
    email = (getattr(account, "email", None) or getattr(account, "sub", None) or "").strip().lower()
    display = getattr(account, "name", None) or email or "Google user"
    key = f"google:{email}"
    users = st.session_state.db.setdefault("users", {})
    if key not in users:
        # one-time move of the old name-keyed history, only for the owner
        owner = (os.getenv("OWNER_EMAIL") or "").strip().lower()
        first_google_user = not any(k.startswith("google:") for k in users)
        legacy = users.get(display)
        if legacy and ((owner and owner == email) or (not owner and first_google_user)):
            users[key] = users.pop(display)
    users.setdefault(key, {"chats": {}, "projects": {}})
    st.session_state.account_id = key
    st.session_state.user_name = display
    st.session_state.account_kind = "google"
    persist()


def start_temp_session(name):
    old = st.session_state.get("account_id")
    if old and old.startswith("temp:"):
        st.session_state.db.get("users", {}).pop(old, None)
    st.session_state.account_id = "temp:" + uuid.uuid4().hex
    st.session_state.user_name = name
    st.session_state.account_kind = "temp"


def save_current_chat():
    data = user_data()
    cid = st.session_state.chat_id
    if not cid:
        cid = uuid.uuid4().hex[:8]
        st.session_state.chat_id = cid
        first = next((m["content"] for m in st.session_state.messages if m["role"] == "user"), "New chat")
        title = " ".join(first.split())[:38] or "New chat"
        data["chats"][cid] = {"title": title, "messages": [], "project": st.session_state.active_project}
    chat = data["chats"][cid]
    chat["messages"] = list(st.session_state.messages)
    chat["updated"] = time.time()
    persist()


def new_chat(project=None):
    st.session_state.messages = []
    st.session_state.chat_id = None
    st.session_state.active_project = project
    st.session_state.page = "chat"


def open_chat(cid):
    chat = user_data()["chats"].get(cid)
    if chat:
        st.session_state.messages = list(chat["messages"])
        st.session_state.chat_id = cid
        st.session_state.active_project = chat.get("project")
        st.session_state.page = "chat"


def delete_chat(cid):
    user_data()["chats"].pop(cid, None)
    persist()
    if st.session_state.chat_id == cid:
        new_chat()


def create_project():
    name = " ".join((st.session_state.get("new_project_name") or "").split())
    if not name:
        return
    user_data()["projects"][uuid.uuid4().hex[:8]] = {"name": name[:40]}
    st.session_state.new_project_name = ""
    persist()
    st.toast(f"Project created: {name}")


def delete_project(pid):
    data = user_data()
    data["projects"].pop(pid, None)
    for chat in data["chats"].values():
        if chat.get("project") == pid:
            chat["project"] = None  # chats go back to Recent, nothing is lost
    if st.session_state.active_project == pid:
        st.session_state.active_project = None
    for key in [k for k in st.session_state.keys() if str(k).startswith("move_")]:
        del st.session_state[key]
    persist()


def move_chat(cid):
    choice = st.session_state.get(f"move_{cid}") or None
    chat = user_data()["chats"].get(cid)
    if chat:
        chat["project"] = choice
        st.session_state.active_project = choice
        persist()


# ------------------------------------------------------------------ memes + videos
def load_memes():
    try:
        res = requests.get(MEME_URL, timeout=6)
        st.session_state.memes_cache = res.json().get("memes", []) if res.status_code == 200 else []
    except Exception:
        st.session_state.memes_cache = []


YT_RE = re.compile(r"(?:youtu\.be/|youtube\.com/(?:watch\?v=|shorts/|embed/))([A-Za-z0-9_-]{11})")
REEL_HEADERS = {"User-Agent": "python:nexusmind.memereel:v1.0 (personal project)"}
REEL_SUBS = ["MemeVideos", "funny", "gifs", "Unexpected", "AnimalsBeingDerps", "memes", "wholesomememes", "reactiongifs"]
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".gif")
VIDEO_EXT = (".mp4", ".webm")


def video_item(title, url, link="", sub=""):
    """Turn a pasted/posted link into a reel item (or None if it isn't playable)."""
    url = (url or "").strip()
    match = YT_RE.search(url)
    if match:
        return {"title": title, "kind": "youtube", "src": f"https://www.youtube.com/embed/{match.group(1)}",
                "vid": match.group(1), "link": link or url, "sub": sub}
    if url.split("?")[0].lower().endswith(VIDEO_EXT):
        return {"title": title, "kind": "video", "src": url, "link": link or url, "sub": sub}
    return None


def reel_from_post(d):
    """Convert one Reddit post into a reel item: video, gif-as-video, youtube or image."""
    if d.get("over_18"):
        return None
    title = d.get("title", "")
    link = "https://www.reddit.com" + d.get("permalink", "")
    sub = d.get("subreddit", "")
    url = d.get("url_overridden_by_dest") or d.get("url") or ""
    media = ((d.get("secure_media") or d.get("media") or {}).get("reddit_video")) or {}
    preview = ((d.get("preview") or {}).get("reddit_video_preview")) or {}
    src = media.get("fallback_url") or preview.get("fallback_url")
    if src:
        return {"title": title, "kind": "video", "src": src, "link": link, "sub": sub}
    clean = url.split("?")[0].lower()
    if clean.endswith(".gifv"):
        return {"title": title, "kind": "video", "src": url.rsplit(".", 1)[0] + ".mp4", "link": link, "sub": sub}
    if clean.endswith(VIDEO_EXT):
        return {"title": title, "kind": "video", "src": url, "link": link, "sub": sub}
    item = video_item(title, url, link, sub)
    if item:
        return item
    if clean.endswith(IMAGE_EXT):
        return {"title": title, "kind": "image", "src": url, "link": link, "sub": sub}
    return None


def fetch_sub(sub):
    for host in ("www.reddit.com", "old.reddit.com"):
        try:
            res = requests.get(f"https://{host}/r/{sub}/hot.json", params={"limit": 50, "raw_json": 1},
                               headers=REEL_HEADERS, timeout=8)
            if res.status_code == 200:
                posts = res.json()["data"]["children"]
                return [i for i in (reel_from_post(p["data"]) for p in posts) if i]
        except Exception:
            continue
    return []


def fetch_memeapi(sub):
    """Backup source: meme-api.com serves Reddit images/gifs from its own server."""
    try:
        res = requests.get(f"https://meme-api.com/gimme/{sub}/20", timeout=8)
        memes = res.json().get("memes", []) if res.status_code == 200 else []
    except Exception:
        return []
    out = []
    for m in memes:
        url = m.get("url", "")
        if not m.get("nsfw") and url.split("?")[0].lower().endswith(IMAGE_EXT):
            out.append({"title": m.get("title", ""), "kind": "image", "src": url,
                        "link": m.get("postLink", ""), "sub": m.get("subreddit", sub)})
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fetch_reel(seed):
    with ThreadPoolExecutor(max_workers=8) as pool:
        batches = list(pool.map(fetch_sub, REEL_SUBS))
    items = [i for batch in batches for i in batch]
    if len(items) < 12:  # Reddit blocked or slow: top up from the backup source
        with ThreadPoolExecutor(max_workers=3) as pool:
            extra = list(pool.map(fetch_memeapi, ["memes", "wholesomememes", "funny"]))
        items += [i for batch in extra for i in batch]
    seen, unique = set(), []
    for item in items:
        if item["src"] not in seen:
            seen.add(item["src"])
            unique.append(item)
    random.Random(seed).shuffle(unique)
    return unique[:60]


REEL_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="referrer" content="no-referrer">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  *{box-sizing:border-box}
  html,body{margin:0;background:transparent;font-family:'Inter',Arial,sans-serif;overflow:hidden}
  .wrap{display:flex;justify-content:center}
  .feed{position:relative;width:min(440px,100%);height:%H%px;overflow-y:scroll;scroll-snap-type:y mandatory;
        border-radius:22px;background:#000;scrollbar-width:none;overscroll-behavior:contain;outline:none}
  .feed::-webkit-scrollbar{display:none}
  .slide{position:relative;height:%H%px;scroll-snap-align:start;scroll-snap-stop:always;display:flex;
         align-items:center;justify-content:center;background:#000;overflow:hidden}
  .slide video,.slide img,.slide iframe{width:100%;height:100%;object-fit:contain;border:0;background:#000}
  .shade{position:absolute;left:0;right:0;bottom:0;height:40%;pointer-events:none;
         background:linear-gradient(transparent,rgba(0,0,0,.8))}
  .meta{position:absolute;left:16px;right:78px;bottom:18px;color:#fff;pointer-events:none}
  .sub{font-weight:700;font-size:14px;opacity:.9;margin-bottom:6px}
  .title{font-size:16px;line-height:1.35;font-weight:600;display:-webkit-box;-webkit-line-clamp:3;
         -webkit-box-orient:vertical;overflow:hidden;text-shadow:0 1px 3px rgba(0,0,0,.7)}
  .actions{position:absolute;right:10px;bottom:22px;display:flex;flex-direction:column;gap:12px}
  .btn{width:46px;height:46px;border-radius:50%;border:0;background:rgba(255,255,255,.18);color:#fff;
       display:flex;align-items:center;justify-content:center;cursor:pointer;padding:0;
       backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px)}
  .btn:hover{background:rgba(255,255,255,.32)}
  .btn svg{width:23px;height:23px;fill:none;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
  .btn.on svg{fill:#ff3b5c;stroke:#ff3b5c}
  .count{position:absolute;top:12px;left:14px;z-index:5;color:#fff;font-size:13px;font-weight:600;
         background:rgba(0,0,0,.45);padding:4px 10px;border-radius:999px;pointer-events:none}
  .burst{position:absolute;left:50%;top:50%;width:110px;height:110px;margin:-55px 0 0 -55px;opacity:0;
         pointer-events:none;fill:#ff3b5c}
  .burst.go{animation:pop .7s ease-out}
  @keyframes pop{0%{opacity:0;transform:scale(.4)}25%{opacity:1;transform:scale(1.1)}100%{opacity:0;transform:scale(1.4)}}
  .msg{position:absolute;inset:0;display:none;align-items:center;justify-content:center;text-align:center;
       color:#cfcfcf;padding:0 36px;font-size:16px;line-height:1.5;background:#111}
  .end{display:flex;color:#fff;font-size:18px;font-weight:600}
  .loader{position:absolute;width:34px;height:34px;border:3px solid rgba(255,255,255,.25);
          border-top-color:#fff;border-radius:50%;animation:spin .8s linear infinite;pointer-events:none}
  @keyframes spin{to{transform:rotate(360deg)}}
</style></head>
<body>
<div class="wrap"><div class="feed" id="feed" tabindex="0">
  <div class="count" id="count"></div>
</div></div>
<script>
const items = %DATA%;
const H = %H%;
const feed = document.getElementById('feed');
const counter = document.getElementById('count');
let muted = true, active = -1, ticking = false;
let likes = {};
try { likes = JSON.parse(localStorage.getItem('nx_likes') || '{}'); } catch (e) {}
const saveLikes = () => { try { localStorage.setItem('nx_likes', JSON.stringify(likes)); } catch (e) {} };

const I = {
  heart:'<svg viewBox="0 0 24 24"><path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/></svg>',
  vol:'<svg viewBox="0 0 24 24"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>',
  mute:'<svg viewBox="0 0 24 24"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/></svg>',
  link:'<svg viewBox="0 0 24 24"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>',
  up:'<svg viewBox="0 0 24 24"><polyline points="18 15 12 9 6 15"/></svg>',
  down:'<svg viewBox="0 0 24 24"><polyline points="6 9 12 15 18 9"/></svg>'
};

function mk(tag, cls, html) { const e = document.createElement(tag); if (cls) e.className = cls; if (html) e.innerHTML = html; return e; }
function btn(icon, label, fn) { const b = mk('button', 'btn', icon); b.title = label; b.setAttribute('aria-label', label); b.addEventListener('click', e => { e.stopPropagation(); fn(b); }); return b; }
function go(delta) { feed.scrollBy({ top: delta * H, behavior: 'smooth' }); }

const slides = [];
items.forEach((it, i) => {
  const s = mk('section', 'slide');
  s.appendChild(mk('div', 'shade'));
  const meta = mk('div', 'meta');
  const sub = mk('div', 'sub'); sub.textContent = it.sub ? 'r/' + it.sub : '';
  const title = mk('div', 'title'); title.textContent = it.title || '';
  meta.append(sub, title); s.appendChild(meta);

  const actions = mk('div', 'actions');
  const like = btn(I.heart, 'Like', b => toggleLike(i));
  if (likes[it.src]) like.classList.add('on');
  actions.appendChild(like);
  if (it.kind === 'video') {
    const snd = btn(muted ? I.mute : I.vol, 'Sound', b => { muted = !muted; syncSound(); });
    snd.classList.add('snd'); actions.appendChild(snd);
  }
  if (it.link) actions.appendChild(btn(I.link, 'Open original post', () => window.open(it.link, '_blank', 'noopener')));
  actions.appendChild(btn(I.up, 'Previous', () => go(-1)));
  actions.appendChild(btn(I.down, 'Next', () => go(1)));
  s.appendChild(actions);

  const burst = mk('div', 'burst', I.heart.replace('<svg', '<svg width="110" height="110"'));
  s.appendChild(burst);
  const fail = mk('div', 'msg'); fail.textContent = "This one couldn't load. Scroll to the next.";
  s.appendChild(fail);
  s.addEventListener('dblclick', () => { if (!likes[it.src]) toggleLike(i); popBurst(i); });
  s._like = like; s._burst = burst; s._fail = fail; s._loader = null; s._media = null;
  feed.appendChild(s); slides.push(s);
});
const endSlide = mk('section', 'slide');
endSlide.appendChild(mk('div', 'msg end')).textContent = "You're all caught up. Press Refresh reel above for more.";
feed.appendChild(endSlide); slides.push(endSlide);

function popBurst(i) { const b = slides[i]._burst; b.classList.remove('go'); void b.offsetWidth; b.classList.add('go'); }
function toggleLike(i) {
  const it = items[i], s = slides[i];
  if (likes[it.src]) { delete likes[it.src]; s._like.classList.remove('on'); }
  else { likes[it.src] = 1; s._like.classList.add('on'); popBurst(i); }
  saveLikes();
}
function syncSound() {
  document.querySelectorAll('.snd').forEach(b => b.innerHTML = muted ? I.mute : I.vol);
  slides.forEach(s => { if (s._media && s._media.tagName === 'VIDEO') s._media.muted = muted; });
}

function mount(i, play) {
  const s = slides[i], it = items[i];
  if (!it || s._media) return;
  let el;
  if (it.kind === 'video') {
    el = document.createElement('video');
    el.loop = true; el.muted = muted; el.playsInline = true; el.preload = 'auto'; el.src = it.src;
    el.addEventListener('click', () => { el.paused ? el.play() : el.pause(); });
    el.addEventListener('waiting', () => showLoader(i, true));
    el.addEventListener('playing', () => showLoader(i, false));
    el.addEventListener('canplay', () => showLoader(i, false));
  } else if (it.kind === 'youtube') {
    if (!play) return;
    el = document.createElement('iframe');
    el.allow = 'autoplay; encrypted-media; picture-in-picture; fullscreen'; el.allowFullscreen = true;
    el.src = it.src + '?autoplay=1&mute=1&playsinline=1&loop=1&rel=0&playlist=' + it.vid;
  } else {
    el = document.createElement('img'); el.referrerPolicy = 'no-referrer'; el.src = it.src; el.draggable = false;
  }
  el.addEventListener('error', () => { s._fail.style.display = 'flex'; showLoader(i, false); });
  s.insertBefore(el, s.firstChild); s._media = el;
}
function unmount(i) {
  const s = slides[i];
  if (!s || !s._media) return;
  if (s._media.tagName === 'VIDEO') { s._media.pause(); s._media.removeAttribute('src'); s._media.load(); }
  s._media.remove(); s._media = null; showLoader(i, false);
}
function showLoader(i, on) {
  const s = slides[i];
  if (on && !s._loader) { s._loader = mk('div', 'loader'); s.appendChild(s._loader); }
  if (!on && s._loader) { s._loader.remove(); s._loader = null; }
}
function update() {
  ticking = false;
  const i = Math.max(0, Math.round(feed.scrollTop / H));
  if (i === active) return;
  active = i;
  slides.forEach((s, k) => {
    if (k >= items.length) return;
    const near = Math.abs(k - i) <= 1;
    if (!near) { unmount(k); return; }
    mount(k, k === i);
    if (items[k].kind === 'youtube' && k !== i) { unmount(k); return; }
    const m = s._media;
    if (m && m.tagName === 'VIDEO') {
      if (k === i) { m.muted = muted; const p = m.play(); if (p && p.catch) p.catch(() => {}); if (m.readyState < 3) showLoader(k, true); }
      else m.pause();
    }
  });
  counter.textContent = i < items.length ? (i + 1) + ' / ' + items.length : '';
}
feed.addEventListener('scroll', () => { if (!ticking) { ticking = true; requestAnimationFrame(update); } });
feed.addEventListener('click', () => feed.focus());
document.addEventListener('keydown', e => {
  if (e.key === 'ArrowDown' || e.key === 'PageDown' || e.key === 'j') { e.preventDefault(); go(1); }
  if (e.key === 'ArrowUp' || e.key === 'PageUp' || e.key === 'k') { e.preventDefault(); go(-1); }
  if (e.key === 'l') toggleLike(Math.min(active, items.length - 1));
});
update();
</script></body></html>
"""


def reel_view(items, height=720):
    payload = json.dumps(items).replace("</", "<\\/")
    page = REEL_HTML.replace("%DATA%", payload).replace("%H%", str(height))
    components.html(page, height=height + 12, scrolling=False)


def refresh_reel():
    st.session_state.reel_seed = st.session_state.get("reel_seed", 0) + 1


# ------------------------------------------------------------------ state
defaults = {
    "logged_in": False,
    "signed_out": False,
    "user_name": "Guest",
    "account_id": None,
    "account_kind": "temp",
    "dark_mode": True,
    "model": MODEL,
    "page": "chat",
    "messages": [],
    "chat_id": None,
    "active_project": None,
    "likes": {},
    "saved": [],
    "google_help": False,
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)
if "db" not in st.session_state:
    st.session_state.db = load_db()
if "memes_cache" not in st.session_state:
    load_memes()

# ------------------------------------------------------------------ theme
is_dark = st.session_state.dark_mode
def make_scene(dark: bool) -> str:
    """Purple mountain sky used as the page background (SVG, base64)."""
    if dark:
        sky = ("#1b1040", "#47287f", "#9559bd", "#e3a6cf")
        m = ("#6c4ca8", "#47317f", "#2a1a5a")
        cloud, co = "#f5c6e8", .32
    else:
        sky = ("#c9b3f3", "#dfc9f7", "#f5d2ec", "#fde7ea")
        m = ("#b59de0", "#9b84d3", "#8068c2")
        cloud, co = "#ffffff", .65
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 1000" preserveAspectRatio="xMidYMid slice">'
        '<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="{sky[0]}"/><stop offset=".45" stop-color="{sky[1]}"/>'
        f'<stop offset=".75" stop-color="{sky[2]}"/><stop offset="1" stop-color="{sky[3]}"/></linearGradient>'
        '<filter id="b"><feGaussianBlur stdDeviation="30"/></filter></defs>'
        '<rect width="1600" height="1000" fill="url(#g)"/>'
        f'<g filter="url(#b)" opacity="{co}" fill="{cloud}"><ellipse cx="260" cy="620" rx="330" ry="46"/>'
        '<ellipse cx="900" cy="560" rx="380" ry="40"/><ellipse cx="1400" cy="680" rx="300" ry="50"/>'
        '<ellipse cx="620" cy="760" rx="420" ry="44"/></g>'
        f'<path fill="{m[0]}" opacity=".92" d="M0 690 L170 560 L320 650 L520 440 L700 630 L880 520 L1080 660 L1270 480 L1450 640 L1600 560 V1000 H0Z"/>'
        f'<path fill="{m[1]}" opacity=".95" d="M0 800 L240 640 L420 760 L650 600 L900 780 L1150 620 L1380 760 L1600 650 V1000 H0Z"/>'
        f'<path fill="{m[2]}" d="M0 900 L260 790 L520 890 L800 800 L1080 900 L1340 810 L1600 890 V1000 H0Z"/>'
        '</svg>'
    )
    return base64.b64encode(svg.encode()).decode()


THEME = (
    {
        "bg": "#1a0f33", "sidebar": "rgba(24,12,46,.55)", "panel": "rgba(28,16,56,.42)",
        "surface": "rgba(255,255,255,.07)", "hover": "rgba(255,255,255,.14)",
        "bubble": "rgba(160,110,255,.24)", "input-bg": "rgba(255,255,255,.08)",
        "text": "#f4efff", "sub": "#bdb1da",
        "border": "rgba(255,255,255,.14)", "border-strong": "rgba(255,255,255,.30)",
        "btn-solid": "linear-gradient(135deg,#b46bff,#7a3ff0)", "btn-solid-text": "#ffffff",
        "code-bg": "rgba(12,6,30,.65)", "code-text": "#efe9ff", "solid": "#241447", "accent": "#b98aff",
    }
    if is_dark
    else {
        "bg": "#efe4fb", "sidebar": "rgba(255,255,255,.50)", "panel": "rgba(255,255,255,.42)",
        "surface": "rgba(255,255,255,.55)", "hover": "rgba(120,80,200,.12)",
        "bubble": "rgba(150,100,240,.20)", "input-bg": "rgba(255,255,255,.65)",
        "text": "#2a1850", "sub": "#6b5a94",
        "border": "rgba(90,50,160,.16)", "border-strong": "rgba(90,50,160,.32)",
        "btn-solid": "linear-gradient(135deg,#b46bff,#7a3ff0)", "btn-solid-text": "#ffffff",
        "code-bg": "rgba(255,255,255,.70)", "code-text": "#2a1850", "solid": "#f6eeff", "accent": "#7a3ff0",
    }
)
THEME["scene"] = 'url("data:image/svg+xml;base64,' + make_scene(is_dark) + '")'
variables = ";".join(f"--{k}:{v}" for k, v in THEME.items())
st.markdown(
    "<style>@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');"
    f":root{{{variables}}}\n{CSS}\n{GLASS_CSS}</style>",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ sidebar safety button
# If the sidebar is ever collapsed, this floating button always brings it back.
SIDEBAR_FIX = """<script>
(function () {
  const dark = %DARK%;
  let doc;
  try { doc = window.parent.document; } catch (e) { return; }
  const old = doc.getElementById('nx-menu');
  if (old) old.remove();
  const b = doc.createElement('button');
  b.id = 'nx-menu'; b.title = 'Open sidebar'; b.setAttribute('aria-label', 'Open sidebar');
  b.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>';
  b.style.cssText = 'position:fixed;top:12px;left:12px;z-index:1000003;width:42px;height:42px;border-radius:12px;'
    + 'display:none;align-items:center;justify-content:center;cursor:pointer;padding:0;'
    + 'border:1px solid ' + (dark ? 'rgba(255,255,255,.22)' : 'rgba(0,0,0,.2)') + ';'
    + 'background:' + (dark ? 'rgba(40,22,80,.85)' : 'rgba(255,255,255,.9)') + ';backdrop-filter:blur(12px);color:' + (dark ? '#f4efff' : '#2a1850');
  b.addEventListener('click', function () {
    const q = s => doc.querySelector(s);
    const el = q('[data-testid="stExpandSidebarButton"]') || q('[data-testid="stSidebarCollapsedControl"]')
            || q('[data-testid="collapsedControl"]');
    if (!el) return;
    (el.tagName === 'BUTTON' ? el : (el.querySelector('button') || el)).click();
  });
  doc.body.appendChild(b);
  function collapsed() {
    const sb = doc.querySelector('[data-testid="stSidebar"]');
    if (!sb) return false;
    if (sb.getAttribute('aria-expanded') === 'false') return true;
    return sb.getBoundingClientRect().right < 20;
  }
  function tick() {
    if (!doc.body.contains(b)) { clearInterval(timer); return; }
    b.style.display = collapsed() ? 'flex' : 'none';
  }
  const timer = setInterval(tick, 400);
  tick();
})();
</script>"""
components.html(SIDEBAR_FIX.replace("%DARK%", "true" if is_dark else "false"), height=0)


# ------------------------------------------------------------------ logos
@st.cache_data(show_spinner=False)
def logo_b64(filename: str, dark: bool):
    stem = Path(filename).stem
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        path = BASE_DIR / (stem + ext)
        if path.exists():
            return make_logo_png(str(path), dark, strip_text=True)
    return None


def logo_html(filename: str, css_class: str) -> str:
    """Floating glass orb (replaces the picture logos)."""
    size = {"hero": "o-xl", "login": "o-lg", "sidebar": "o-sm", "small": "o-md"}.get(css_class, "o-lg")
    tint = " pink" if "logo2" in filename else ""
    return f'<div class="nx-orb-wrap {size}{tint}"><div class="nx-orb"></div><div class="nx-orb-shadow"></div></div>'


# ------------------------------------------------------------------ client
def clean_key(value):
    return (value or "").strip().strip("\"'").strip()


def find_key():
    key = clean_key(st.session_state.get("api_key_input"))
    if not key:
        key = clean_key(os.getenv("GROQ_API_KEY"))
    if not key:
        try:
            key = clean_key(st.secrets["GROQ_API_KEY"])
        except Exception:
            key = ""
    return key


def get_client():
    key = find_key()
    return Groq(api_key=key) if key else None


def transcribe(client, audio_file):
    result = client.audio.transcriptions.create(
        file=("voice.wav", audio_file.getvalue()),
        model="whisper-large-v3-turbo",
    )
    return getattr(result, "text", str(result))


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current weather and today's forecast for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name, e.g. Kolkata"}},
                       "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web for current information: news, prices, scores, recent events, anything after your training.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]

WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast", 45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle", 61: "Light rain", 63: "Rain", 65: "Heavy rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 80: "Rain showers", 81: "Rain showers",
    82: "Violent rain showers", 95: "Thunderstorm", 96: "Thunderstorm with hail", 99: "Thunderstorm with heavy hail",
}


def system_prompt():
    now = datetime.now().strftime("%A, %d %B %Y, %I:%M %p")
    return (
        "You are NexusMind, a helpful, friendly AI assistant. Use Markdown and fenced code blocks when useful. "
        f"The current date and time is {now}. "
        "You CAN get live information: call get_weather for the current weather in any city, and web_search for "
        "news, prices, scores or anything recent. Never say you have no internet access; use the tools instead."
    )


LIVE_WORDS = ("weather", "temperature", "forecast", "news", "today", "tonight", "tomorrow", "latest",
              "current", "right now", "price", "stock", "score", "match", "who won", "trending",
              "search", "look up", "rain", "202")


def needs_live_info(text):
    t = (text or "").lower()
    return any(word in t for word in LIVE_WORDS)


def tool_weather(city):
    try:
        geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                           params={"name": city, "count": 1}, timeout=8).json()
        place = (geo.get("results") or [None])[0]
        if not place:
            return f"Couldn't find a place called {city}."
        data = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto", "forecast_days": 1,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        }, timeout=8).json()
        cur, day = data["current"], data.get("daily", {})
        return json.dumps({
            "place": f"{place['name']}, {place.get('admin1', '')}, {place.get('country', '')}",
            "observed_at": cur.get("time"),
            "condition": WEATHER_CODES.get(cur.get("weather_code"), "Unknown"),
            "temperature_c": cur.get("temperature_2m"),
            "feels_like_c": cur.get("apparent_temperature"),
            "humidity_percent": cur.get("relative_humidity_2m"),
            "wind_kmh": cur.get("wind_speed_10m"),
            "precipitation_mm": cur.get("precipitation"),
            "today_high_c": (day.get("temperature_2m_max") or [None])[0],
            "today_low_c": (day.get("temperature_2m_min") or [None])[0],
            "chance_of_rain_percent": (day.get("precipitation_probability_max") or [None])[0],
        })
    except Exception as exc:
        return f"Weather lookup failed: {exc}"


def tool_search(query):
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
    except ImportError:
        return "Web search isn't installed. Tell the user to run: python -m pip install ddgs"
    try:
        results = DDGS().text(query, max_results=5)
    except Exception as exc:
        return f"Search failed: {exc}"
    lines = [f"- {r.get('title')}: {r.get('body')} ({r.get('href')})" for r in (results or [])]
    return "\n".join(lines) or "No results found."


def run_tools(client, messages):
    """Let the model call weather / web search. Returns (messages, direct_answer_or_None)."""
    msgs = list(messages)
    for _ in range(3):
        try:
            resp = client.chat.completions.create(model=st.session_state.get("model", MODEL), messages=msgs, tools=TOOLS, tool_choice="auto")
        except Exception:
            return msgs, None  # tools unavailable: fall back to a normal streamed answer
        msg = resp.choices[0].message
        calls = getattr(msg, "tool_calls", None)
        if not calls:
            return msgs, (msg.content or None)
        msgs.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls],
        })
        for call in calls:
            try:
                args = json.loads(call.function.arguments or "{}")
            except Exception:
                args = {}
            if call.function.name == "get_weather":
                out = tool_weather(args.get("city", ""))
            elif call.function.name == "web_search":
                out = tool_search(args.get("query", ""))
            else:
                out = "Unknown tool."
            msgs.append({"role": "tool", "tool_call_id": call.id, "content": out})
    return msgs, None


def stream_reply(client, messages):
    extra = {"tools": TOOLS, "tool_choice": "none"} if any(m.get("role") == "tool" for m in messages) else {}
    stream = client.chat.completions.create(model=st.session_state.get("model", MODEL), messages=messages, stream=True, **extra)
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


# ------------------------------------------------------------------ google sign-in
def google_ready():
    try:
        return "auth" in st.secrets
    except Exception:
        return False


def google_user():
    try:
        user = st.user
        if getattr(user, "is_logged_in", False):
            return user
    except Exception:
        pass
    return None


def google_login():
    if google_ready():
        st.session_state.signed_out = False
        try:
            st.login()
        except Exception as exc:
            st.session_state.google_help = True
            st.session_state.google_error = str(exc)
    else:
        st.session_state.google_help = True


def guest_login():
    st.session_state.logged_in = True
    start_temp_session("Guest")


def logout():
    old = st.session_state.get("account_id")
    if old and old.startswith("temp:"):
        st.session_state.db.get("users", {}).pop(old, None)  # temporary chats vanish on log out
    st.session_state.account_id = None
    st.session_state.user_name = "Guest"
    st.session_state.logged_in = False
    st.session_state.signed_out = True
    st.session_state.messages = []
    st.session_state.chat_id = None
    st.session_state.active_project = None
    if google_user():
        try:
            st.logout()
        except Exception:
            pass


# ------------------------------------------------------------------ callbacks
IMG_DIR = BASE_DIR / "generated_images"
IMAGE_NOUNS = r"(image|images|picture|pictures|photo|photos|pic|pics|illustration|drawing|painting|wallpaper|logo|poster|portrait|artwork|sketch)"
IMAGE_VERBS = r"(generate|create|make|draw|paint|design|render|produce|show me|give me|sketch|imagine)"
IMAGE_TRIGGER = re.compile(
    r"^\s*(/image|/imagine|imagine\b|draw\b|paint\b|sketch\b)"
    r"|\b" + IMAGE_VERBS + r"\b.{0,30}\b" + IMAGE_NOUNS + r"\b",
    re.I,
)


def is_image_request(text):
    if st.session_state.get("image_mode"):
        return True
    text = text or ""
    if re.search(r"\b(prompt|code|script|function|explain|how to|how do)\b", text, re.I) and not text.lstrip().startswith("/"):
        return False
    return bool(IMAGE_TRIGGER.search(text))


def clean_image_subject(text):
    text = re.sub(r"^\s*(/image|/imagine)\s*", "", text or "", flags=re.I)
    text = re.sub(r"^\s*(please\s+)?(generate|create|make|draw|paint|design|render|produce|show me|give me)\s+(me\s+)?(an?\s+|the\s+)?"
                  + IMAGE_NOUNS + r"\s*(of|showing|with|about)?\s*", "", text, flags=re.I)
    text = text.strip()
    if text.lower().startswith(("for ", "to ")):
        text = "a " + text
    return text or "a beautiful glowing purple orb floating above misty mountains"


BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "image/*,*/*;q=0.8",
}


def hf_token():
    tok = clean_key(st.session_state.get("hf_token_input")) or clean_key(os.getenv("HF_TOKEN")) \
        or clean_key(os.getenv("HUGGINGFACE_API_KEY"))
    if not tok:
        try:
            tok = clean_key(st.secrets["HF_TOKEN"])
        except Exception:
            tok = ""
    return tok


def _hf(prompt):
    """Fast path (about 5-15 s): FLUX.1-schnell through Hugging Face with your free token."""
    token = hf_token()
    if not token:
        raise RuntimeError("no Hugging Face token set")
    try:
        from huggingface_hub import InferenceClient
    except ImportError:
        raise RuntimeError("run: python -m pip install huggingface_hub")
    client = InferenceClient(api_key=token, timeout=60)
    img = client.text_to_image(prompt, model="black-forest-labs/FLUX.1-schnell")
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _pollinations(prompt):
    seed = random.randint(1, 999999)
    q = urllib.parse.quote(prompt, safe="")
    last = "no answer"
    for base in ("https://image.pollinations.ai/prompt/",):
        try:
            r = requests.get(f"{base}{q}?width=768&height=768&seed={seed}&nologo=true",
                             headers=BROWSER_HEADERS, timeout=90)
        except Exception as exc:
            last = f"could not connect ({exc.__class__.__name__})"
            continue
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
            return r.content
        last = f"status {r.status_code}"
        if r.status_code in (402, 429):
            last += " (free limit: about one picture every 45 seconds)"
    raise RuntimeError(last)


def _horde(prompt):
    """Backup: Stable Horde (free community GPUs, anonymous key). Slower: queue can take 1-3 minutes."""
    head = {"apikey": "0000000000", "Client-Agent": "nexusmind:1.0:local"}
    r = requests.post(
        "https://aihorde.net/api/v2/generate/async",
        json={"prompt": prompt, "params": {"width": 512, "height": 512, "steps": 25, "n": 1},
              "nsfw": False, "censor_nsfw": True},
        headers=head, timeout=30,
    )
    if r.status_code not in (200, 202):
        raise RuntimeError(f"status {r.status_code}: {r.text[:120]}")
    rid = r.json()["id"]
    for _ in range(70):
        time.sleep(3)
        chk = requests.get(f"https://aihorde.net/api/v2/generate/check/{rid}", headers=head, timeout=30).json()
        if chk.get("done"):
            break
    else:
        raise RuntimeError("the free queue is busy right now")
    gen = requests.get(f"https://aihorde.net/api/v2/generate/status/{rid}", headers=head, timeout=30).json()
    imgs = gen.get("generations") or []
    if not imgs:
        raise RuntimeError("no image came back")
    src_img = imgs[0]["img"]
    if src_img.startswith("http"):
        return requests.get(src_img, timeout=60).content
    return base64.b64decode(src_img)


def make_image(client, subject):
    """Enrich the idea with the chat model, then draw it with a free image service. Returns (path, prompt_used)."""
    rich = subject
    if client:
        try:
            resp = client.chat.completions.create(
                model=st.session_state.get("model", MODEL),
                messages=[
                    {"role": "system", "content": "Rewrite the user's idea as ONE vivid image-generation prompt "
                     "(max 60 words): subject, style, lighting, mood, composition. Output only the prompt."},
                    {"role": "user", "content": subject},
                ],
            )
            candidate = (resp.choices[0].message.content or "").strip().strip('"')
            if candidate:
                rich = candidate[:600]
        except Exception:
            rich = subject
    errors = []
    data = None
    engines = ([("Hugging Face", _hf)] if hf_token() else []) + [("Pollinations", _pollinations)]
    if not hf_token():
        engines.append(("Stable Horde", _horde))
    for name, fn in engines:
        try:
            data = fn(rich)
            break
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    if not data:
        raise RuntimeError(" | ".join(errors))
    IMG_DIR.mkdir(exist_ok=True)
    path = IMG_DIR / f"{uuid.uuid4().hex}.jpg"
    path.write_bytes(data)
    return str(path), rich


def go(page):
    st.session_state.page = page


def use_suggestion(text):
    if text == "__image__":
        st.session_state.image_mode = True
        return
    st.session_state.pending_prompt = text


def stop_image_mode():
    st.session_state.image_mode = False


def toggle_like(url):
    item = st.session_state.likes[url]
    item["liked"] = not item["liked"]
    item["count"] += 1 if item["liked"] else -1


def toggle_save(url):
    if url in st.session_state.saved:
        st.session_state.saved.remove(url)
    else:
        st.session_state.saved.append(url)
        st.toast("Saved to your collection")


# ================================================================== LOGIN
if not st.session_state.logged_in and not st.session_state.signed_out:
    google_account = google_user()
    if google_account:
        st.session_state.logged_in = True
        attach_google_account(google_account)
        st.rerun()

if not st.session_state.logged_in:
    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        st.markdown(
            f'<div class="login-head">{logo_html("logo1.jpg", "login")}'
            '<div class="brand brand-xl">NexusMind</div>'
            "<h1>Welcome back</h1><p>Sign in to continue to NexusMind</p></div>",
            unsafe_allow_html=True,
        )
        st.button("Continue with Google", icon=":material/account_circle:", key="google_btn",
                  on_click=google_login, use_container_width=True)
        if st.session_state.get("google_error"):
            st.error(f"Google sign-in problem: {st.session_state.google_error}")
        if st.session_state.google_help and not google_ready():
            st.info(
                "Google sign-in isn't set up yet. It needs a free Google Cloud client ID (a one-time setup). "
                "Until then, use your name below or continue as guest."
            )
        st.markdown('<div class="or-sep">or</div>', unsafe_allow_html=True)
        with st.form("login_form"):
            name = st.text_input("Your name", placeholder="Enter your name")
            continue_clicked = st.form_submit_button("Continue", type="primary", use_container_width=True)
        if continue_clicked:
            if name.strip():
                st.session_state.logged_in = True
                start_temp_session(name.strip())
                st.session_state.signed_out = False
                st.rerun()
            else:
                st.warning("Please enter your name.")
        st.button("Continue as guest", key="guest_btn", on_click=guest_login, use_container_width=True)
        st.caption("Chats are saved only when you sign in with Google. Name and guest sessions are private to this "
                   "browser tab and are not saved.")
    st.stop()


# ================================================================== READ THE MESSAGE BAR (text + voice)
def read_chat_input():
    PLACEHOLDER = "Describe the image you want..." if st.session_state.get("image_mode") else "Message NexusMind"
    try:
        value = st.chat_input(PLACEHOLDER, accept_audio=True)
    except TypeError:  # older Streamlit without the built-in mic
        value = st.chat_input(PLACEHOLDER)
    if value is None:
        return None
    if isinstance(value, str):
        return value
    text = getattr(value, "text", None)
    if text is None and isinstance(value, dict):
        text = value.get("text")
    text = (text or "").strip()
    audio = getattr(value, "audio", None)
    if audio is None and isinstance(value, dict):
        audio = value.get("audio")
    if audio is not None:
        voice_client = get_client()
        if not voice_client:
            st.session_state.flash_error = "Add your API key (sidebar > API key) to use voice messages."
        else:
            try:
                with st.spinner("Transcribing your voice..."):
                    spoken = transcribe(voice_client, audio).strip()
                text = f"{text} {spoken}".strip()
            except Exception as exc:
                st.session_state.flash_error = f"Couldn't transcribe your voice: {exc}"
    return text or None


prompt = None
if st.session_state.page == "chat":
    prompt = read_chat_input() or st.session_state.pop("pending_prompt", None)
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        save_current_chat()  # saved now, so it shows in the sidebar straight away

# ================================================================== SIDEBAR
user_store = user_data()
all_chats = user_store["chats"]
all_projects = user_store["projects"]


def chats_in(project_id):
    rows = [(cid, c) for cid, c in all_chats.items() if (c.get("project") or None) == project_id]
    return sorted(rows, key=lambda row: row[1].get("updated", 0), reverse=True)


def chat_row(cid, chat, where):
    is_active = cid == st.session_state.chat_id and st.session_state.page == "chat"
    c_open, c_del = st.columns([5, 1])
    c_open.button(
        chat["title"], key=f"open_{where}_{cid}", on_click=open_chat, args=(cid,),
        use_container_width=True, type="primary" if is_active else "secondary",
    )
    c_del.button(":material/delete:", key=f"del_{where}_{cid}", on_click=delete_chat, args=(cid,), help="Delete chat")


with st.sidebar:
    st.markdown(
        f'<div class="side-brand">{logo_html("logo1.jpg", "sidebar")}<span class="brand brand-side">NexusMind</span></div>',
        unsafe_allow_html=True,
    )
    st.button("New chat", icon=":material/add_comment:", on_click=new_chat, use_container_width=True, key="new_chat_btn")
    st.markdown('<div class="side-label">Features</div>', unsafe_allow_html=True)
    st.button(
        "Chat", icon=":material/chat_bubble:", on_click=go, args=("chat",), use_container_width=True,
        type="primary" if st.session_state.page == "chat" else "secondary", key="nav_chat",
    )
    st.button(
        "Meme Reel", icon=":material/mood:", on_click=go, args=("memes",), use_container_width=True,
        type="primary" if st.session_state.page == "memes" else "secondary", key="nav_memes",
    )

    # ---- Recent chats (chats that are not inside a project)
    st.markdown('<div class="side-label">Recent chats</div>', unsafe_allow_html=True)
    recent = chats_in(None)
    if not recent:
        st.markdown('<div class="side-empty">Your chats will appear here.</div>', unsafe_allow_html=True)
    for cid, chat in recent[:30]:
        chat_row(cid, chat, "recent")

    # ---- Projects
    st.markdown('<div class="side-label">Workspaces</div>', unsafe_allow_html=True)
    with st.popover("New project", icon=":material/create_new_folder:", use_container_width=True):
        st.text_input("Project name", key="new_project_name", placeholder="e.g. College notes")
        st.button("Create project", type="primary", on_click=create_project, use_container_width=True, key="create_project_btn")
    if not all_projects:
        st.markdown('<div class="side-empty">No projects yet.</div>', unsafe_allow_html=True)
    for pid, project in all_projects.items():
        with st.expander(f":material/folder: {project['name']}", expanded=(pid == st.session_state.active_project)):
            st.button("New chat here", icon=":material/add:", key=f"newchat_{pid}", on_click=new_chat, args=(pid,),
                      use_container_width=True)
            project_chats = chats_in(pid)
            if not project_chats:
                st.markdown('<div class="side-empty">No chats in this project.</div>', unsafe_allow_html=True)
            for cid, chat in project_chats:
                chat_row(cid, chat, f"p{pid}")
            st.button("Delete project", icon=":material/folder_delete:", key=f"delproject_{pid}",
                      on_click=delete_project, args=(pid,), use_container_width=True)

    # ---- Profile card (settings live in the Configuration menu at the top)
    with st.container(key="profile_card"):
        st.markdown(
            f'<p class="who">{html.escape(st.session_state.user_name)}</p><p class="who-sub">{"Saved to your Google account" if st.session_state.account_kind == "google" else "Temporary session - not saved"}</p>',
            unsafe_allow_html=True,
        )
        st.button("Log out", icon=":material/logout:", on_click=logout, use_container_width=True, key="logout_btn")
        st.button("Switch account", icon=":material/switch_account:", on_click=logout, use_container_width=True,
                  key="switch_btn")


# ================================================================== TOP BAR
def chat_export_text():
    title = "NexusMind chat"
    cid = st.session_state.chat_id
    if cid and cid in all_chats:
        title = all_chats[cid].get("title") or title
    parts = [f"# {title}", ""]
    for m in st.session_state.messages:
        who = "You" if m["role"] == "user" else "NexusMind"
        parts += [f"**{who}:**", "", m["content"], ""]
    return "\n".join(parts)


def top_bar(on_chat):
    with st.container(key="topbar"):
        c_model, c_proj, c_cfg, c_exp = st.columns([2.6, 2.2, 1.7, 1.4])
        c_model.selectbox("Model", MODELS, key="model", label_visibility="collapsed",
                          format_func=lambda m: MODEL_NAMES.get(m, m))
        if on_chat:
            current_id = st.session_state.chat_id
            if current_id and current_id in all_chats and all_projects:
                options = [""] + list(all_projects)
                current_project = all_chats[current_id].get("project") or ""
                label = (f"Project: {all_projects[current_project]['name']}"
                         if current_project in all_projects else "Add to project")
                with c_proj.popover(label, icon=":material/folder:", use_container_width=True):
                    st.radio(
                        "Move this chat to", options, key=f"move_{current_id}",
                        index=options.index(current_project) if current_project in options else 0,
                        format_func=lambda p: "No project" if not p else all_projects[p]["name"],
                        on_change=move_chat, args=(current_id,),
                    )
        with c_cfg.popover("Configuration", icon=":material/tune:", use_container_width=True):
            st.toggle("Dark mode", key="dark_mode")
            st.text_input("Groq API key", type="password", key="api_key_input", placeholder="Paste key if .env isn't read")
            st.caption("API key found." if find_key() else "No API key found yet.")
            st.text_input("Hugging Face token (fast images)", type="password", key="hf_token_input",
                          placeholder="hf_... (free, for image generation)")
            st.caption("Image token found." if hf_token() else "No image token yet (slower free service is used).")
        if on_chat:
            c_exp.download_button(
                "Export", data=chat_export_text(), file_name="nexusmind-chat.md", mime="text/markdown",
                icon=":material/ios_share:", disabled=not st.session_state.messages,
                use_container_width=True, key="export_btn",
            )


# ================================================================== CHAT
CHIPS = [
    ("Create image", ":material/image:", "__image__"),
    ("Brainstorm", ":material/lightbulb:", "Let's brainstorm. Ask me what the topic is, then give me 10 creative ideas."),
    ("Make a plan", ":material/checklist:", "Help me make a step-by-step plan. Ask me what my goal and deadline are first."),
]
CARDS = [
    ("image", '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="M21 16l-5-5-8 8"/></svg>', "Image Generator", "Create Image",
     "Describe a picture and NexusMind paints it for you.",
     "__image__"),
    ("slides", '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/></svg>', "AI Presentation", "Make Slides",
     "Turn ideas into an engaging slide-by-slide outline with speaker notes.",
     "Help me make a presentation. Ask me for the topic and audience, then give me a slide-by-slide outline with speaker notes."),
    ("code", '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M8 8l-5 4 5 4M16 8l5 4-5 4M14 5l-4 14"/></svg>', "Dev Assistant", "Generate Code",
     "Get clean, production-ready code with short, clear explanations.",
     "Act as my dev assistant. Ask me what I want to build, then write clean, production-ready code with short explanations."),
]

if st.session_state.page == "chat":
    client = get_client()

    flash = st.session_state.pop("flash_error", None)
    if flash:
        st.error(flash)

    top_bar(True)

    if st.session_state.get("image_mode"):
        b1, b2 = st.columns([5, 1])
        b1.info("Image mode is on. Describe the picture you want in the message bar below.")
        b2.button("Cancel", key="cancel_image_mode", on_click=stop_image_mode, use_container_width=True)

    if not st.session_state.messages:
        st.markdown(
            f'<div class="hero">{logo_html("logo1.jpg", "hero")}'
            '<div class="brand brand-xl">NexusMind</div>'
            "<h1>Ready to Create Something New?</h1>"
            f"<p>Hello, {html.escape(st.session_state.user_name)}. How can I help you today?</p></div>",
            unsafe_allow_html=True,
        )
        if st.session_state.active_project in all_projects:
            st.caption(f"This chat will be saved in the project: {all_projects[st.session_state.active_project]['name']}")
        _, chip_a, chip_b, chip_c, _ = st.columns([1, 1.5, 1.3, 1.3, 1])
        for col, (label, icon, ask) in zip((chip_a, chip_b, chip_c), CHIPS):
            col.button(label, icon=icon, key=f"chip_{label}", on_click=use_suggestion, args=(ask,), use_container_width=True)
        st.markdown("<br>", unsafe_allow_html=True)
        for col, (key, svg, title, tag, desc, ask) in zip(st.columns(3), CARDS):
            with col.container(key=f"fcard_{key}"):
                st.markdown(
                    f'<div class="fc-top"><span class="fc-ico">{svg}</span><span class="fc-tag">{tag}</span></div>'
                    f'<div class="fc-title">{title}</div><div class="fc-desc">{desc}</div>',
                    unsafe_allow_html=True,
                )
                st.button("Try it", key=f"fbtn_{key}", icon=":material/arrow_forward:",
                          on_click=use_suggestion, args=(ask,), use_container_width=True)

    for idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            img_path = message.get("image")
            if img_path and Path(img_path).exists():
                st.image(img_path, width=420)
                st.download_button("Download image", data=Path(img_path).read_bytes(), file_name="nexusmind-image.jpg",
                                   mime="image/jpeg", key=f"dlimg_{idx}", icon=":material/download:")

    if prompt and is_image_request(prompt):
        with st.chat_message("assistant"):
            try:
                with st.spinner("Painting your image... (about 10 seconds with a Hugging Face token)"):
                    img_path, used = make_image(client, clean_image_subject(prompt))
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"Here's your image.\n\n*Prompt used: {used}*", "image": img_path}
                )
                st.session_state.image_mode = False
                save_current_chat()
                st.rerun()
            except Exception as exc:
                st.error(f"Couldn't create the image: {exc}")
                if not hf_token():
                    st.info("For fast pictures (about 10 seconds), add a free Hugging Face token: top bar > Configuration > "
                            "Hugging Face token. Get one at huggingface.co/settings/tokens (create a token with the "
                            "'Make calls to Inference Providers' permission).")
    elif prompt:
        if not client:
            st.error(
                f"No API key found. I looked for a file named .env here: {BASE_DIR} "
                f"(exists: {(BASE_DIR / '.env').exists()}). Fix the file, or paste your key in the sidebar under API key."
            )
        else:
            history = [{"role": "system", "content": system_prompt()}] + [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-20:]]
            with st.chat_message("assistant"):
                try:
                    direct = None
                    if needs_live_info(prompt):
                        with st.spinner("Checking live info..."):
                            history, direct = run_tools(client, history)
                    if direct is not None:
                        reply = direct
                        st.markdown(reply)
                    else:
                        reply = st.write_stream(stream_reply(client, history))
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                    save_current_chat()
                except Exception as exc:
                    msg = str(exc)
                    if "401" in msg or "invalid_api_key" in msg.lower() or "invalid api key" in msg.lower():
                        st.error(
                            "Groq rejected this API key (invalid or revoked). Create a new key at "
                            "console.groq.com/keys, then put it in .env as GROQ_API_KEY=... "
                            "or paste it in the sidebar under API key."
                        )
                    else:
                        st.error(f"Something went wrong: {msg}")

# ================================================================== MEMES
else:
    top_bar(False)
    st.markdown(
        f'<div class="page-head">{logo_html("logo2.jpg", "small")}'
        "<div><h2>Meme Reel</h2><p>Curated humor and viral entertainment.</p></div></div>",
        unsafe_allow_html=True,
    )
    tab_reel, tab_posts = st.tabs(["Reel", "Meme posts"])

    with tab_posts:
        st.button("Refresh memes", icon=":material/refresh:", on_click=load_memes)
        st.markdown("<br>", unsafe_allow_html=True)

        memes = st.session_state.memes_cache
        if not memes:
            st.info("Couldn't load memes right now. Check your internet connection and press Refresh.")
        for idx, meme in enumerate(memes):
            url = meme.get("url")
            if not url:
                continue
            st.session_state.likes.setdefault(url, {"liked": False, "count": meme.get("ups", 42)})
            like = st.session_state.likes[url]
            _, center, _ = st.columns([1, 3, 1])
            with center:
                with st.container(border=True, key=f"meme_{idx}"):
                    st.markdown(f'<p class="meme-title">{html.escape(meme.get("title", ""))}</p>', unsafe_allow_html=True)
                    st.image(url, use_container_width=True)
                    c_like, c_save, c_info = st.columns([1, 1, 2])
                    c_like.button(
                        f"{like['count']}", key=f"like_{idx}", on_click=toggle_like, args=(url,),
                        type="primary" if like["liked"] else "secondary",
                        icon=":material/favorite:" if like["liked"] else ":material/favorite_border:",
                    )
                    c_save.button(
                        "Saved" if url in st.session_state.saved else "Save", key=f"save_{idx}",
                        on_click=toggle_save, args=(url,),
                        icon=":material/bookmark:" if url in st.session_state.saved else ":material/bookmark_border:",
                    )
                    c_info.markdown(f'<p class="meme-sub">r/{html.escape(meme.get("subreddit", ""))}</p>', unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)

    with tab_reel:
        st.session_state.setdefault("custom_videos", [])
        st.session_state.setdefault("reel_seed", 0)

        c_refresh, _ = st.columns([2, 3])
        c_refresh.button("Refresh reel", icon=":material/refresh:", on_click=refresh_reel, key="refresh_reel",
                         use_container_width=True)

        with st.expander("Add your own video link (optional)"):
            link = st.text_input("YouTube link or direct .mp4 link", key="video_link", placeholder="https://www.youtube.com/watch?v=...")
            if st.button("Add to my reel", key="add_video"):
                new_item = video_item("My video", link, sub="your link")
                if new_item:
                    st.session_state.custom_videos.insert(0, new_item)
                    st.rerun()
                else:
                    st.warning("That doesn't look like a YouTube or .mp4 link.")

        with st.spinner("Loading your reel..."):
            feed_items = fetch_reel(st.session_state.reel_seed)
        reel_items = st.session_state.custom_videos + feed_items
        if reel_items:
            st.caption("Scroll, swipe or use the arrow keys. Double-click to like.")
            reel_view(reel_items)
        else:
            st.info("Couldn't load any memes. Check your internet connection and press Refresh reel.")