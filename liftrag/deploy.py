"""Hosting glue for Streamlit Community Cloud: secrets, first-boot index build, and cost guards.

Everything here is a no-op locally when the matching secret isn't set, so `streamlit run app.py`
behaves as before on a laptop with ANTHROPIC_API_KEY exported.
"""
from __future__ import annotations

import datetime as dt
import hmac
import os
import threading

import streamlit as st

from . import snapshot
from .index import get_collection, index_papers

# Secrets copied into the environment, where the Anthropic SDK and config look for them.
SECRET_KEYS = ("ANTHROPIC_API_KEY", "APP_PASSWORD", "DAILY_REQUEST_LIMIT")
DEFAULT_DAILY_LIMIT = 100   # GUESS: app-wide answers per day; each Opus answer costs real money


def load_secrets() -> None:
    """Copy Streamlit secrets into os.environ without overriding values already exported."""
    try:
        secrets = dict(st.secrets)
    except Exception:  # noqa: BLE001  no secrets.toml locally is fine
        return
    for k in SECRET_KEYS:
        if k in secrets and not os.environ.get(k):
            os.environ[k] = str(secrets[k])


def require_password() -> None:
    """If APP_PASSWORD is set, stop the page until the visitor enters it."""
    expected = os.environ.get("APP_PASSWORD")
    if not expected or st.session_state.get("authed"):
        return
    pw = st.text_input("Password", type="password")
    if pw and hmac.compare_digest(pw, expected):
        st.session_state.authed = True
        st.rerun()
    if pw:
        st.error("Wrong password.")
    st.stop()


@st.cache_resource(show_spinner=False)
def _ensure_index_once() -> int:
    col = get_collection()
    if col.count() == 0 and snapshot.SNAPSHOT.exists():
        index_papers(snapshot.load(), collection=col)
    return col.count()


def ensure_index() -> int:
    """Build the vector store from the committed snapshot the first time the server boots.

    Streamlit Cloud starts from a fresh checkout, so data/chroma is empty after each reboot.
    The build is cached per server process; later visitors get the ready index.
    """
    if snapshot.SNAPSHOT.exists():
        with st.spinner("First start: building the search index from the paper snapshot (a few minutes)..."):
            return _ensure_index_once()
    return get_collection().count()


class _DailyCounter:
    def __init__(self):
        self.lock = threading.Lock()
        self.day = dt.date.today()
        self.used = 0


@st.cache_resource
def _counter() -> _DailyCounter:
    return _DailyCounter()  # shared by every visitor of this server process


def daily_limit() -> int:
    try:
        return int(os.environ.get("DAILY_REQUEST_LIMIT", DEFAULT_DAILY_LIMIT))
    except ValueError:
        return DEFAULT_DAILY_LIMIT


def take_request() -> bool:
    """Count one model request against the app-wide daily cap. False when the cap is hit.

    Only enforced when the key comes from Streamlit secrets (a hosted deploy) or a limit is set,
    so local runs are never throttled.
    """
    if "DAILY_REQUEST_LIMIT" not in os.environ and not _hosted():
        return True
    c = _counter()
    with c.lock:
        today = dt.date.today()
        if c.day != today:
            c.day, c.used = today, 0
        if c.used >= daily_limit():
            return False
        c.used += 1
        return True


def is_hosted() -> bool:
    """True on Streamlit Cloud (the API key comes from the app's secrets)."""
    return _hosted()


def _hosted() -> bool:
    try:
        return "ANTHROPIC_API_KEY" in st.secrets
    except Exception:  # noqa: BLE001
        return False
