from pathlib import Path
from uuid import UUID

import streamlit.components.v1 as components
import streamlit as st

_browser_identity_component = components.declare_component(
    "tku_admin_browser_identity",
    path=str(Path(__file__).parent / "browser_identity_component"),
)


def get_browser_identity() -> str | None:
    """Return a stable random identity for this browser, if available."""
    value = _browser_identity_component(key="browser_identity", default=None)
    if isinstance(value, dict) and "error" in value:
        raise RuntimeError(f"Unable to access browser storage: {value['error']}")
    if value is None:
        return None
    if not isinstance(value, str):
        raise RuntimeError("Browser identity component returned an invalid value.")

    try:
        return str(UUID(value))
    except ValueError as exc:
        raise RuntimeError(
            "Browser identity component returned an invalid identifier."
        ) from exc


def require_browser_identity() -> str:
    """Return a ready browser ID or stop with an actionable UI message."""
    try:
        browser_id = get_browser_identity()
    except RuntimeError as exc:
        st.error(f"Unable to prepare browser-specific retrieval confirmation: {exc}")
        st.stop()

    if browser_id is None:
        st.info("Preparing browser storage for this app...")
        st.stop()

    return browser_id
