import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def resolve_qdrant_api_key() -> str:
    """Resolve the Qdrant API key from Streamlit secrets or the environment."""
    try:
        secret = st.secrets.get("QDRANT_API_KEY", "")
    except StreamlitSecretNotFoundError:
        secret = ""
    return str(secret or os.environ.get("QDRANT_API_KEY", "")).strip()
