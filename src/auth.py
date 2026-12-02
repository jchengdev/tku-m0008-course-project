import logging
import os
from typing import NamedTuple

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src.config import (
    BGE_EMBEDDING_API_KEY_SETTING,
    BGE_EMBEDDING_BACKEND_SETTING,
    BGE_EMBEDDING_ENDPOINT_SETTING,
)

logger = logging.getLogger(__name__)


class QdrantCloudCredentials(NamedTuple):
    api_key: str


class BGEEmbeddingConfig(NamedTuple):
    backend: str
    endpoint_url: str
    api_key: str


def _resolve_setting(name: str, default: str = "") -> str:
    environment_value = os.environ.get(name)
    if environment_value:
        return environment_value.strip()

    try:
        secret_value = st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        secret_value = None
    except (AttributeError, KeyError, TypeError) as exc:
        logger.warning("Unexpected error reading Streamlit setting %s: %s", name, exc)
        secret_value = None

    return str(secret_value or default).strip()


def resolve_bge_embedding_config() -> BGEEmbeddingConfig:
    """Resolve local or Modal-compatible BGE-M3 embedding settings."""
    backend = _resolve_setting(BGE_EMBEDDING_BACKEND_SETTING, "local").lower()
    if backend not in {"local", "remote"}:
        raise ValueError(
            f"{BGE_EMBEDDING_BACKEND_SETTING} must be 'local' or 'remote'."
        )

    endpoint_url = _resolve_setting(BGE_EMBEDDING_ENDPOINT_SETTING)
    api_key = _resolve_setting(BGE_EMBEDDING_API_KEY_SETTING)
    if backend == "remote":
        if not endpoint_url.startswith("https://"):
            raise ValueError(
                f"{BGE_EMBEDDING_ENDPOINT_SETTING} must be an HTTPS URL "
                "when the remote backend is selected."
            )
        if not api_key:
            raise ValueError(
                f"{BGE_EMBEDDING_API_KEY_SETTING} is required when the remote "
                "BGE-M3 backend is selected."
            )

    return BGEEmbeddingConfig(
        backend=backend,
        endpoint_url=endpoint_url,
        api_key=api_key,
    )


def resolve_api_key() -> str:
    """Resolve GOOGLE_API_KEY from st.secrets, environment variables, or sidebar input."""
    try:
        if st.secrets.get("GOOGLE_API_KEY"):
            api_key = st.secrets["GOOGLE_API_KEY"]
            os.environ["GOOGLE_API_KEY"] = api_key
            return api_key
    except StreamlitSecretNotFoundError:
        logger.debug(
            "No local .streamlit/secrets.toml found; falling back to env/sidebar."
        )
    except (AttributeError, KeyError, TypeError) as exc:
        logger.warning("Unexpected error reading Streamlit secrets: %s", exc)

    env_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if env_key:
        return env_key

    with st.sidebar:
        st.header("🔑 Configuration")
        entered_key = st.text_input(
            "Enter your Google Gemini API Key",
            type="password",
            help="Stored in session only. For deployment, set GOOGLE_API_KEY in Streamlit Cloud Secrets.",
        ).strip()

    if entered_key:
        os.environ["GOOGLE_API_KEY"] = entered_key

    return entered_key


def resolve_qdrant_cloud_credentials() -> QdrantCloudCredentials | None:
    """Resolve the required Qdrant Cloud API key."""
    try:
        secrets = st.secrets
    except StreamlitSecretNotFoundError:
        logger.debug("No local Streamlit secrets found for Qdrant Cloud.")
        secrets = {}
    except (AttributeError, KeyError, TypeError) as exc:
        logger.warning("Unexpected error reading Streamlit secrets: %s", exc)
        secrets = {}

    api_key = str(
        secrets.get("QDRANT_API_KEY") or os.environ.get("QDRANT_API_KEY", "")
    ).strip()
    if not api_key:
        return None

    return QdrantCloudCredentials(api_key=api_key)
