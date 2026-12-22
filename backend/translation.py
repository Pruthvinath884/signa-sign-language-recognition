"""
Backend English-to-Kannada paragraph translation module for Signa.

Translates complete dynamically generated English paragraphs into natural Kannada
Unicode script while keeping any optional API keys strictly on the backend via
environment variables or Streamlit secrets.
"""

from dataclasses import dataclass
import os
import re
from typing import List, Optional

import requests

DEFAULT_ERROR_MESSAGE = (
    "Unable to translate the paragraph to Kannada right now. "
    "Please verify your internet connection and try again."
)


@dataclass
class TranslationResult:
    """Structured result from translating a complete English paragraph to Kannada."""

    ok: bool
    source_text: str
    translated_text: str = ""
    provider: str = ""
    error_message: str = ""


def _get_backend_secret(name: str) -> str:
    """Read an optional credential strictly from server env vars or Streamlit secrets."""
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        secret_val = st.secrets.get(name, "")
        return str(secret_val).strip() if secret_val else ""
    except Exception:
        return ""


def _split_paragraph_chunks(text: str, max_chars: int = 1500) -> List[str]:
    """Split long paragraphs along sentence or newline boundaries without breaking words."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return [cleaned]

    parts = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for part in parts:
        piece = part.strip()
        if not piece:
            continue
        if len(piece) > max_chars:
            if current:
                chunks.append(" ".join(current))
                current, current_len = [], 0
            words = piece.split()
            buf: List[str] = []
            buf_len = 0
            for word in words:
                add_len = len(word) + (1 if buf else 0)
                if buf and buf_len + add_len > max_chars:
                    chunks.append(" ".join(buf))
                    buf, buf_len = [word], len(word)
                else:
                    buf.append(word)
                    buf_len += add_len
            if buf:
                chunks.append(" ".join(buf))
            continue

        add_len = len(piece) + (1 if current else 0)
        if current and current_len + add_len > max_chars:
            chunks.append(" ".join(current))
            current, current_len = [piece], len(piece)
        else:
            current.append(piece)
            current_len += add_len

    if current:
        chunks.append(" ".join(current))
    return chunks or [cleaned]


def _translate_via_google_cloud(text: str, api_key: str) -> Optional[str]:
    """Official Google Cloud Translation v2 API using backend API key."""
    resp = requests.post(
        "https://translation.googleapis.com/language/translate/v2",
        params={"key": api_key},
        json={"q": text, "source": "en", "target": "kn", "format": "text"},
        timeout=12,
    )
    if resp.status_code != 200:
        return None
    data = resp.json()
    translations = data.get("data", {}).get("translations", [])
    if translations and translations[0].get("translatedText"):
        return str(translations[0]["translatedText"]).strip()
    return None


def _translate_via_gemini(text: str, api_key: str) -> Optional[str]:
    """Google Gemini backend translation preserving natural Kannada grammar & punctuation."""
    model = os.environ.get("SIGNA_GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    prompt = (
        "Translate the following English text cleanly into natural Kannada Unicode script. "
        "Translate the complete paragraph in context, preserve original meaning, sentence structure, "
        "and punctuation, and return ONLY the Kannada translation with no explanations or quotes.\n\n"
        f"{text}"
    )
    resp = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        params={"key": api_key},
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    candidates = resp.json().get("candidates", [])
    if not candidates:
        return None
    parts = candidates[0].get("content", {}).get("parts", [])
    out = "".join(str(p.get("text", "")) for p in parts).strip()
    return out or None


def _translate_via_openai(text: str, api_key: str) -> Optional[str]:
    """OpenAI backend translation preserving natural Kannada grammar & punctuation."""
    model = os.environ.get("SIGNA_OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Translate English paragraphs into natural Kannada Unicode script. "
                        "Preserve meaning, sentence structure, and punctuation. Output only the Kannada translation."
                    ),
                },
                {"role": "user", "content": text},
            ],
        },
        timeout=15,
    )
    if resp.status_code != 200:
        return None
    choices = resp.json().get("choices", [])
    if choices:
        msg = choices[0].get("message", {}).get("content", "")
        return str(msg).strip() or None
    return None


def _translate_via_azure(text: str, api_key: str) -> Optional[str]:
    """Azure Cognitive Services Translator backend API."""
    region = _get_backend_secret("AZURE_TRANSLATOR_REGION")
    headers = {
        "Ocp-Apim-Subscription-Key": api_key,
        "Content-Type": "application/json",
    }
    if region:
        headers["Ocp-Apim-Subscription-Region"] = region
    resp = requests.post(
        "https://api.cognitive.microsofttranslator.com/translate",
        params={"api-version": "3.0", "from": "en", "to": "kn"},
        headers=headers,
        json=[{"text": text}],
        timeout=12,
    )
    if resp.status_code != 200:
        return None
    payload = resp.json()
    if isinstance(payload, list) and payload:
        trans = payload[0].get("translations", [])
        if trans and trans[0].get("text"):
            return str(trans[0]["text"]).strip()
    return None


def _translate_via_google_gtx(text: str) -> Optional[str]:
    """Default zero-key Google Translate HTTPS endpoint with full-paragraph chunking."""
    chunks = _split_paragraph_chunks(text, max_chars=1600)
    translated_parts: List[str] = []
    for chunk in chunks:
        resp = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "en", "tl": "kn", "dt": "t", "q": chunk},
            timeout=10,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            return None
        joined = "".join(str(seg[0]) for seg in data[0] if isinstance(seg, list) and seg and seg[0])
        if not joined.strip():
            return None
        translated_parts.append(joined.strip())
    return " ".join(translated_parts).strip() or None


def _translate_via_deep_translator_google(text: str) -> Optional[str]:
    """Fallback via deep-translator GoogleTranslator."""
    from deep_translator import GoogleTranslator

    translator = GoogleTranslator(source="en", target="kn")
    chunks = _split_paragraph_chunks(text, max_chars=1600)
    parts: List[str] = []
    for chunk in chunks:
        res = translator.translate(chunk)
        if not res or not str(res).strip():
            return None
        parts.append(str(res).strip())
    return " ".join(parts).strip() or None


def _translate_via_mymemory(text: str) -> Optional[str]:
    """Fallback via deep-translator MyMemoryTranslator (`en-IN` -> `kn-IN`)."""
    from deep_translator import MyMemoryTranslator

    email = _get_backend_secret("SIGNA_MYMEMORY_EMAIL") or None
    translator = MyMemoryTranslator(source="en-IN", target="kn-IN", email=email)
    chunks = _split_paragraph_chunks(text, max_chars=440)
    parts: List[str] = []
    for chunk in chunks:
        res = translator.translate(chunk)
        if not res or not str(res).strip():
            return None
        parts.append(str(res).strip())
    return " ".join(parts).strip() or None


def _looks_valid_kannada_output(text: Optional[str]) -> bool:
    if not text or not text.strip():
        return False
    return any("\u0c80" <= ch <= "\u0cff" for ch in text)


def translate_english_to_kannada(paragraph: str) -> TranslationResult:
    """
    Translate a complete English paragraph into natural Kannada Unicode script.

    Prefers configured backend API credentials (Google Cloud, Gemini, OpenAI, Azure)
    when present, and falls back to public HTTPS NMT services without requiring keys.
    """
    source_text = " ".join(str(paragraph or "").strip().split())
    if not source_text:
        return TranslationResult(
            ok=False,
            source_text="",
            error_message="Generate an English paragraph first before translating to Kannada.",
        )

    providers = []
    gc_key = _get_backend_secret("GOOGLE_TRANSLATE_API_KEY")
    if gc_key:
        providers.append(("google_cloud", lambda t: _translate_via_google_cloud(t, gc_key)))

    gem_key = _get_backend_secret("GEMINI_API_KEY") or _get_backend_secret("GOOGLE_API_KEY")
    if gem_key:
        providers.append(("gemini", lambda t: _translate_via_gemini(t, gem_key)))

    oa_key = _get_backend_secret("OPENAI_API_KEY")
    if oa_key:
        providers.append(("openai", lambda t: _translate_via_openai(t, oa_key)))

    az_key = _get_backend_secret("AZURE_TRANSLATOR_KEY")
    if az_key:
        providers.append(("azure", lambda t: _translate_via_azure(t, az_key)))

    providers.extend(
        [
            ("google_gtx", _translate_via_google_gtx),
            ("deep_translator_google", _translate_via_deep_translator_google),
            ("mymemory", _translate_via_mymemory),
        ]
    )

    for provider_name, fn in providers:
        try:
            translated = fn(source_text)
            if _looks_valid_kannada_output(translated):
                return TranslationResult(
                    ok=True,
                    source_text=source_text,
                    translated_text=str(translated).strip(),
                    provider=provider_name,
                )
        except Exception:
            continue

    return TranslationResult(
        ok=False,
        source_text=source_text,
        error_message=DEFAULT_ERROR_MESSAGE,
    )
