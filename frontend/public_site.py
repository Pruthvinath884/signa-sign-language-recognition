"""
Signa – Public-Facing Website Renderer.

Reads published copy, branding, design tokens, and validated media from
`backend.site_content` while keeping camera/recognition logic untouched.
"""

import atexit
import html
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import uuid
import weakref

import streamlit as st
import streamlit.components.v1 as components

from backend.camera import WebcamManager, detect_camera_backend_mode
from backend.config import (
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_COOLDOWN_SECONDS,
    DEFAULT_INFERENCE_STRIDE,
    DEFAULT_LANDMARK_STRIDE,
    DEFAULT_MARGIN_THRESHOLD,
    DEFAULT_REQUIRE_RELEASE_BEFORE_REPEAT,
    DEFAULT_SMOOTHING_WINDOW,
    DEFAULT_STABILITY_FRAMES,
    FRAME_WIDTH,
    is_reject_label,
)
from backend.hand_detection import HandDetector
from backend.recognition import SignRecognizer
from backend.site_content import (
    PAGE_KEYS,
    build_theme_override_css,
    load_published_config,
    load_uploaded_image_data_uri,
)
from backend.text_output import format_event_timestamp
from backend.translation import translate_english_to_kannada
from backend.video_processor import ProcessorSnapshot, RealtimeVideoProcessor
from frontend.visuals import render_accessibility_hero_svg, render_signa_logo_svg

DISPLAY_SIGN_LABELS = {
    "HELLO": "Hello",
    "YES": "Yes",
    "NO": "No",
    "THANK_YOU": "Thank You",
}


def format_sign_label(label: Optional[str]) -> str:
    """Convert internal class keys into clear visitor-friendly words."""
    if not label:
        return ""
    cleaned = str(label).strip()
    if cleaned in DISPLAY_SIGN_LABELS:
        return DISPLAY_SIGN_LABELS[cleaned]
    return cleaned.replace("_", " ").title()


@st.cache_resource(show_spinner=False)
def get_webcam_manager() -> WebcamManager:
    mgr = WebcamManager(camera_index=DEFAULT_CAMERA_INDEX)
    atexit.register(mgr.release)
    return mgr


@st.cache_resource(show_spinner=False)
def get_hand_detector() -> HandDetector:
    det = HandDetector(
        max_num_hands=2,
        min_detection_confidence=0.55,
        min_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    atexit.register(det.close)
    return det


@st.cache_resource(show_spinner=False)
def get_recognizer() -> SignRecognizer:
    return SignRecognizer()


@st.cache_resource(show_spinner=False)
def get_video_processor() -> RealtimeVideoProcessor:
    proc = RealtimeVideoProcessor(
        webcam=get_webcam_manager(),
        detector=get_hand_detector(),
        recognizer=get_recognizer(),
    )
    atexit.register(proc.stop)
    return proc


def load_public_styles(cfg: Dict[str, Any]) -> None:
    css_path = Path(__file__).parent / "styles.css"
    if css_path.exists():
        st.html(css_path)
    st.html(build_theme_override_css(cfg))


def init_public_session_state() -> None:
    if "session_uid" not in st.session_state:
        st.session_state.session_uid = uuid.uuid4().hex
    defaults = {
        "nav_page": "Home",
        "live_running": False,
        "live_camera_error": "",
        "kannada_text": "",
        "kannada_source": "",
        "kannada_error": "",
        "paragraph_view_mode": "Show Both",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _get_ice_servers_config() -> List[Dict[str, Any]]:
    """Return WebRTC ICE servers, with optional SIGNA_ICE_SERVERS_JSON override."""
    raw_cfg = os.environ.get("SIGNA_ICE_SERVERS_JSON", "").strip()
    if not raw_cfg:
        try:
            raw_cfg = str(st.secrets.get("SIGNA_ICE_SERVERS_JSON", "")).strip()
        except Exception:
            raw_cfg = ""
    if raw_cfg:
        try:
            parsed = json.loads(raw_cfg)
            if isinstance(parsed, list) and parsed:
                return parsed
        except Exception:
            pass
    return [
        {
            "urls": [
                "stun:stun.l.google.com:19302",
                "stun:stun1.l.google.com:19302",
            ]
        }
    ]


_WEBCAM_BRIDGE_DIR = Path(__file__).parent / "webcam_bridge"
_webcam_bridge_component = components.declare_component(
    "signa_webcam_bridge",
    path=str(_WEBCAM_BRIDGE_DIR),
)


def _get_external_processor(
    session_key: str = "browser_processor",
    *,
    min_detection_confidence: float = 0.42,
    min_presence_confidence: float = 0.38,
    min_tracking_confidence: float = 0.38,
    landmark_stride: int = DEFAULT_LANDMARK_STRIDE,
    inference_stride: int = DEFAULT_INFERENCE_STRIDE,
    smoothing_window: int = DEFAULT_SMOOTHING_WINDOW,
    stability_frames: int = DEFAULT_STABILITY_FRAMES,
    min_ready_frames: Optional[int] = None,
) -> RealtimeVideoProcessor:
    """Return an isolated per-session processor for cloud browser or WebRTC video."""
    proc = st.session_state.get(session_key)
    recognizer = get_recognizer()
    hands_needed = (
        2
        if (
            not recognizer.is_model_available
            or recognizer.feature_mode in ("two_hands", "two_hands_rel", "multimodal", "multimodal_pose")
        )
        else 1
    )
    if not isinstance(proc, RealtimeVideoProcessor):
        detector = HandDetector(
            max_num_hands=hands_needed,
            min_detection_confidence=min_detection_confidence,
            min_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        weakref.finalize(detector, detector.close)
        proc = RealtimeVideoProcessor(
            webcam=None,
            detector=detector,
            recognizer=recognizer,
        )
        st.session_state[session_key] = proc

    proc.configure(
        mirror_feed=True,
        landmark_stride=landmark_stride,
        inference_stride=inference_stride,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        smoothing_window=smoothing_window,
        stability_frames=stability_frames,
        cooldown_seconds=DEFAULT_COOLDOWN_SECONDS,
        require_release=DEFAULT_REQUIRE_RELEASE_BEFORE_REPEAT,
        max_hands=hands_needed,
        public_overlay=True,
        min_ready_frames=min_ready_frames,
    )
    return proc


def _get_webrtc_processor() -> RealtimeVideoProcessor:
    """Return an isolated per-session processor for browser WebRTC streams."""
    return _get_external_processor(
        "webrtc_processor",
        min_detection_confidence=0.42,
        min_presence_confidence=0.38,
        min_tracking_confidence=0.38,
    )


def release_active_camera_if_leaving(target_page: str) -> None:
    uid = st.session_state.get("session_uid")
    proc = get_video_processor()
    if target_page != "Sign Recognition":
        if st.session_state.live_running or proc.is_owned_by(uid):
            if proc.is_owned_by(uid):
                proc.stop()
            st.session_state.live_running = False
        for ext_key, active_flag in (("webrtc_processor", "webrtc_active"), ("browser_processor", "browser_active")):
            ext_proc = st.session_state.get(ext_key)
            if isinstance(ext_proc, RealtimeVideoProcessor):
                ext_proc.stop_external_session()
            st.session_state[active_flag] = False


def navigate_to(page_name: str) -> None:
    if page_name in PAGE_KEYS:
        release_active_camera_if_leaving(page_name)
        st.session_state.nav_page = page_name


def start_recognition_camera(camera_err_msg: str) -> None:
    proc = get_video_processor()
    recognizer = get_recognizer()
    hands_needed = (
        2
        if recognizer.feature_mode in ("two_hands", "two_hands_rel", "multimodal", "multimodal_pose")
        else 1
    )
    proc.configure(
        mirror_feed=True,
        landmark_stride=DEFAULT_LANDMARK_STRIDE,
        inference_stride=DEFAULT_INFERENCE_STRIDE,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        smoothing_window=DEFAULT_SMOOTHING_WINDOW,
        stability_frames=DEFAULT_STABILITY_FRAMES,
        cooldown_seconds=DEFAULT_COOLDOWN_SECONDS,
        require_release=DEFAULT_REQUIRE_RELEASE_BEFORE_REPEAT,
        max_hands=hands_needed,
        public_overlay=True,
    )
    ok, _ = proc.start(
        DEFAULT_CAMERA_INDEX,
        owner_session_id=st.session_state.get("session_uid"),
    )
    if ok:
        st.session_state.live_running = True
        st.session_state.live_camera_error = ""
    else:
        st.session_state.live_running = False
        st.session_state.live_camera_error = camera_err_msg


def stop_recognition_camera() -> None:
    proc = get_video_processor()
    if proc.is_owned_by(st.session_state.get("session_uid")) or proc.is_running:
        proc.stop()
    st.session_state.live_running = False


def clear_gestured_words(mode: Any = False) -> None:
    if mode is True or mode == "webrtc":
        _get_webrtc_processor().clear_text()
    elif mode == "browser":
        _get_external_processor("browser_processor").clear_text()
    else:
        get_video_processor().clear_text()
    st.session_state["kannada_text"] = ""
    st.session_state["kannada_source"] = ""
    st.session_state["kannada_error"] = ""
    st.session_state["paragraph_view_mode"] = "Show Both"


def _render_brand_mark(cfg: Dict[str, Any], size: int = 36) -> str:
    branding = cfg["branding"]
    logo_uri = load_uploaded_image_data_uri(branding.get("logo_image"))
    if logo_uri:
        return (
            f'<img src="{logo_uri}" alt="Brand logo" '
            f'style="width:{size}px; height:{size}px; border-radius:10px; object-fit:contain; flex-shrink:0;"/>'
        )
    initial = (branding.get("website_name") or "S").strip()[:1].upper() or "S"
    if initial == "S":
        return render_signa_logo_svg(size)
    primary = cfg["design"]["primary_color"]
    accent = cfg["design"]["accent_color"]
    font_px = max(14, int(round(size * 0.52)))
    return (
        f'<span style="display:inline-flex; align-items:center; justify-content:center; '
        f'width:{size}px; height:{size}px; border-radius:10px; flex-shrink:0; '
        f'background:linear-gradient(135deg, {primary} 0%, {accent} 100%); '
        f'color:#FFFFFF; font-weight:800; font-size:{font_px}px;">{html.escape(initial)}</span>'
    )


def _format_structured_lines(raw_text: str) -> str:
    lines = [ln.strip() for ln in str(raw_text or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    if len(lines) == 1:
        return html.escape(lines[0])
    rendered = []
    for ln in lines:
        if ":" in ln:
            head, tail = ln.split(":", 1)
            rendered.append(
                f"&bull; <strong>{html.escape(head.strip())}:</strong> {html.escape(tail.strip())}"
            )
        else:
            rendered.append(f"&bull; {html.escape(ln)}")
    return "<br/>".join(rendered)


# ==============================================================================
# HEADER & FOOTER
# ==============================================================================
def render_top_header(active_page: str, cfg: Dict[str, Any]) -> None:
    branding = cfg["branding"]
    nav_labels = cfg["footer"]["nav_labels"]
    col_brand, col_nav = st.columns([1.55, 2.35], vertical_alignment="center")

    with col_brand:
        st.html(
            '<div class="nav-brand-wrap">'
            f'{_render_brand_mark(cfg, 36)}'
            '<div>'
            f'<div class="nav-brand-name">{html.escape(branding["website_name"])}</div>'
            f'<div class="nav-brand-sub">{html.escape(branding["brand_subtitle"])}</div>'
            '</div>'
            '</div>'
        )

    with col_nav:
        n1, n2, n3, n4 = st.columns(4, gap="small")
        for col, page_key in zip([n1, n2, n3, n4], PAGE_KEYS):
            with col:
                btn_type = "secondary" if page_key == active_page else "tertiary"
                st.button(
                    nav_labels.get(page_key, page_key),
                    key=f"header_nav_{page_key}",
                    type=btn_type,
                    width="stretch",
                    on_click=navigate_to,
                    args=(page_key,),
                )

    st.html('<hr class="nav-divider"/>')


def render_public_footer(cfg: Dict[str, Any]) -> None:
    branding = cfg["branding"]
    footer = cfg["footer"]
    nav_labels = footer["nav_labels"]
    brand_line = branding.get("footer_brand_description") or footer["description"]
    extra_footer_desc = (
        f'<div class="card-body" style="font-size:0.84rem; margin-top:0.2rem;">{html.escape(footer["description"])}</div>'
        if footer.get("description") and footer["description"] != brand_line
        else ""
    )

    st.html(
        '<div class="public-footer-wrap">'
        '<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.75rem;">'
        '<div>'
        '<div style="display:flex; align-items:center; gap:0.65rem;">'
        f'{_render_brand_mark(cfg, 28)}'
        f'<span style="font-weight:800; font-size:0.98rem;">{html.escape(branding["website_name"])}</span>'
        f'<span class="card-body" style="margin:0;">&mdash; {html.escape(brand_line)}</span>'
        '</div>'
        f'{extra_footer_desc}'
        '</div>'
        f'<div class="public-footer-meta" style="margin-top:0;">{html.escape(footer["copyright_text"])}</div>'
        '</div>'
        '</div>'
    )
    if footer.get("show_footer_nav"):
        _, links_col = st.columns([1.6, 2.0])
        with links_col:
            l1, l2, l3, l4 = st.columns(4, gap="small")
            for col, page_key in zip([l1, l2, l3, l4], PAGE_KEYS):
                with col:
                    st.button(
                        nav_labels.get(page_key, page_key),
                        key=f"footer_nav_{page_key}",
                        type="tertiary",
                        width="stretch",
                        on_click=navigate_to,
                        args=(page_key,),
                    )


# ==============================================================================
# 1. HOME PAGE
# ==============================================================================
def render_home_page(cfg: Dict[str, Any]) -> None:
    home = cfg["home"]
    hero_left, hero_right = st.columns([1.08, 1.0], gap="medium", vertical_alignment="center")

    with hero_left:
        st.html(
            '<div class="signa-hero">'
            f'<div class="signa-hero-pill">{html.escape(home["hero_badge"])}</div>'
            f'<h1 class="signa-hero-title">{html.escape(home["hero_heading"])}</h1>'
            f'<div class="signa-hero-support">{html.escape(home["hero_subtitle"])}</div>'
            f'<p class="signa-hero-desc">{html.escape(home["hero_description"])}</p>'
            '</div>'
        )

        c1, c2 = st.columns([1.1, 1.0], gap="small")
        with c1:
            st.button(
                home["primary_cta_text"],
                key="home_hero_primary",
                type="primary",
                width="stretch",
                on_click=navigate_to,
                args=("Sign Recognition",),
            )
        with c2:
            st.button(
                home["secondary_cta_text"],
                key="home_hero_secondary",
                type="secondary",
                width="stretch",
                on_click=navigate_to,
                args=("About Signa",),
            )

    with hero_right:
        hero_uri = load_uploaded_image_data_uri(home.get("hero_image"))
        if hero_uri:
            st.image(hero_uri, width="stretch")
        else:
            st.image(render_accessibility_hero_svg(), width="stretch")

    st.html(
        f'<h2 class="section-heading">{html.escape(home["features_heading"])}</h2>'
        f'<p class="section-sub">{html.escape(home["features_subtitle"])}</p>'
    )

    cards = ['<div class="signa-grid-4">']
    for idx, card in enumerate(home["feature_cards"]):
        cls = "feature-card teal" if idx % 2 == 1 else "feature-card"
        cards.append(
            f'<div class="{cls}">'
            f'<div class="card-title">{html.escape(card["title"])}</div>'
            f'<div class="card-body">{html.escape(card["description"])}</div>'
            '</div>'
        )
    cards.append("</div>")
    st.html("".join(cards))

    st.html(
        f'<h2 class="section-heading">{html.escape(home["steps_heading"])}</h2>'
        f'<p class="section-sub">{html.escape(home["steps_subtitle"])}</p>'
    )
    step_html = ['<div class="signa-grid-3">']
    for idx, step_item in enumerate(home["steps"]):
        step_html.append(
            '<div class="step-card">'
            f'<div class="step-num">{idx + 1}</div>'
            f'<div class="card-title">{html.escape(step_item["title"])}</div>'
            f'<div class="card-body">{html.escape(step_item["description"])}</div>'
            '</div>'
        )
    step_html.append("</div>")
    st.html("".join(step_html))

    st.html(
        '<div class="cta-banner">'
        f'<div style="font-size:1.3rem; font-weight:800; margin-bottom:0.3rem;">{html.escape(home["cta_heading"])}</div>'
        f'<div class="card-body">{html.escape(home["cta_description"])}</div>'
        '</div>'
    )


# ==============================================================================
# 2. SIGN RECOGNITION PAGE
# ==============================================================================
def _render_camera_preview(
    slot,
    data_uri: Optional[str],
    frame_rgb,
    wait_title: str,
    wait_subtitle: str,
) -> None:
    if data_uri is not None:
        slot.image(data_uri, width="stretch")
    elif frame_rgb is not None:
        slot.image(frame_rgb, channels="RGB", width="stretch")
    else:
        slot.html(
            '<div class="camera-idle-card">'
            f'<div style="font-size:1.08rem; font-weight:700; margin-bottom:0.35rem;">{html.escape(wait_title)}</div>'
            f'<div style="font-size:0.9rem; opacity:0.8;">{html.escape(wait_subtitle)}</div>'
            '</div>'
        )


def _render_running_word_card(snap: ProcessorSnapshot, conf_threshold: float, rec_cfg: Dict[str, str]) -> str:
    kicker = html.escape(rec_cfg["recognized_word_heading"])
    if not snap.model_ready:
        return (
            '<div class="word-display-card" style="border-color:#FDE68A; background:#FFFBEB;">'
            f'<div class="word-display-kicker" style="color:#92400E;">{kicker}</div>'
            f'<div class="word-display-value" style="font-size:1.45rem; color:#92400E;">{html.escape(rec_cfg["service_unavailable_message"])}</div>'
            '</div>'
        )

    if not snap.running:
        return (
            '<div class="word-display-card">'
            f'<div class="word-display-kicker">{kicker}</div>'
            '<div class="word-display-value" style="font-size:1.65rem; opacity:0.75;">Ready</div>'
            '</div>'
        )

    if not snap.hand_detected:
        return (
            '<div class="word-display-card">'
            f'<div class="word-display-kicker">{kicker}</div>'
            '<div class="word-display-value" style="font-size:1.75rem; opacity:0.75;">&mdash;</div>'
            '</div>'
        )

    if snap.predicted_label is None or is_reject_label(snap.predicted_label):
        return (
            '<div class="word-display-card">'
            f'<div class="word-display-kicker">{kicker}</div>'
            '<div class="word-display-value" style="font-size:1.75rem; color:var(--primary-blue);">...</div>'
            '</div>'
        )

    if snap.confidence < conf_threshold or getattr(snap, "margin", 1.0) < DEFAULT_MARGIN_THRESHOLD:
        return (
            '<div class="word-display-card" style="border-color:#FDE68A; background:#FFFBEB;">'
            f'<div class="word-display-kicker" style="color:#92400E;">{kicker}</div>'
            f'<div class="word-display-value" style="font-size:1.4rem; color:#92400E;">{html.escape(rec_cfg["unrecognized_message"])}</div>'
            '</div>'
        )

    friendly_word = format_sign_label(snap.predicted_label)
    return (
        '<div class="word-display-card" style="border-color:#99F6E4;">'
        f'<div class="word-display-kicker" style="color:var(--teal-accent);">{kicker}</div>'
        f'<div class="word-display-value" style="color:var(--teal-accent);">{html.escape(friendly_word)}</div>'
        '</div>'
    )


def _resolve_visitor_tz_offset() -> Optional[int]:
    """Return visitor's JS-convention timezone offset (minutes west of UTC) when available."""
    saved = st.session_state.get("browser_tz_offset")
    if saved is not None:
        try:
            return int(saved)
        except (TypeError, ValueError):
            pass
    try:
        ctx_off = getattr(st.context, "timezone_offset", None)
        if ctx_off is not None:
            return int(ctx_off)
    except Exception:
        pass
    return None


def _resolve_visitor_tz_name() -> Optional[str]:
    try:
        tz_name = getattr(st.context, "timezone", None)
        return str(tz_name) if tz_name else None
    except Exception:
        return None


def _render_gestured_words_card(history: List[Any], rec_cfg: Dict[str, str]) -> str:
    heading = html.escape(rec_cfg["gestured_words_heading"])
    if not history:
        inner = f'<div class="gestured-words-empty">{html.escape(rec_cfg["empty_recognition_message"])}</div>'
    else:
        tz_off = _resolve_visitor_tz_offset()
        tz_name = _resolve_visitor_tz_name()
        rows = []
        for ev in history:
            word_txt = html.escape(format_sign_label(ev.gesture))
            if getattr(ev, "epoch_utc", None) is not None and (tz_off is not None or tz_name):
                formatted_time = format_event_timestamp(ev.epoch_utc, tz_offset_minutes=tz_off, tz_name=tz_name)
            else:
                formatted_time = str(ev.timestamp)
            time_txt = html.escape(formatted_time)
            rows.append(
                '<div class="gestured-word-row">'
                f'<span class="gestured-word-text">{word_txt}</span>'
                f'<span class="gestured-word-time">{time_txt}</span>'
                '</div>'
            )
        inner = f'<div class="gestured-words-list">{"".join(rows)}</div>'
    return (
        '<div class="gestured-words-card">'
        f'<div class="gestured-words-title">{heading}</div>'
        f'{inner}'
        '</div>'
    )


def build_english_paragraph(history: List[Any]) -> str:
    """Build the ordered English paragraph string from recognized word history."""
    if not history:
        return ""
    ordered_words = [format_sign_label(ev.gesture) for ev in reversed(history)]
    return " ".join(w for w in ordered_words if w).strip()


def _render_paragraph_card(history: List[Any], rec_cfg: Dict[str, str]) -> str:
    heading = html.escape(rec_cfg["paragraph_heading"])
    paragraph = build_english_paragraph(history)
    if not paragraph:
        body = (
            '<div class="text-output-box">'
            f'<span class="text-output-placeholder">{html.escape(rec_cfg["empty_paragraph_message"])}</span>'
            '</div>'
        )
    else:
        body = f'<div class="text-output-box">{html.escape(paragraph)}</div>'
    return (
        '<div class="text-output-card" style="margin-top:0.85rem;">'
        f'<div class="text-output-label">{heading}</div>'
        f'{body}'
        '</div>'
    )


def _render_kannada_card_html(kannada_text: str) -> str:
    return (
        '<div class="text-output-card kannada-output-card" style="margin-top:0.65rem;">'
        '<div class="text-output-label kannada-output-label">Kannada Translation</div>'
        f'<div class="text-output-box kannada-output-box" lang="kn">{html.escape(kannada_text)}</div>'
        '</div>'
    )


def _render_copy_kannada_button(kannada_text: str, cfg: Dict[str, Any]) -> None:
    text_json = json.dumps(kannada_text, ensure_ascii=False)
    border = html.escape(cfg["design"].get("border_color", "#DCE7EF"))
    primary = html.escape(cfg["design"].get("primary_color", "#0284C7"))
    txt_col = html.escape(cfg["design"].get("main_text_color", "#172033"))
    btn_r = int(cfg["design"].get("button_border_radius_px", 10))
    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <head><meta charset="utf-8"/></head>
        <body style="margin:0;padding:0;background:transparent;overflow:hidden;font-family:Inter,'Segoe UI',sans-serif;">
          <button id="copyKnBtn" type="button" style="
            height:38px; padding:0 16px; border-radius:{btn_r}px;
            background:#FFFFFF; color:{txt_col}; border:1px solid {border};
            font-size:13.5px; font-weight:600; cursor:pointer; width:100%;
            transition:border-color 140ms ease, color 140ms ease;">
            Copy Kannada Output
          </button>
          <script>
            (function() {{
              var val = {text_json};
              var btn = document.getElementById("copyKnBtn");
              btn.addEventListener("mouseenter", function() {{ btn.style.borderColor = "{primary}"; }});
              btn.addEventListener("mouseleave", function() {{ btn.style.borderColor = "{border}"; }});
              btn.addEventListener("click", function() {{
                function markCopied() {{
                  btn.textContent = "Copied Kannada Translation";
                  btn.style.color = "{primary}";
                  btn.style.borderColor = "{primary}";
                  setTimeout(function() {{
                    btn.textContent = "Copy Kannada Output";
                    btn.style.color = "{txt_col}";
                    btn.style.borderColor = "{border}";
                  }}, 1800);
                }}
                if (navigator.clipboard && navigator.clipboard.writeText) {{
                  navigator.clipboard.writeText(val).then(markCopied).catch(function() {{
                    fallbackCopy();
                  }});
                }} else {{
                  fallbackCopy();
                }}
                function fallbackCopy() {{
                  var ta = document.createElement("textarea");
                  ta.value = val;
                  ta.style.position = "fixed";
                  ta.style.opacity = "0";
                  document.body.appendChild(ta);
                  ta.focus();
                  ta.select();
                  try {{ document.execCommand("copy"); markCopied(); }} catch (e) {{}}
                  document.body.removeChild(ta);
                }}
              }});
            }})();
          </script>
        </body>
        </html>
        """,
        height=42,
    )


def _on_para_view_change(widget_key: str) -> None:
    st.session_state["paragraph_view_mode"] = st.session_state.get(widget_key, "Show Both")


def _render_kannada_translation_section(
    cfg: Dict[str, Any],
    *,
    get_current_history,
    key_prefix: str,
    allow_click_while_streaming: bool = False,
) -> bool:
    """
    Render the Translate to Kannada controls, Show English / Show Kannada view toggle,
    loading state, error feedback, and Kannada Unicode card below the English paragraph.

    Returns:
        True if the English paragraph card should be displayed; False if user selected Show Kannada only.
    """
    current_para = build_english_paragraph(get_current_history())

    c_btn, c_view = st.columns([1.0, 1.35], vertical_alignment="center")
    with c_btn:
        clicked = st.button(
            "Translate to Kannada",
            key=f"{key_prefix}_translate_kn",
            type="secondary",
            width="stretch",
            disabled=(not current_para) and (not allow_click_while_streaming),
        )
    toggle_slot = c_view.empty()

    if clicked:
        fresh_para = build_english_paragraph(get_current_history())
        if not fresh_para:
            st.session_state["kannada_error"] = "Generate an English paragraph first before translating to Kannada."
        else:
            with st.spinner("Translating paragraph to Kannada..."):
                res = translate_english_to_kannada(fresh_para)
            if res.ok:
                st.session_state["kannada_text"] = res.translated_text
                st.session_state["kannada_source"] = res.source_text
                st.session_state["kannada_error"] = ""
                if st.session_state.get("paragraph_view_mode") not in ("Show Both", "Show English", "Show Kannada"):
                    st.session_state["paragraph_view_mode"] = "Show Both"
            else:
                st.session_state["kannada_error"] = res.error_message

    kn_err = st.session_state.get("kannada_error", "")
    if kn_err:
        st.error(kn_err)

    kn_text = st.session_state.get("kannada_text", "").strip()
    view_mode = st.session_state.get("paragraph_view_mode", "Show Both")
    if kn_text:
        view_options = ["Show Both", "Show English", "Show Kannada"]
        if view_mode not in view_options:
            view_mode = "Show Both"
        w_key = f"{key_prefix}_para_view"
        with toggle_slot:
            view_mode = st.radio(
                "Output Display",
                options=view_options,
                index=view_options.index(view_mode),
                horizontal=True,
                label_visibility="collapsed",
                key=w_key,
                on_change=_on_para_view_change,
                args=(w_key,),
            )
        st.session_state["paragraph_view_mode"] = view_mode

    if kn_text and view_mode != "Show English":
        if current_para and st.session_state.get("kannada_source") != current_para:
            st.caption("English paragraph updated — click Translate to Kannada to refresh.")
        st.html(_render_kannada_card_html(kn_text))
        _render_copy_kannada_button(kn_text, cfg)

    return not (kn_text and view_mode == "Show Kannada")


def _word_state_signature(snap: ProcessorSnapshot) -> tuple:
    return (
        snap.running,
        snap.model_ready,
        snap.hand_detected,
        snap.predicted_label,
        bool(
            snap.predicted_label is not None
            and not is_reject_label(snap.predicted_label)
            and snap.confidence >= DEFAULT_CONFIDENCE_THRESHOLD
            and getattr(snap, "margin", 1.0) >= DEFAULT_MARGIN_THRESHOLD
        ),
    )


def _render_webrtc_recognition_workspace(
    cfg: Dict[str, Any],
    rec_cfg: Dict[str, Any],
    cam_err_msg: str,
) -> None:
    try:
        import av
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
    except ImportError:
        st.error(cam_err_msg)
        return

    recognizer = get_recognizer()
    recognizer.sync_with_disk()
    proc = _get_webrtc_processor()
    hands_needed = (
        2
        if (
            not recognizer.is_model_available
            or recognizer.feature_mode in ("two_hands", "two_hands_rel", "multimodal", "multimodal_pose")
        )
        else 1
    )
    proc.configure(
        mirror_feed=True,
        landmark_stride=DEFAULT_LANDMARK_STRIDE,
        inference_stride=DEFAULT_INFERENCE_STRIDE,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        smoothing_window=DEFAULT_SMOOTHING_WINDOW,
        stability_frames=DEFAULT_STABILITY_FRAMES,
        cooldown_seconds=DEFAULT_COOLDOWN_SECONDS,
        require_release=DEFAULT_REQUIRE_RELEASE_BEFORE_REPEAT,
        max_hands=hands_needed,
        public_overlay=True,
    )

    header_slot = st.empty()
    left_col, right_col = st.columns([1.3, 1.0], gap="large")

    def _webrtc_frame_callback(frame: "av.VideoFrame") -> "av.VideoFrame":
        bgr_frame = frame.to_ndarray(format="bgr24")
        out_rgb = proc.process_external_bgr_frame(bgr_frame)
        return av.VideoFrame.from_ndarray(out_rgb, format="rgb24")

    with left_col:
        ctx = webrtc_streamer(
            key="signa_webrtc_recognition",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration={"iceServers": _get_ice_servers_config()},
            media_stream_constraints={
                "video": {"width": {"ideal": FRAME_WIDTH}, "height": {"ideal": 480}},
                "audio": False,
            },
            video_frame_callback=_webrtc_frame_callback,
            async_processing=True,
            sendback_audio=False,
            media_toggle_controls=False,
            translations={
                "start": rec_cfg["start_button_label"],
                "stop": rec_cfg["stop_button_label"],
                "device_access_denied": cam_err_msg,
                "device_not_available": cam_err_msg,
                "media_api_not_available": cam_err_msg,
            },
            video_html_attrs={
                "style": {
                    "width": "100%",
                    "borderRadius": f"{int(cfg['design'].get('card_border_radius_px', 14))}px",
                    "border": f"1px solid {cfg['design']['border_color']}",
                },
                "autoPlay": True,
                "controls": False,
                "muted": True,
            },
        )
        paragraph_slot = st.empty()
        show_eng_webrtc = _render_kannada_translation_section(
            cfg,
            get_current_history=lambda: proc.get_snapshot(update_heartbeat=False).history,
            key_prefix="webrtc",
            allow_click_while_streaming=bool(ctx.state.playing),
        )
        help_slot = st.empty()

    with right_col:
        word_slot = st.empty()
        words_slot = st.empty()
        st.button(
            rec_cfg["clear_button_label"],
            key="rec_clear_words_webrtc",
            type="secondary",
            width="stretch",
            on_click=clear_gestured_words,
            args=(True,),
        )

    is_playing = bool(ctx.state.playing)
    st.session_state["webrtc_active"] = is_playing

    if not is_playing:
        extra_note = _supported_signs_caption(recognizer)
        with header_slot.container():
            st.subheader(rec_cfg["page_heading"])
            st.caption(rec_cfg["page_subtitle"])
            if extra_note:
                st.caption(extra_note)
        proc.stop_external_session()
        snap_idle = proc.get_snapshot(update_heartbeat=False)
        word_slot.html(_render_running_word_card(snap_idle, DEFAULT_CONFIDENCE_THRESHOLD, rec_cfg))
        words_slot.html(_render_gestured_words_card(snap_idle.history, rec_cfg))
        if show_eng_webrtc:
            paragraph_slot.html(_render_paragraph_card(snap_idle.history, rec_cfg))
        else:
            paragraph_slot.empty()
        if rec_cfg.get("help_instructions"):
            help_slot.caption(rec_cfg["help_instructions"])
        return

    header_slot.empty()
    help_slot.empty()
    last_word_sig = None
    last_hist_rev = -1

    while True:
        snap = proc.get_snapshot(update_heartbeat=True)
        word_sig = _word_state_signature(snap)
        if word_sig != last_word_sig:
            last_word_sig = word_sig
            word_slot.html(_render_running_word_card(snap, DEFAULT_CONFIDENCE_THRESHOLD, rec_cfg))
        if snap.text_revision != last_hist_rev:
            last_hist_rev = snap.text_revision
            words_slot.html(_render_gestured_words_card(snap.history, rec_cfg))
            if show_eng_webrtc:
                paragraph_slot.html(_render_paragraph_card(snap.history, rec_cfg))
            else:
                paragraph_slot.empty()
        time.sleep(0.06)


def _supported_signs_caption(recognizer: SignRecognizer) -> str:
    """Return an optional summary caption when more than 4 classes are loaded."""
    supported = (
        recognizer.all_supported_classes()
        if hasattr(recognizer, "all_supported_classes")
        else list(recognizer.class_names)
    )
    if not (recognizer.is_model_available and len(supported) > 4):
        return ""
    formatted = [format_sign_label(lbl) for lbl in supported]
    preview_words = ", ".join(formatted[:16])
    suffix = f", ... (+{len(formatted) - 16} more)" if len(formatted) > 16 else ""
    return f"Currently supported signs ({len(formatted)}): {preview_words}{suffix}"


def _consume_bridge_payload(
    proc: RealtimeVideoProcessor,
    payload: Any,
    cam_err_msg: str,
) -> None:
    """Idempotently consume a browser camera component payload once per sequence number."""
    if not isinstance(payload, dict):
        return
    if payload.get("tz_offset_min") is not None:
        try:
            tz_off = int(payload["tz_offset_min"])
            st.session_state["browser_tz_offset"] = tz_off
            proc.set_timezone_offset(tz_off)
        except (TypeError, ValueError):
            pass
    elif _resolve_visitor_tz_offset() is not None:
        proc.set_timezone_offset(_resolve_visitor_tz_offset())
    seq = int(payload.get("seq", 0) or 0)
    if payload.get("active") and payload.get("frame"):
        st.session_state["browser_active"] = True
        st.session_state["browser_cam_error"] = ""
        if seq != st.session_state.get("bridge_last_seq", -1):
            st.session_state["bridge_last_seq"] = seq
            proc.process_jpeg_base64_frame(payload["frame"])
            st.session_state["bridge_tick"] = int(st.session_state.get("bridge_tick", 0)) + 1
    elif payload.get("stopped") or payload.get("active") is False:
        if st.session_state.get("browser_active"):
            proc.stop_external_session()
        st.session_state["browser_active"] = False
        if payload.get("error"):
            st.session_state["browser_cam_error"] = cam_err_msg


@st.fragment
def _render_browser_bridge_workspace(
    cfg: Dict[str, Any],
    rec_cfg: Dict[str, Any],
    cam_err_msg: str,
) -> None:
    """Render zero-NAT HTTPS browser camera bridge + live MediaPipe overlay inside an isolated fragment."""
    recognizer = get_recognizer()
    recognizer.sync_with_disk()
    proc = _get_external_processor(
        "browser_processor",
        min_detection_confidence=0.40,
        min_presence_confidence=0.38,
        min_tracking_confidence=0.38,
        landmark_stride=1,
        inference_stride=1,
        smoothing_window=2,
        stability_frames=2,
        min_ready_frames=12,
    )

    # Pre-consume keyed state before rendering component so landmark overlay has zero frame lag
    _consume_bridge_payload(proc, st.session_state.get("signa_browser_cam"), cam_err_msg)
    pre_snap = proc.get_snapshot(update_heartbeat=False)
    render_tick = int(st.session_state.get("bridge_tick", 0))

    header_slot = st.empty()
    left_col, right_col = st.columns([1.3, 1.0], gap="large")

    with left_col:
        payload = _webcam_bridge_component(
            key="signa_browser_cam",
            default=None,
            start_label=rec_cfg["start_button_label"],
            stop_label=rec_cfg["stop_button_label"],
            camera_instructions=rec_cfg["camera_instructions"],
            camera_error_msg=cam_err_msg,
            primary_color=cfg["design"].get("primary_color", "#0284C7"),
            border_color=cfg["design"].get("border_color", "#DCE7EF"),
            secondary_bg=cfg["design"].get("secondary_background", "#F5FAFD"),
            text_color=cfg["design"].get("main_text_color", "#172033"),
            secondary_text=cfg["design"].get("secondary_text_color", "#526277"),
            card_radius=int(cfg["design"].get("card_border_radius_px", 14)),
            mirror_feed=True,
            hand_detected=bool(pre_snap.hand_detected),
            hands=list(pre_snap.detected_hands_payload),
            backend_error="",
            render_tick=render_tick,
        )
        error_slot = st.empty()
        paragraph_slot = st.empty()
        show_eng_browser = _render_kannada_translation_section(
            cfg,
            get_current_history=lambda: proc.get_snapshot(update_heartbeat=False).history,
            key_prefix="browser",
            allow_click_while_streaming=False,
        )
        help_slot = st.empty()

    with right_col:
        word_slot = st.empty()
        words_slot = st.empty()
        st.button(
            rec_cfg["clear_button_label"],
            key="rec_clear_words_browser",
            type="secondary",
            width="stretch",
            on_click=clear_gestured_words,
            args=("browser",),
        )

    _consume_bridge_payload(proc, payload, cam_err_msg)
    snap = proc.get_snapshot(update_heartbeat=False)

    is_active = bool(st.session_state.get("browser_active", False))
    if not is_active:
        extra_note = _supported_signs_caption(recognizer)
        with header_slot.container():
            st.subheader(rec_cfg["page_heading"])
            st.caption(rec_cfg["page_subtitle"])
            if extra_note:
                st.caption(extra_note)
        if rec_cfg.get("help_instructions"):
            help_slot.caption(rec_cfg["help_instructions"])
    else:
        header_slot.empty()
        help_slot.empty()

    if snap.last_error:
        print(f"[Signa Cloud Runtime] {snap.last_error}", flush=True)
        err_text = rec_cfg.get(
            "service_unavailable_message",
            "Sign recognition service is temporarily unavailable. Please try again shortly.",
        )
    else:
        err_text = st.session_state.get("browser_cam_error") or ""
    if err_text:
        error_slot.error(err_text)

    word_slot.html(_render_running_word_card(snap, DEFAULT_CONFIDENCE_THRESHOLD, rec_cfg))
    words_slot.html(_render_gestured_words_card(snap.history, rec_cfg))
    if show_eng_browser:
        paragraph_slot.html(_render_paragraph_card(snap.history, rec_cfg))
    else:
        paragraph_slot.empty()


def render_sign_recognition_page(cfg: Dict[str, Any]) -> None:
    rec_cfg = cfg["recognition"]
    cam_err_msg = rec_cfg["camera_unavailable_message"]
    backend_mode = detect_camera_backend_mode()
    if backend_mode == "browser":
        _render_browser_bridge_workspace(cfg, rec_cfg, cam_err_msg)
        return
    if backend_mode == "webrtc":
        _render_webrtc_recognition_workspace(cfg, rec_cfg, cam_err_msg)
        return

    recognizer = get_recognizer()
    recognizer.sync_with_disk()
    processor = get_video_processor()
    uid = st.session_state.get("session_uid")

    if st.session_state.live_running and (not processor.is_running or not processor.is_owned_by(uid)):
        if not processor.is_running:
            snap_check = processor.get_snapshot(update_heartbeat=False)
            if snap_check.last_error:
                st.session_state.live_camera_error = cam_err_msg
        st.session_state.live_running = False
    elif not st.session_state.live_running and processor.is_running and processor.is_owned_by(uid):
        processor.stop()

    is_streaming = bool(st.session_state.live_running and processor.is_owned_by(uid))

    if not is_streaming:
        st.subheader(rec_cfg["page_heading"])
        st.caption(rec_cfg["page_subtitle"])
        extra_note = _supported_signs_caption(recognizer)
        if extra_note:
            st.caption(extra_note)

    left_col, right_col = st.columns([1.3, 1.0], gap="large")

    with left_col:
        b1, b2 = st.columns(2, gap="small")
        with b1:
            st.button(
                rec_cfg["start_button_label"],
                key="rec_start_cam",
                type="primary",
                width="stretch",
                disabled=st.session_state.live_running,
                on_click=start_recognition_camera,
                args=(cam_err_msg,),
            )
        with b2:
            st.button(
                rec_cfg["stop_button_label"],
                key="rec_stop_cam",
                type="secondary",
                width="stretch",
                disabled=not st.session_state.live_running,
                on_click=stop_recognition_camera,
            )

        error_slot = st.empty()
        video_slot = st.empty()
        paragraph_slot = st.empty()
        show_eng_local = _render_kannada_translation_section(
            cfg,
            get_current_history=lambda: processor.get_snapshot(update_heartbeat=False).history,
            key_prefix="local",
            allow_click_while_streaming=is_streaming,
        )
        if not is_streaming and rec_cfg.get("help_instructions"):
            st.caption(rec_cfg["help_instructions"])

    with right_col:
        word_slot = st.empty()
        words_slot = st.empty()
        st.button(
            rec_cfg["clear_button_label"],
            key="rec_clear_words",
            type="secondary",
            width="stretch",
            on_click=clear_gestured_words,
        )

    if st.session_state.live_camera_error:
        error_slot.error(st.session_state.live_camera_error)

    if not is_streaming:
        snap_idle = processor.get_snapshot(update_heartbeat=False)
        if snap_idle.running and not processor.is_owned_by(uid):
            snap_idle = ProcessorSnapshot(
                running=False,
                model_ready=recognizer.is_model_available,
                history=list(snap_idle.history),
            )

        video_slot.html(
            '<div class="camera-idle-card">'
            '<div style="font-size:1.08rem; font-weight:700; margin-bottom:0.4rem;">Camera Preview</div>'
            f'<div style="font-size:0.9rem; opacity:0.85; max-width:360px; margin:0 auto; line-height:1.55;">{html.escape(rec_cfg["camera_instructions"])}</div>'
            '</div>'
        )
        word_slot.html(_render_running_word_card(snap_idle, DEFAULT_CONFIDENCE_THRESHOLD, rec_cfg))
        words_slot.html(_render_gestured_words_card(snap_idle.history, rec_cfg))
        if show_eng_local:
            paragraph_slot.html(_render_paragraph_card(snap_idle.history, rec_cfg))
        else:
            paragraph_slot.empty()
        return

    # Continuous in-place webcam preview loop
    last_frame_id = -1
    last_word_sig = None
    last_hist_rev = -1
    shown_starting_card = False

    while st.session_state.live_running and processor.is_owned_by(uid):
        snap = processor.get_snapshot(update_heartbeat=True)
        if not processor.is_running and not snap.running:
            st.session_state.live_running = False
            if snap.last_error:
                st.session_state.live_camera_error = cam_err_msg
            st.rerun()
            return

        if snap.annotated_frame_data_uri is not None or snap.annotated_frame_rgb is not None:
            if snap.frame_id != last_frame_id:
                last_frame_id = snap.frame_id
                _render_camera_preview(
                    video_slot,
                    snap.annotated_frame_data_uri,
                    snap.annotated_frame_rgb,
                    "Starting Camera...",
                    "Please wait while your camera opens.",
                )
        elif not shown_starting_card:
            shown_starting_card = True
            _render_camera_preview(
                video_slot,
                None,
                None,
                "Starting Camera...",
                "Please wait while your camera opens.",
            )

        word_sig = _word_state_signature(snap)
        if word_sig != last_word_sig:
            last_word_sig = word_sig
            word_slot.html(_render_running_word_card(snap, DEFAULT_CONFIDENCE_THRESHOLD, rec_cfg))

        if snap.text_revision != last_hist_rev:
            last_hist_rev = snap.text_revision
            words_slot.html(_render_gestured_words_card(snap.history, rec_cfg))
            if show_eng_local:
                paragraph_slot.html(_render_paragraph_card(snap.history, rec_cfg))
            else:
                paragraph_slot.empty()

        time.sleep(0.022)

    if st.session_state.live_running:
        snap_end = processor.get_snapshot(update_heartbeat=False)
        if snap_end.last_error:
            st.session_state.live_camera_error = cam_err_msg
        st.session_state.live_running = False
        st.rerun()


# ==============================================================================
# 3. ABOUT SIGNA PAGE
# ==============================================================================
def render_about_page(cfg: Dict[str, Any]) -> None:
    about = cfg["about"]
    st.subheader(about["page_heading"])
    st.caption(about["page_subtitle"])

    banner_uri = load_uploaded_image_data_uri(about.get("banner_image"))
    if banner_uri:
        st.image(banner_uri, width="stretch")
        st.space("small")

    st.html(
        '<div class="signa-grid-2" style="margin-bottom:1.1rem;">'
        '<div class="about-card">'
        f'<div class="card-title">{html.escape(about["what_is_heading"])}</div>'
        f'<div class="card-body">{html.escape(about["what_is_body"])}</div>'
        '</div>'
        '<div class="about-card">'
        f'<div class="card-title">{html.escape(about["purpose_heading"])}</div>'
        f'<div class="card-body">{html.escape(about["purpose_body"])}</div>'
        '</div>'
        '</div>'
    )

    st.html(
        '<div class="signa-grid-2" style="margin-bottom:1.1rem;">'
        '<div class="about-card">'
        f'<div class="card-title">{html.escape(about["how_helps_heading"])}</div>'
        f'<div class="card-body">{_format_structured_lines(about["how_helps_body"])}</div>'
        '</div>'
        '<div class="about-card">'
        f'<div class="card-title">{html.escape(about["who_uses_heading"])}</div>'
        f'<div class="card-body">{_format_structured_lines(about["who_uses_body"])}</div>'
        '</div>'
        '</div>'
    )

    chips = "".join(
        f'<span class="sign-chip">{html.escape(sign)}</span>'
        for sign in about["supported_signs"]
    )
    st.html(
        '<div class="about-card">'
        f'<div class="card-title">{html.escape(about["capabilities_heading"])}</div>'
        '<div class="card-body">'
        f'{html.escape(about["capabilities_body"])}'
        f'<div class="sign-chip-row">{chips}</div>'
        '</div>'
        '</div>'
    )


# ==============================================================================
# 4. HELP / FAQ PAGE
# ==============================================================================
def render_faq_page(cfg: Dict[str, Any]) -> None:
    faq = cfg["faq"]
    st.subheader(faq["page_heading"])
    st.caption(faq["page_subtitle"])

    faq_uri = load_uploaded_image_data_uri(faq.get("illustration_image"))
    if faq_uri:
        st.image(faq_uri, width="stretch")
        st.space("small")

    for item in faq["items"]:
        with st.expander(item["question"], expanded=False):
            st.write(item["answer"])


# ==============================================================================
# PUBLIC ENTRYPOINT
# ==============================================================================
def run_public_site() -> None:
    cfg = load_published_config()
    st.set_page_config(
        page_title=cfg["branding"]["browser_tab_title"],
        page_icon="🤟",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    load_public_styles(cfg)
    init_public_session_state()

    current_page = st.session_state.get("nav_page", "Home")
    if current_page not in PAGE_KEYS:
        current_page = "Home"
        st.session_state.nav_page = "Home"

    proc = get_video_processor()
    uid = st.session_state.get("session_uid")
    is_live_active = bool(
        current_page == "Sign Recognition"
        and st.session_state.live_running
        and proc.is_owned_by(uid)
    )

    if not is_live_active:
        render_top_header(current_page, cfg)

    body_container = st.container()
    if not is_live_active:
        render_public_footer(cfg)

    with body_container:
        if current_page == "Home":
            render_home_page(cfg)
        elif current_page == "Sign Recognition":
            render_sign_recognition_page(cfg)
        elif current_page == "About Signa":
            render_about_page(cfg)
        elif current_page == "Help / FAQ":
            render_faq_page(cfg)
