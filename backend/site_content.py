"""
Persistent frontend content & design customization store for Signa.

Keeps editable website copy, visual theme tokens, and sanitized uploaded images
completely separate from the backend hand-landmark / GRU recognition logic.

Supports:
  - Draft storage (config/site_draft.json)
  - Published live storage (config/site_published.json)
  - Safe image validation & Pillow re-encoding (config/uploads/)
  - XSS-safe HTML escaping, hex color validation, and WCAG contrast checking
  - Self-contained Desktop / Tablet / Mobile live preview HTML generation
"""

import base64
import copy
import hashlib
import html
import io
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from backend.config import (
    CONFIG_DIR,
    SITE_DRAFT_FILE,
    SITE_PUBLISHED_FILE,
    SITE_UPLOADS_DIR,
)

HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_IMAGE_BYTES = 2 * 1024 * 1024  # 2 MB

SAFE_FONT_FAMILIES: Dict[str, Dict[str, str]] = {
    "Inter": {
        "css": "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        "import": "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap",
    },
    "Plus Jakarta Sans": {
        "css": "'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        "import": "https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap",
    },
    "DM Sans": {
        "css": "'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        "import": "https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&display=swap",
    },
    "Roboto": {
        "css": "'Roboto', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        "import": "https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap",
    },
    "Open Sans": {
        "css": "'Open Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        "import": "https://fonts.googleapis.com/css2?family=Open+Sans:wght@400;600;700&display=swap",
    },
    "System Sans": {
        "css": "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        "import": "",
    },
}

SHADOW_LEVELS: Dict[str, str] = {
    "none": "none",
    "subtle": "0 2px 14px rgba(23, 32, 51, 0.045)",
    "medium": "0 6px 22px rgba(23, 32, 51, 0.09)",
    "elevated": "0 12px 32px rgba(2, 132, 199, 0.14)",
}

PAGE_KEYS = ["Home", "Sign Recognition", "About Signa", "Help / FAQ"]


DEFAULT_SITE_CONFIG: Dict[str, Any] = {
    "branding": {
        "website_name": "Signa",
        "brand_subtitle": "Indian Sign Language Recognition Platform",
        "browser_tab_title": "Signa – Indian Sign Language Recognition Platform",
        "tagline": "Breaking Communication Barriers.",
        "supporting_tagline": "Communicate beyond words with AI-powered sign recognition.",
        "website_description": (
            "Signa helps bridge communication gaps by recognizing selected Indian Sign Language "
            "gestures through a webcam and converting them into readable text."
        ),
        "footer_brand_description": "Indian Sign Language Recognition Platform",
        "logo_image": None,
    },
    "home": {
        "hero_badge": "Signa • Indian Sign Language Recognition Platform",
        "hero_heading": "Breaking Communication Barriers.",
        "hero_subtitle": "Communicate beyond words with AI-powered sign recognition.",
        "hero_description": (
            "Signa makes communication more accessible by recognizing selected sign language "
            "gestures and converting them into readable text."
        ),
        "hero_image": None,
        "primary_cta_text": "Start Recognizing Signs",
        "secondary_cta_text": "Learn About Signa",
        "features_heading": "Making Communication Easier",
        "features_subtitle": "Designed for simplicity, clarity, and everyday accessibility through your browser.",
        "feature_cards": [
            {
                "title": "Real-Time Sign Recognition",
                "description": "Recognize supported hand gestures through your webcam.",
            },
            {
                "title": "Simple Text Conversion",
                "description": "Convert recognized signs into clear, readable text.",
            },
            {
                "title": "Easy to Use",
                "description": "A simple interface designed for an accessible experience.",
            },
            {
                "title": "Accessible Communication",
                "description": "Helping reduce communication barriers between people.",
            },
        ],
        "steps_heading": "How to Use Signa",
        "steps_subtitle": "Start translating supported signs in just three simple steps.",
        "steps": [
            {
                "title": "Open Sign Recognition.",
                "description": "Select Sign Recognition from the top navigation or hero button.",
            },
            {
                "title": "Allow camera access and perform a supported sign.",
                "description": "Grant webcam permission, press Start Camera, and show a sign clearly.",
            },
            {
                "title": "View the recognized text.",
                "description": "See each recognized sign word appear live beside your camera preview.",
            },
        ],
        "cta_heading": "Accessible Sign-to-Text Experience",
        "cta_description": "Currently supporting selected Indian Sign Language gestures: Hello, Yes, No, and Thank You.",
    },
    "recognition": {
        "page_heading": "Sign Recognition",
        "page_subtitle": "Use your camera to perform a supported sign and see it converted into text. Supported signs: Hello, Yes, No, and Thank You.",
        "camera_instructions": "Click Start Camera to view the live camera preview and running word.",
        "help_instructions": "",
        "start_button_label": "Start Camera",
        "stop_button_label": "Stop Camera",
        "recognized_word_heading": "Running Word",
        "gestured_words_heading": "Gestured Words",
        "paragraph_heading": "Paragraph Output",
        "clear_button_label": "Clear Words",
        "empty_recognition_message": "No gestured words yet.",
        "empty_paragraph_message": "Your gestured words will appear here in paragraph form...",
        "unrecognized_message": "Sign not recognized. Please try again.",
        "camera_unavailable_message": "Camera access is unavailable. Please check your browser permissions and try again.",
        "service_unavailable_message": "Service Unavailable",
    },
    "about": {
        "page_heading": "About Signa",
        "page_subtitle": "Bridging communication gaps through accessible sign-to-text technology.",
        "banner_image": None,
        "what_is_heading": "What is Signa?",
        "what_is_body": (
            "Signa is an accessibility-focused platform designed to recognize selected Indian Sign Language "
            "gestures and convert them into readable text."
        ),
        "purpose_heading": "Our Purpose",
        "purpose_body": (
            "Communication should be accessible to everyone. Signa aims to use technology to help bridge "
            "communication gaps between sign language users and people who may not understand sign language."
        ),
        "how_helps_heading": "How Signa Helps",
        "how_helps_body": (
            "Recognizing supported signs: Detects selected hand signs in real time from a standard camera.\n"
            "Displaying readable text: Shows the recognized word clearly on screen.\n"
            "Making interaction easier: Helps present everyday gestures cleanly.\n"
            "Improving accessibility: Offers a straightforward web experience without complex setup."
        ),
        "who_uses_heading": "Who Can Use Signa?",
        "who_uses_body": (
            "Sign language learners practicing common signs.\n"
            "Individuals exploring accessible communication.\n"
            "Educators and accessibility advocates.\n"
            "People interested in sign language technology."
        ),
        "capabilities_heading": "Current Capabilities",
        "capabilities_body": (
            "The current version of Signa focuses on selected sign recognition for everyday expressions and supports "
            "individual signs rather than full Indian Sign Language vocabulary or continuous sentence-level translation."
        ),
        "supported_signs": ["Hello", "Yes", "No", "Thank You"],
    },
    "faq": {
        "page_heading": "Help / FAQ",
        "page_subtitle": "Answers to common questions about using Signa.",
        "illustration_image": None,
        "items": [
            {
                "question": "1. What is Signa?",
                "answer": (
                    "Signa is an accessibility-focused Indian Sign Language Recognition Platform that uses your webcam "
                    "to recognize selected hand gestures and display them as readable text."
                ),
            },
            {
                "question": "2. How do I use Signa?",
                "answer": (
                    "Open the Sign Recognition page, select Start Camera, allow camera permission when asked, and perform "
                    "one of the supported signs clearly in front of your camera. The running recognized word appears beside the video preview."
                ),
            },
            {
                "question": "3. How do I enable camera access?",
                "answer": (
                    "When you click Start Camera, your browser may ask for permission to use the webcam. Choose Allow. "
                    "If you previously blocked access, open your browser's site settings icon next to the address bar, allow "
                    "Camera access for this site, and refresh the page. Also make sure no other application is currently using your camera."
                ),
            },
            {
                "question": "4. Which signs can Signa currently recognize?",
                "answer": "Signa currently supports four selected Indian Sign Language gestures: Hello, Yes, No, and Thank You.",
            },
            {
                "question": "5. What should I do if my sign is not recognized?",
                "answer": (
                    "Make sure your hand is clearly visible inside the camera frame, avoid strong backlighting, hold the sign "
                    "steadily for a moment, and try one supported gesture at a time."
                ),
            },
            {
                "question": "6. Does Signa require a webcam?",
                "answer": (
                    "Yes. Live sign recognition requires an active webcam on your laptop, desktop, or supported device so "
                    "Signa can view your hand gestures."
                ),
            },
            {
                "question": "7. Can I use Signa on a mobile device?",
                "answer": (
                    "Signa's website layout adapts to tablets and mobile screens, though desktop or laptop browsers with a "
                    "connected webcam generally provide the most reliable camera experience depending on device and browser support."
                ),
            },
            {
                "question": "8. Does Signa support complete Indian Sign Language translation?",
                "answer": (
                    "No. The current version recognizes selected individual signs (Hello, Yes, No, and Thank You) rather than "
                    "complete Indian Sign Language or full conversational sentence translation. Support for additional signs is being developed further."
                ),
            },
        ],
    },
    "footer": {
        "description": "Indian Sign Language Recognition Platform",
        "copyright_text": "© 2026 Signa. All rights reserved.",
        "show_footer_nav": False,
        "nav_labels": {
            "Home": "Home",
            "Sign Recognition": "Sign Recognition",
            "About Signa": "About Signa",
            "Help / FAQ": "Help / FAQ",
        },
    },
    "design": {
        "primary_color": "#0284C7",
        "secondary_color": "#009F9A",
        "accent_color": "#009F9A",
        "main_background": "#FFFFFF",
        "secondary_background": "#F5FAFD",
        "main_text_color": "#172033",
        "secondary_text_color": "#526277",
        "border_color": "#DCE7EF",
        "font_family": "Inter",
        "heading_font_size_px": 40,
        "body_font_size_px": 16,
        "button_font_size_px": 14,
        "card_border_radius_px": 14,
        "button_border_radius_px": 10,
        "card_shadow_intensity": "subtle",
        "section_spacing_px": 24,
        "content_width_px": 1180,
    },
}


def get_default_site_config() -> Dict[str, Any]:
    """Return a fresh deep copy of the default Signa site configuration."""
    return copy.deepcopy(DEFAULT_SITE_CONFIG)


def _clean_text(value: Any, fallback: str = "", max_len: int = 2000) -> str:
    if value is None:
        return fallback
    txt = str(value).replace("\r\n", "\n").replace("\r", "\n")
    # Strip ASCII control chars other than newline and tab
    cleaned = "".join(ch for ch in txt if ch in ("\n", "\t") or ord(ch) >= 32)
    return cleaned.strip()[:max_len]


def _clean_hex(value: Any, fallback: str) -> str:
    txt = str(value or "").strip()
    return txt.upper() if HEX_COLOR_RE.match(txt) else fallback


def _clamp_int(value: Any, low: int, high: int, fallback: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except Exception:
        return fallback


def _safe_rel_upload_name(value: Any) -> Optional[str]:
    if not value or not isinstance(value, str):
        return None
    name = Path(value).name
    if Path(name).suffix.lower() not in ALLOWED_IMAGE_EXTS:
        return None
    return name


def normalize_site_config(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate and merge arbitrary config dict safely onto DEFAULT_SITE_CONFIG."""
    base = get_default_site_config()
    if not isinstance(raw, dict):
        return base

    # Branding
    raw_b = raw.get("branding")
    if isinstance(raw_b, dict):
        for k in (
            "website_name",
            "brand_subtitle",
            "browser_tab_title",
            "tagline",
            "supporting_tagline",
            "website_description",
            "footer_brand_description",
        ):
            if k in raw_b:
                base["branding"][k] = _clean_text(raw_b[k], base["branding"][k], max_len=500)
        if "logo_image" in raw_b:
            base["branding"]["logo_image"] = _safe_rel_upload_name(raw_b["logo_image"])

    # Home
    raw_h = raw.get("home")
    if isinstance(raw_h, dict):
        for k in (
            "hero_badge",
            "hero_heading",
            "hero_subtitle",
            "hero_description",
            "primary_cta_text",
            "secondary_cta_text",
            "features_heading",
            "features_subtitle",
            "steps_heading",
            "steps_subtitle",
            "cta_heading",
            "cta_description",
        ):
            if k in raw_h:
                base["home"][k] = _clean_text(raw_h[k], base["home"][k], max_len=800)
        if "hero_image" in raw_h:
            base["home"]["hero_image"] = _safe_rel_upload_name(raw_h["hero_image"])
        if isinstance(raw_h.get("feature_cards"), list):
            cleaned_cards = []
            for card in raw_h["feature_cards"][:12]:
                if isinstance(card, dict):
                    t = _clean_text(card.get("title"), "", 120)
                    d = _clean_text(card.get("description"), "", 400)
                    if t or d:
                        cleaned_cards.append({"title": t or "Feature", "description": d})
            if cleaned_cards:
                base["home"]["feature_cards"] = cleaned_cards
        if isinstance(raw_h.get("steps"), list):
            cleaned_steps = []
            for st_item in raw_h["steps"][:8]:
                if isinstance(st_item, dict):
                    t = _clean_text(st_item.get("title"), "", 160)
                    d = _clean_text(st_item.get("description"), "", 400)
                    if t or d:
                        cleaned_steps.append({"title": t or "Step", "description": d})
            if cleaned_steps:
                base["home"]["steps"] = cleaned_steps

    # Sign Recognition labels/messages only (logic/pipeline stays invariant)
    raw_r = raw.get("recognition")
    if isinstance(raw_r, dict):
        for k in base["recognition"]:
            if k in raw_r:
                base["recognition"][k] = _clean_text(raw_r[k], base["recognition"][k], max_len=400)

    # About Signa
    raw_a = raw.get("about")
    if isinstance(raw_a, dict):
        for k in base["about"]:
            if k == "supported_signs":
                continue
            if k == "banner_image":
                base["about"]["banner_image"] = _safe_rel_upload_name(raw_a.get("banner_image"))
            elif k in raw_a:
                base["about"][k] = _clean_text(raw_a[k], base["about"][k], max_len=2000)

    # FAQ
    raw_f = raw.get("faq")
    if isinstance(raw_f, dict):
        for k in ("page_heading", "page_subtitle"):
            if k in raw_f:
                base["faq"][k] = _clean_text(raw_f[k], base["faq"][k], max_len=400)
        if "illustration_image" in raw_f:
            base["faq"]["illustration_image"] = _safe_rel_upload_name(raw_f["illustration_image"])
        if isinstance(raw_f.get("items"), list):
            cleaned_faq = []
            for item in raw_f["items"][:30]:
                if isinstance(item, dict):
                    q = _clean_text(item.get("question"), "", 240)
                    ans = _clean_text(item.get("answer"), "", 1500)
                    if q:
                        cleaned_faq.append({"question": q, "answer": ans})
            if cleaned_faq:
                base["faq"]["items"] = cleaned_faq

    # Footer & Navigation labels
    raw_ft = raw.get("footer")
    if isinstance(raw_ft, dict):
        if "description" in raw_ft:
            base["footer"]["description"] = _clean_text(raw_ft["description"], base["footer"]["description"], 300)
        if "copyright_text" in raw_ft:
            base["footer"]["copyright_text"] = _clean_text(raw_ft["copyright_text"], base["footer"]["copyright_text"], 200)
        if "show_footer_nav" in raw_ft:
            base["footer"]["show_footer_nav"] = bool(raw_ft["show_footer_nav"])
        if isinstance(raw_ft.get("nav_labels"), dict):
            for pk in PAGE_KEYS:
                if pk in raw_ft["nav_labels"]:
                    cleaned_lbl = _clean_text(raw_ft["nav_labels"][pk], pk, 40)
                    base["footer"]["nav_labels"][pk] = cleaned_lbl or pk

    # Design tokens
    raw_d = raw.get("design")
    if isinstance(raw_d, dict):
        for ck in (
            "primary_color",
            "secondary_color",
            "accent_color",
            "main_background",
            "secondary_background",
            "main_text_color",
            "secondary_text_color",
            "border_color",
        ):
            if ck in raw_d:
                base["design"][ck] = _clean_hex(raw_d[ck], base["design"][ck])
        if raw_d.get("font_family") in SAFE_FONT_FAMILIES:
            base["design"]["font_family"] = raw_d["font_family"]
        base["design"]["heading_font_size_px"] = _clamp_int(
            raw_d.get("heading_font_size_px", 40), 28, 54, 40
        )
        base["design"]["body_font_size_px"] = _clamp_int(
            raw_d.get("body_font_size_px", 16), 13, 22, 16
        )
        base["design"]["button_font_size_px"] = _clamp_int(
            raw_d.get("button_font_size_px", 14), 12, 18, 14
        )
        base["design"]["card_border_radius_px"] = _clamp_int(
            raw_d.get("card_border_radius_px", 14), 4, 28, 14
        )
        base["design"]["button_border_radius_px"] = _clamp_int(
            raw_d.get("button_border_radius_px", 10), 2, 24, 10
        )
        if raw_d.get("card_shadow_intensity") in SHADOW_LEVELS:
            base["design"]["card_shadow_intensity"] = raw_d["card_shadow_intensity"]
        base["design"]["section_spacing_px"] = _clamp_int(
            raw_d.get("section_spacing_px", 24), 12, 48, 24
        )
        base["design"]["content_width_px"] = _clamp_int(
            raw_d.get("content_width_px", 1180), 960, 1440, 1180
        )

    return base


def _atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except Exception:
        return None


def load_published_config(published_file: Path = SITE_PUBLISHED_FILE) -> Dict[str, Any]:
    """Load the active public configuration, falling back to DEFAULT_SITE_CONFIG cleanly."""
    return normalize_site_config(_read_json_safe(published_file))


def load_draft_config(
    draft_file: Path = SITE_DRAFT_FILE,
    published_file: Path = SITE_PUBLISHED_FILE,
) -> Dict[str, Any]:
    """Load saved draft if present, otherwise initialize from current published config."""
    raw = _read_json_safe(draft_file)
    if raw is not None:
        return normalize_site_config(raw)
    return load_published_config(published_file=published_file)


def save_draft_config(
    config: Dict[str, Any],
    draft_file: Path = SITE_DRAFT_FILE,
) -> Dict[str, Any]:
    """Validate and save edits to the draft store without changing the live site."""
    clean = normalize_site_config(config)
    _atomic_write_json(draft_file, clean)
    return clean


def publish_config(
    config: Dict[str, Any],
    published_file: Path = SITE_PUBLISHED_FILE,
    draft_file: Path = SITE_DRAFT_FILE,
) -> Dict[str, Any]:
    """Validate and publish edits live (also syncing the saved draft snapshot)."""
    clean = normalize_site_config(config)
    _atomic_write_json(published_file, clean)
    _atomic_write_json(draft_file, clean)
    return clean


def reset_site_to_default(
    published_file: Path = SITE_PUBLISHED_FILE,
    draft_file: Path = SITE_DRAFT_FILE,
) -> Dict[str, Any]:
    """Restore original Signa defaults across both draft and published stores."""
    defaults = get_default_site_config()
    _atomic_write_json(published_file, defaults)
    _atomic_write_json(draft_file, defaults)
    return defaults


def configs_equal(cfg_a: Dict[str, Any], cfg_b: Dict[str, Any]) -> bool:
    """Deterministic comparison between two normalized site configuration dictionaries."""
    return json.dumps(normalize_site_config(cfg_a), sort_keys=True) == json.dumps(
        normalize_site_config(cfg_b), sort_keys=True
    )


# ------------------------------------------------------------------------------
# SAFE IMAGE UPLOAD & DATA URI RESOLUTION
# ------------------------------------------------------------------------------
def save_uploaded_image(
    file_bytes: bytes,
    original_filename: str,
    prefix: str,
    uploads_dir: Path = SITE_UPLOADS_DIR,
) -> Tuple[bool, str]:
    """
    Validate extension, file size, and raster integrity via Pillow, re-encode to
    strip any metadata/script polyglots, and save inside config/uploads/.

    Returns:
        (success, relative_filename_or_error_message)
    """
    if not file_bytes:
        return False, "Uploaded file is empty."
    if len(file_bytes) > MAX_IMAGE_BYTES:
        return False, f"Image exceeds maximum allowed size ({MAX_IMAGE_BYTES // (1024 * 1024)} MB)."

    ext = Path(original_filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        return False, "Unsupported image type. Allowed formats: PNG, JPG, JPEG, WEBP."

    try:
        with Image.open(io.BytesIO(file_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(file_bytes)) as img:
            if img.width <= 0 or img.height <= 0 or img.width > 4096 or img.height > 4096:
                return False, "Image dimensions must be between 1x1 and 4096x4096 pixels."

            safe_prefix = re.sub(r"[^a-z0-9_-]", "", prefix.lower()) or "asset"
            digest = hashlib.sha256(file_bytes).hexdigest()[:12]
            out_ext = ".png" if ext == ".png" else (".webp" if ext == ".webp" else ".jpg")
            out_fmt = "PNG" if out_ext == ".png" else ("WEBP" if out_ext == ".webp" else "JPEG")
            out_name = f"{safe_prefix}_{digest}{out_ext}"

            uploads_dir.mkdir(parents=True, exist_ok=True)
            out_path = uploads_dir / out_name

            clean_img = img.convert("RGBA" if out_ext in (".png", ".webp") else "RGB")
            buf = io.BytesIO()
            clean_img.save(buf, format=out_fmt)
            out_path.write_bytes(buf.getvalue())
            return True, out_name
    except Exception:
        return False, "Invalid or corrupted image file."


def load_uploaded_image_data_uri(
    rel_name: Optional[str],
    uploads_dir: Path = SITE_UPLOADS_DIR,
) -> Optional[str]:
    """Safely load a previously validated uploaded image as an inline data URI."""
    safe_name = _safe_rel_upload_name(rel_name)
    if not safe_name:
        return None
    try:
        base_resolved = uploads_dir.resolve()
        candidate = (uploads_dir / safe_name).resolve()
        if candidate.parent != base_resolved or not candidate.is_file():
            return None
        ext = candidate.suffix.lower()
        mime = (
            "image/png"
            if ext == ".png"
            else ("image/webp" if ext == ".webp" else "image/jpeg")
        )
        encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
    except Exception:
        return None


# ------------------------------------------------------------------------------
# WCAG ACCESSIBILITY CONTRAST CHECKING
# ------------------------------------------------------------------------------
def _relative_luminance(hex_color: str) -> float:
    clean = _clean_hex(hex_color, "#FFFFFF").lstrip("#")
    rgb = [int(clean[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
        for c in rgb
    ]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two hex colors (1.0 .. 21.0)."""
    l1 = _relative_luminance(fg_hex)
    l2 = _relative_luminance(bg_hex)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


# ------------------------------------------------------------------------------
# DYNAMIC CSS & SELF-CONTAINED LIVE PREVIEW GENERATION
# ------------------------------------------------------------------------------
def build_theme_override_css(cfg: Dict[str, Any]) -> str:
    """Generate sanitized CSS override block matching published or draft design tokens."""
    d = normalize_site_config(cfg)["design"]
    font_meta = SAFE_FONT_FAMILIES.get(d["font_family"], SAFE_FONT_FAMILIES["Inter"])
    font_import = f"@import url('{font_meta['import']}');\n" if font_meta["import"] else ""
    kannada_import = "@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Kannada:wght@400;500;600;700&display=swap');"
    shadow_css = SHADOW_LEVELS.get(d["card_shadow_intensity"], SHADOW_LEVELS["subtle"])
    card_r = int(d["card_border_radius_px"])
    hero_r = max(card_r + 4, 10)
    btn_r = int(d["button_border_radius_px"])
    h_sz = int(d["heading_font_size_px"])
    b_sz = int(d["body_font_size_px"])
    btn_sz = int(d["button_font_size_px"])
    gap_px = int(d["section_spacing_px"])
    width_px = int(d["content_width_px"])

    return (
        f"<style>\n{font_import}{kannada_import}\n"
        ":root {\n"
        f"  --bg-main: {d['main_background']};\n"
        f"  --bg-secondary: {d['secondary_background']};\n"
        f"  --primary-blue: {d['primary_color']};\n"
        f"  --secondary-accent: {d['secondary_color']};\n"
        f"  --teal-accent: {d['accent_color']};\n"
        f"  --text-dark: {d['main_text_color']};\n"
        f"  --text-secondary: {d['secondary_text_color']};\n"
        f"  --border-color: {d['border_color']};\n"
        f"  --shadow-soft: {shadow_css};\n"
        f"  --radius-lg: {hero_r}px;\n"
        f"  --radius-md: {card_r}px;\n"
        "}\n"
        "html, body, [data-testid='stAppViewContainer'], [data-testid='stMain'] {\n"
        f"  font-family: {font_meta['css']} !important;\n"
        f"  font-size: {b_sz}px;\n"
        "}\n"
        "[data-testid='stMainBlockContainer'], .block-container {\n"
        f"  max-width: {width_px}px !important;\n"
        "}\n"
        ".signa-hero-title {\n"
        f"  font-size: clamp({max(24, h_sz - 10)}px, 3vw, {h_sz}px) !important;\n"
        "}\n"
        ".section-heading {\n"
        f"  font-size: {max(20, int(round(h_sz * 0.62)))}px !important;\n"
        f"  margin-top: {gap_px}px !important;\n"
        "}\n"
        ".card-body, .signa-hero-desc, .section-sub {\n"
        f"  font-size: {b_sz}px !important;\n"
        "}\n"
        ".stButton > button {\n"
        f"  border-radius: {btn_r}px !important;\n"
        f"  font-size: {btn_sz}px !important;\n"
        "}\n"
        ".stButton > button[kind='primary']:not(:disabled) {\n"
        f"  background-color: {d['primary_color']} !important;\n"
        f"  border-color: {d['primary_color']} !important;\n"
        "}\n"
        "</style>"
    )


def _format_structured_lines_html(raw_text: str) -> str:
    lines = [ln.strip() for ln in str(raw_text or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    if len(lines) == 1:
        return html.escape(lines[0])
    rendered = []
    for ln in lines:
        if ":" in ln:
            head, tail = ln.split(":", 1)
            rendered.append(f"&bull; <strong>{html.escape(head.strip())}:</strong> {html.escape(tail.strip())}")
        else:
            rendered.append(f"&bull; {html.escape(ln)}")
    return "<br/>".join(rendered)


def build_preview_html(cfg: Dict[str, Any], page_name: str, default_hero_svg: str) -> str:
    """
    Build a sanitized, self-contained HTML5 live preview of the selected Signa
    public page reflecting unsaved draft branding, content, images, and design tokens.
    """
    clean = normalize_site_config(cfg)
    b = clean["branding"]
    h = clean["home"]
    r = clean["recognition"]
    a = clean["about"]
    fq = clean["faq"]
    ft = clean["footer"]
    d = clean["design"]
    nav_labels = ft["nav_labels"]

    font_meta = SAFE_FONT_FAMILIES.get(d["font_family"], SAFE_FONT_FAMILIES["Inter"])
    font_link = f'<link rel="stylesheet" href="{font_meta["import"]}">' if font_meta["import"] else ""
    shadow_css = SHADOW_LEVELS.get(d["card_shadow_intensity"], SHADOW_LEVELS["subtle"])

    logo_uri = load_uploaded_image_data_uri(b.get("logo_image"))
    if logo_uri:
        logo_html = f'<img src="{logo_uri}" alt="Logo" style="width:34px; height:34px; border-radius:9px; object-fit:contain;"/>'
    else:
        initial = html.escape((b["website_name"] or "S")[:1].upper())
        logo_html = (
            f'<span style="display:inline-flex; align-items:center; justify-content:center; width:34px; height:34px; '
            f'border-radius:9px; background:linear-gradient(135deg, {d["primary_color"]}, {d["accent_color"]}); '
            f'color:#fff; font-weight:800; font-size:18px;">{initial}</span>'
        )

    header_links = []
    for pk in PAGE_KEYS:
        lbl = html.escape(nav_labels.get(pk, pk))
        if pk == page_name:
            header_links.append(
                f'<span style="padding:6px 12px; border:1px solid {d["border_color"]}; border-radius:{d["button_border_radius_px"]}px; '
                f'color:{d["main_text_color"]}; font-weight:600; background:#fff; font-size:{d["button_font_size_px"]}px;">{lbl}</span>'
            )
        else:
            header_links.append(
                f'<span style="padding:6px 10px; color:{d["secondary_text_color"]}; font-weight:600; font-size:{d["button_font_size_px"]}px;">{lbl}</span>'
            )

    if page_name == "Home":
        hero_uri = load_uploaded_image_data_uri(h.get("hero_image"))
        hero_visual = (
            f'<img src="{hero_uri}" alt="Hero Visual" style="width:100%; border-radius:{d["card_border_radius_px"]}px; border:1px solid {d["border_color"]};"/>'
            if hero_uri
            else default_hero_svg
        )
        feat_cards_html = "".join(
            f'<div class="pv-card {"teal" if idx % 2 == 1 else ""}">'
            f'<div class="pv-card-title">{html.escape(c["title"])}</div>'
            f'<div class="pv-card-body">{html.escape(c["description"])}</div>'
            "</div>"
            for idx, c in enumerate(h["feature_cards"])
        )
        steps_html = "".join(
            '<div class="pv-step">'
            f'<div class="pv-step-num">{idx + 1}</div>'
            f'<div class="pv-card-title">{html.escape(s["title"])}</div>'
            f'<div class="pv-card-body">{html.escape(s["description"])}</div>'
            "</div>"
            for idx, s in enumerate(h["steps"])
        )
        body_html = (
            '<div class="pv-hero-grid">'
            '<div class="pv-hero-box">'
            f'<div class="pv-pill">{html.escape(h["hero_badge"])}</div>'
            f'<h1 class="pv-h1">{html.escape(h["hero_heading"])}</h1>'
            f'<div class="pv-sub">{html.escape(h["hero_subtitle"])}</div>'
            f'<p class="pv-p">{html.escape(h["hero_description"])}</p>'
            '<div class="pv-btn-row">'
            f'<span class="pv-btn-primary">{html.escape(h["primary_cta_text"])}</span>'
            f'<span class="pv-btn-sec">{html.escape(h["secondary_cta_text"])}</span>'
            "</div></div>"
            f'<div>{hero_visual}</div>'
            "</div>"
            f'<h2 class="pv-h2">{html.escape(h["features_heading"])}</h2>'
            f'<p class="pv-p">{html.escape(h["features_subtitle"])}</p>'
            f'<div class="pv-grid-4">{feat_cards_html}</div>'
            f'<h2 class="pv-h2">{html.escape(h["steps_heading"])}</h2>'
            f'<p class="pv-p">{html.escape(h["steps_subtitle"])}</p>'
            f'<div class="pv-grid-3">{steps_html}</div>'
            '<div class="pv-cta">'
            f'<div class="pv-card-title" style="font-size:1.15rem;">{html.escape(h["cta_heading"])}</div>'
            f'<div class="pv-card-body">{html.escape(h["cta_description"])}</div>'
            "</div>"
        )
    elif page_name == "Sign Recognition":
        help_block = (
            f'<div style="font-size:0.85rem; color:{d["secondary_text_color"]}; margin-top:8px;">{html.escape(r["help_instructions"])}</div>'
            if r.get("help_instructions")
            else ""
        )
        body_html = (
            f'<h2 class="pv-h2" style="margin-top:0;">{html.escape(r["page_heading"])}</h2>'
            f'<p class="pv-p">{html.escape(r["page_subtitle"])}</p>'
            '<div class="pv-rec-grid">'
            "<div>"
            '<div class="pv-btn-row" style="margin-bottom:10px;">'
            f'<span class="pv-btn-primary" style="flex:1; text-align:center;">{html.escape(r["start_button_label"])}</span>'
            f'<span class="pv-btn-sec" style="flex:1; text-align:center; opacity:0.55;">{html.escape(r["stop_button_label"])}</span>'
            "</div>"
            '<div class="pv-idle">'
            '<div style="font-weight:700; margin-bottom:4px;">Camera Preview</div>'
            f'<div style="font-size:0.88rem; color:{d["secondary_text_color"]};">{html.escape(r["camera_instructions"])}</div>'
            "</div>"
            '<div class="pv-card" style="margin-top:12px;">'
            f'<div class="pv-kicker">{html.escape(r["paragraph_heading"])}</div>'
            f'<div class="pv-para">{html.escape(r["empty_paragraph_message"])}</div>'
            "</div>"
            f"{help_block}"
            "</div>"
            "<div>"
            '<div class="pv-word">'
            f'<div class="pv-kicker" style="color:{d["primary_color"]};">{html.escape(r["recognized_word_heading"])}</div>'
            f'<div style="font-size:1.75rem; font-weight:800; color:{d["secondary_text_color"]};">Ready</div>'
            "</div>"
            '<div class="pv-card" style="margin-top:12px;">'
            f'<div class="pv-kicker">{html.escape(r["gestured_words_heading"])}</div>'
            f'<div style="font-size:0.88rem; color:{d["secondary_text_color"]}; padding:6px 0;">{html.escape(r["empty_recognition_message"])}</div>'
            "</div>"
            f'<div class="pv-btn-sec" style="width:100%; text-align:center; margin-top:10px; display:block;">{html.escape(r["clear_button_label"])}</div>'
            "</div>"
            "</div>"
        )
    elif page_name == "About Signa":
        about_uri = load_uploaded_image_data_uri(a.get("banner_image"))
        banner_block = (
            f'<img src="{about_uri}" alt="About Banner" style="width:100%; max-height:240px; object-fit:cover; border-radius:{d["card_border_radius_px"]}px; margin-bottom:14px; border:1px solid {d["border_color"]};"/>'
            if about_uri
            else ""
        )
        chips = "".join(
            f'<span style="display:inline-block; padding:5px 12px; border-radius:999px; background:{d["secondary_background"]}; border:1px solid {d["border_color"]}; color:{d["primary_color"]}; font-weight:700; font-size:0.85rem; margin-right:6px;">{html.escape(s)}</span>'
            for s in a["supported_signs"]
        )
        body_html = (
            f'<h2 class="pv-h2" style="margin-top:0;">{html.escape(a["page_heading"])}</h2>'
            f'<p class="pv-p">{html.escape(a["page_subtitle"])}</p>'
            f"{banner_block}"
            '<div class="pv-grid-2">'
            f'<div class="pv-card"><div class="pv-card-title">{html.escape(a["what_is_heading"])}</div><div class="pv-card-body">{html.escape(a["what_is_body"])}</div></div>'
            f'<div class="pv-card"><div class="pv-card-title">{html.escape(a["purpose_heading"])}</div><div class="pv-card-body">{html.escape(a["purpose_body"])}</div></div>'
            f'<div class="pv-card"><div class="pv-card-title">{html.escape(a["how_helps_heading"])}</div><div class="pv-card-body">{_format_structured_lines_html(a["how_helps_body"])}</div></div>'
            f'<div class="pv-card"><div class="pv-card-title">{html.escape(a["who_uses_heading"])}</div><div class="pv-card-body">{_format_structured_lines_html(a["who_uses_body"])}</div></div>'
            "</div>"
            f'<div class="pv-card" style="margin-top:14px;"><div class="pv-card-title">{html.escape(a["capabilities_heading"])}</div><div class="pv-card-body">{html.escape(a["capabilities_body"])}</div><div style="margin-top:10px;">{chips}</div></div>'
        )
    else:
        faq_uri = load_uploaded_image_data_uri(fq.get("illustration_image"))
        faq_img_block = (
            f'<img src="{faq_uri}" alt="Help Illustration" style="width:100%; max-height:220px; object-fit:cover; border-radius:{d["card_border_radius_px"]}px; margin-bottom:14px; border:1px solid {d["border_color"]};"/>'
            if faq_uri
            else ""
        )
        faq_rows = "".join(
            '<details class="pv-faq" open>'
            f'<summary>{html.escape(item["question"])}</summary>'
            f'<div class="pv-faq-ans">{html.escape(item["answer"])}</div>'
            "</details>"
            for item in fq["items"]
        )
        body_html = (
            f'<h2 class="pv-h2" style="margin-top:0;">{html.escape(fq["page_heading"])}</h2>'
            f'<p class="pv-p">{html.escape(fq["page_subtitle"])}</p>'
            f"{faq_img_block}{faq_rows}"
        )

    footer_nav = ""
    if ft.get("show_footer_nav"):
        footer_nav = (
            '<div style="display:flex; gap:12px; flex-wrap:wrap;">'
            + "".join(
                f'<span style="font-size:0.84rem; color:{d["secondary_text_color"]}; font-weight:600;">{html.escape(nav_labels.get(pk, pk))}</span>'
                for pk in PAGE_KEYS
            )
            + "</div>"
        )

    brand_line = b.get("footer_brand_description") or ft["description"]
    extra_footer = (
        f'<div style="font-size:0.8rem; color:{d["secondary_text_color"]}; margin-top:3px;">{html.escape(ft["description"])}</div>'
        if ft.get("description") and ft["description"] != brand_line
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
{font_link}
<style>
  *, *::before, *::after {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px 22px 28px 22px;
    background: {d["main_background"]};
    color: {d["main_text_color"]};
    font-family: {font_meta["css"]};
    font-size: {d["body_font_size_px"]}px;
    line-height: 1.55;
  }}
  .pv-wrap {{ max-width: {d["content_width_px"]}px; margin: 0 auto; }}
  .pv-header {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
    gap: 12px; padding-bottom: 14px; border-bottom: 1px solid {d["border_color"]}; margin-bottom: 20px;
  }}
  .pv-brand {{ display: flex; align-items: center; gap: 10px; }}
  .pv-nav {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .pv-hero-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 18px; align-items: center; }}
  .pv-hero-box {{ background: {d["secondary_background"]}; border: 1px solid {d["border_color"]}; border-radius: {d["card_border_radius_px"] + 4}px; padding: 24px; box-shadow: {shadow_css}; }}
  .pv-pill {{ display: inline-block; padding: 4px 12px; background: #fff; border: 1px solid {d["border_color"]}; color: {d["primary_color"]}; border-radius: 999px; font-size: 0.76rem; font-weight: 700; margin-bottom: 12px; }}
  .pv-h1 {{ margin: 0 0 8px 0; font-size: clamp(24px, 3vw, {d["heading_font_size_px"]}px); font-weight: 800; line-height: 1.15; color: {d["main_text_color"]}; }}
  .pv-sub {{ color: {d["accent_color"]}; font-weight: 600; margin-bottom: 8px; }}
  .pv-h2 {{ margin: {d["section_spacing_px"]}px 0 6px 0; font-size: {max(19, int(round(d["heading_font_size_px"] * 0.6)))}px; font-weight: 800; color: {d["main_text_color"]}; }}
  .pv-p {{ color: {d["secondary_text_color"]}; margin: 0 0 14px 0; }}
  .pv-btn-row {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }}
  .pv-btn-primary {{ display: inline-block; background: {d["primary_color"]}; color: #fff; padding: 9px 16px; border-radius: {d["button_border_radius_px"]}px; font-size: {d["button_font_size_px"]}px; font-weight: 600; }}
  .pv-btn-sec {{ display: inline-block; background: #fff; color: {d["main_text_color"]}; border: 1px solid {d["border_color"]}; padding: 9px 16px; border-radius: {d["button_border_radius_px"]}px; font-size: {d["button_font_size_px"]}px; font-weight: 600; }}
  .pv-grid-4 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
  .pv-grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }}
  .pv-grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
  .pv-rec-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; }}
  .pv-card {{ background: {d["main_background"]}; border: 1px solid {d["border_color"]}; border-radius: {d["card_border_radius_px"]}px; padding: 14px 16px; box-shadow: {shadow_css}; }}
  .pv-card.teal {{ border-top: 3px solid {d["accent_color"]}; }}
  .pv-card-title {{ font-weight: 700; margin-bottom: 5px; color: {d["main_text_color"]}; }}
  .pv-card-body {{ color: {d["secondary_text_color"]}; font-size: 0.92em; }}
  .pv-step {{ background: {d["secondary_background"]}; border: 1px solid {d["border_color"]}; border-radius: {d["card_border_radius_px"]}px; padding: 14px; }}
  .pv-step-num {{ width: 28px; height: 28px; border-radius: 999px; background: {d["primary_color"]}; color: #fff; display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-size: 0.85rem; margin-bottom: 8px; }}
  .pv-cta {{ margin-top: {d["section_spacing_px"]}px; background: {d["secondary_background"]}; border: 1px solid {d["border_color"]}; border-radius: {d["card_border_radius_px"] + 4}px; padding: 18px; }}
  .pv-idle {{ background: {d["secondary_background"]}; border: 1px dashed {d["border_color"]}; border-radius: {d["card_border_radius_px"] + 4}px; padding: 38px 14px; text-align: center; }}
  .pv-word {{ background: {d["secondary_background"]}; border: 1.5px solid {d["border_color"]}; border-radius: {d["card_border_radius_px"] + 4}px; padding: 18px; text-align: center; }}
  .pv-kicker {{ font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: {d["accent_color"]}; margin-bottom: 6px; }}
  .pv-para {{ background: {d["secondary_background"]}; border: 1px solid {d["border_color"]}; border-left: 4px solid {d["accent_color"]}; border-radius: 8px; padding: 10px 12px; color: {d["secondary_text_color"]}; min-height: 60px; }}
  .pv-faq {{ border: 1px solid {d["border_color"]}; border-radius: {d["card_border_radius_px"]}px; padding: 10px 14px; margin-bottom: 8px; background: {d["main_background"]}; }}
  .pv-faq summary {{ font-weight: 700; cursor: pointer; color: {d["main_text_color"]}; }}
  .pv-faq-ans {{ margin-top: 8px; color: {d["secondary_text_color"]}; font-size: 0.92em; }}
  .pv-footer {{ margin-top: 28px; padding-top: 14px; border-top: 1px solid {d["border_color"]}; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; font-size: 0.84rem; color: {d["secondary_text_color"]}; }}
</style>
</head>
<body>
  <div class="pv-wrap">
    <div class="pv-header">
      <div class="pv-brand">
        {logo_html}
        <div>
          <div style="font-weight:800; font-size:1.08rem; color:{d["main_text_color"]}; line-height:1.1;">{html.escape(b["website_name"])}</div>
          <div style="font-size:0.74rem; font-weight:600; color:{d["accent_color"]};">{html.escape(b["brand_subtitle"])}</div>
        </div>
      </div>
      <div class="pv-nav">{"".join(header_links)}</div>
    </div>
    {body_html}
    <div class="pv-footer">
      <div>
        <div style="display:flex; align-items:center; gap:8px;">
          {logo_html}
          <strong style="color:{d["main_text_color"]};">{html.escape(b["website_name"])}</strong>
          <span>&mdash; {html.escape(brand_line)}</span>
        </div>
        {extra_footer}
      </div>
      {footer_nav}
      <div>{html.escape(ft["copyright_text"])}</div>
    </div>
  </div>
</body>
</html>"""
