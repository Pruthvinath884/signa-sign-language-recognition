"""
Reusable SVG visuals and brand marks for Signa – Indian Sign Language Recognition Platform.
"""

from typing import Dict, List


def render_signa_logo_svg(size: int = 34) -> str:
    """Return a pure-HTML geometric brand badge for Signa (never stripped inside st.html)."""
    font_px = max(14, int(round(size * 0.52)))
    return (
        f'<span style="display:inline-flex; align-items:center; justify-content:center; '
        f'width:{size}px; height:{size}px; border-radius:10px; flex-shrink:0; '
        'background:linear-gradient(135deg, #0284C7 0%, #009F9A 100%); '
        f'color:#FFFFFF; font-weight:800; font-size:{font_px}px; letter-spacing:-0.03em; '
        'box-shadow:0 2px 8px rgba(2, 132, 199, 0.22);">S</span>'
    )


def render_accessibility_hero_svg() -> str:
    """
    Return a clean, non-technical SVG illustration representing sign-to-text
    accessibility communication for the public Home page.
    """
    return (
        '<svg viewBox="0 0 520 380" xmlns="http://www.w3.org/2000/svg">'
        '<rect x="6" y="6" width="508" height="368" rx="22" fill="#F5FAFD" stroke="#DCE7EF" stroke-width="1.5"/>'
        '<circle cx="430" cy="82" r="56" fill="#E0F2FE" opacity="0.65"/>'
        '<circle cx="96" cy="295" r="46" fill="#CCFBF1" opacity="0.6"/>'
        '<rect x="34" y="42" width="222" height="258" rx="18" fill="#FFFFFF" stroke="#DCE7EF" stroke-width="1.5"/>'
        '<rect x="50" y="58" width="190" height="176" rx="14" fill="#F5FAFD" stroke="#BAE6FD" stroke-width="1.2"/>'
        '<circle cx="72" cy="76" r="5" fill="#009F9A"/>'
        '<rect x="84" y="71" width="68" height="10" rx="5" fill="#DCE7EF"/>'
        '<g fill="none" stroke="#0284C7" stroke-width="4" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M126 196 L126 150 C126 144 134 144 134 150 L134 172"/>'
        '<path d="M134 166 L134 120 C134 114 144 114 144 120 L144 164"/>'
        '<path d="M144 162 L144 112 C144 106 154 106 154 112 L154 164"/>'
        '<path d="M154 164 L154 122 C154 116 164 116 164 122 L164 168"/>'
        '<path d="M164 168 L174 144 C177 139 184 142 181 149 L168 186 C164 198 154 206 142 206 L134 206 C128 206 126 202 126 196 Z"/>'
        '</g>'
        '<path d="M104 148 Q96 132 104 116" fill="none" stroke="#009F9A" stroke-width="2.5" stroke-linecap="round"/>'
        '<path d="M188 148 Q196 132 188 116" fill="none" stroke="#009F9A" stroke-width="2.5" stroke-linecap="round"/>'
        '<rect x="52" y="250" width="92" height="28" rx="14" fill="#E0F2FE"/>'
        '<text x="98" y="268" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11.5" font-weight="700" fill="#0284C7">Live Sign</text>'
        '<path d="M266 170 L300 170" stroke="#009F9A" stroke-width="3" stroke-linecap="round"/>'
        '<path d="M292 162 L302 170 L292 178" fill="none" stroke="#009F9A" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        '<rect x="312" y="64" width="174" height="214" rx="18" fill="#FFFFFF" stroke="#DCE7EF" stroke-width="1.5"/>'
        '<text x="332" y="96" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="11" font-weight="700" letter-spacing="1" fill="#009F9A">READABLE TEXT</text>'
        '<rect x="330" y="114" width="138" height="52" rx="12" fill="#F5FAFD" stroke="#7DD3FC" stroke-width="1.5"/>'
        '<text x="399" y="147" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="22" font-weight="800" fill="#0284C7">Hello</text>'
        '<rect x="330" y="180" width="64" height="32" rx="10" fill="#E6FFFA" stroke="#99F6E4"/>'
        '<text x="362" y="200" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" font-weight="700" fill="#009F9A">Yes</text>'
        '<rect x="404" y="180" width="64" height="32" rx="10" fill="#F5FAFD" stroke="#DCE7EF"/>'
        '<text x="436" y="200" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12" font-weight="700" fill="#172033">No</text>'
        '<rect x="330" y="222" width="138" height="34" rx="10" fill="#FFFFFF" stroke="#DCE7EF"/>'
        '<text x="399" y="243" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="700" fill="#172033">Thank You</text>'
        '<rect x="108" y="316" width="304" height="36" rx="18" fill="#FFFFFF" stroke="#DCE7EF"/>'
        '<circle cx="132" cy="334" r="6" fill="#009F9A"/>'
        '<text x="268" y="339" text-anchor="middle" font-family="Inter, Segoe UI, Arial, sans-serif" font-size="12.5" font-weight="600" fill="#526277">Accessible Sign-to-Text Communication</text>'
        '</svg>'
    )


def render_hand_landmarks_svg() -> str:
    """Internal helper retained for backend/developer reference only."""
    return (
        '<svg viewBox="0 0 420 355" xmlns="http://www.w3.org/2000/svg">'
        '<rect x="4" y="4" width="412" height="347" rx="14" fill="#F8FAFC" stroke="#BAE6FD" stroke-width="1.5"/>'
        '</svg>'
    )


def render_pipeline_workflow() -> str:
    """Internal helper retained for developer documentation compatibility."""
    stages: List[Dict[str, str]] = []
    return "".join(str(s) for s in stages)
