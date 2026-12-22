"""
Signa – Private Admin Website Customization Studio (/admin).

Protected by server-side authentication (`backend.admin_auth`). Never exposed in
public navigation and never modifies backend ML/recognition logic.
"""

import copy
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from backend.admin_auth import (
    attempt_admin_login,
    is_admin_configured,
)
from backend.site_content import (
    ALLOWED_IMAGE_EXTS,
    MAX_IMAGE_BYTES,
    PAGE_KEYS,
    SAFE_FONT_FAMILIES,
    SHADOW_LEVELS,
    build_preview_html,
    configs_equal,
    contrast_ratio,
    load_draft_config,
    load_published_config,
    load_uploaded_image_data_uri,
    normalize_site_config,
    publish_config,
    reset_site_to_default,
    save_draft_config,
    save_uploaded_image,
)
from frontend.visuals import render_accessibility_hero_svg


def _render_image_field(
    section_dict: Dict[str, Any],
    field_key: str,
    label: str,
    prefix: str,
    rev: int,
) -> None:
    """Reusable image upload, validation, live preview, and restore-default widget."""
    cur_rel = section_dict.get(field_key)
    cur_uri = load_uploaded_image_data_uri(cur_rel)
    if cur_uri:
        st.image(cur_uri, width=220, caption=f"Active custom {label.lower()}")
        if st.button(f"Restore Default {label}", key=f"rm_{prefix}_{field_key}_v{rev}", type="secondary"):
            section_dict[field_key] = None
            st.rerun()
    else:
        st.caption(f"Currently using default {label.lower()}.")

    uploaded = st.file_uploader(
        f"Upload {label} (PNG, JPG, JPEG, WEBP — max {MAX_IMAGE_BYTES // (1024 * 1024)} MB)",
        type=[ext.lstrip(".") for ext in sorted(ALLOWED_IMAGE_EXTS)],
        key=f"up_{prefix}_{field_key}_v{rev}",
    )
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        ok, res = save_uploaded_image(raw_bytes, uploaded.name, prefix=prefix)
        if ok:
            if section_dict.get(field_key) != res:
                section_dict[field_key] = res
                st.success(f"Validated and loaded {label.lower()} preview. Save Draft or Publish to persist.")
                st.rerun()
        else:
            st.error(res)


def _render_admin_setup_notice() -> None:
    st.subheader("Private Admin Customization")
    st.error(
        "Admin authentication is not configured yet. For security, the website editor "
        "remains locked until a server-side password is set."
    )
    st.markdown(
        """
### Required Server-Side Authentication Setup

Configure a private password before accessing `/admin` (never store passwords in source code):

**Option A — Guided CLI Setup (Recommended):**
```powershell
python -m backend.admin_auth --set-password
```
This prompts for your password safely and writes a salted **PBKDF2-SHA256** hash to `.streamlit/secrets.toml`.

**Option B — Environment Variable (per terminal session):**
```powershell
# Generate a PBKDF2-SHA256 hash first:
python -m backend.admin_auth --generate-hash
# Then set it before launching Streamlit:
$env:SIGNA_ADMIN_PASSWORD_HASH="<printed-hash>"
python -m streamlit run app.py
```

Restart the Signa server after configuring `.streamlit/secrets.toml` or environment variables, then refresh `/admin`.
        """
    )


def _render_admin_login() -> None:
    _, center, _ = st.columns([1.0, 1.4, 1.0])
    with center:
        st.subheader("Signa Private Editor — Sign In")
        st.caption("Restricted administrative workspace. Enter your server-configured admin password.")
        with st.form("admin_login_form", clear_on_submit=True):
            pw = st.text_input("Admin Password", type="password")
            submitted = st.form_submit_button("Sign In", type="primary", width="stretch")
        if submitted:
            ok, msg = attempt_admin_login(pw, st.session_state)
            if ok:
                st.session_state.admin_draft = load_draft_config()
                st.session_state.admin_editor_rev = int(st.session_state.get("admin_editor_rev", 0)) + 1
                st.rerun()
            else:
                st.error(msg)


def _move_list_item(items: List[Dict[str, Any]], idx: int, delta: int) -> None:
    target = idx + delta
    if 0 <= target < len(items):
        items[idx], items[target] = items[target], items[idx]


def _render_contrast_badge(label: str, fg_hex: str, bg_hex: str) -> None:
    ratio = contrast_ratio(fg_hex, bg_hex)
    if ratio >= 7.0:
        st.success(f"{label}: **{ratio:.1f}:1** (AAA)")
    elif ratio >= 4.5:
        st.info(f"{label}: **{ratio:.1f}:1** (AA)")
    else:
        st.warning(f"{label}: **{ratio:.1f}:1** — Low contrast (< 4.5:1). Consider adjusting colors for readability.")


def render_admin_route() -> None:
    st.set_page_config(
        page_title="Signa Studio – Private Website Editor",
        page_icon="🛠️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    # Clean light background & hide Streamlit sidebar on /admin
    st.html(
        "<style>"
        "[data-testid='stSidebar'], [data-testid='collapsedControl'] { display:none !important; }"
        ".block-container { padding-top: 2.5rem !important; max-width: 1480px !important; }"
        "</style>"
    )

    if not is_admin_configured():
        _render_admin_setup_notice()
        return

    if not st.session_state.get("admin_authenticated"):
        _render_admin_login()
        return

    workspace_mode = st.radio(
        "Private Admin Workspace",
        ["Website Customization Studio", "ML Training & ISL Admin Centre"],
        horizontal=True,
        key="adm_workspace_mode",
        label_visibility="collapsed",
    )
    if workspace_mode == "ML Training & ISL Admin Centre":
        mh_l, mh_r = st.columns([3.0, 1.0], vertical_alignment="center")
        with mh_l:
            st.subheader("Signa ML Training & ISL Admin Centre")
        with mh_r:
            if st.button("Log Out", key="adm_ml_logout", type="secondary", width="stretch"):
                from frontend.admin_ml_centre import get_collector_runner

                try:
                    get_collector_runner().stop()
                except Exception:
                    pass
                st.session_state.admin_authenticated = False
                st.rerun()
        st.divider()
        from frontend.admin_ml_centre import render_ml_admin_centre

        render_ml_admin_centre()
        return

    # Initialize editor session state
    if "admin_draft" not in st.session_state:
        st.session_state.admin_draft = load_draft_config()
    if "admin_editor_rev" not in st.session_state:
        st.session_state.admin_editor_rev = 1
    if "admin_confirm_reset" not in st.session_state:
        st.session_state.admin_confirm_reset = False
    if "admin_confirm_logout" not in st.session_state:
        st.session_state.admin_confirm_logout = False
    if "admin_flash" not in st.session_state:
        st.session_state.admin_flash = ""

    rev = int(st.session_state.admin_editor_rev)
    draft: Dict[str, Any] = st.session_state.admin_draft
    saved_draft = load_draft_config()
    published = load_published_config()

    has_unsaved_edits = not configs_equal(draft, saved_draft)
    has_unpublished_draft = not configs_equal(saved_draft, published) or has_unsaved_edits

    # Header & Lifecycle Controls
    h_left, h_actions = st.columns([1.4, 2.2], vertical_alignment="center")
    with h_left:
        st.subheader("Signa Website Customization Studio")
        if has_unsaved_edits:
            st.caption("Status: **Unsaved Workspace Changes** (only visible in Live Preview)")
        elif has_unpublished_draft:
            st.caption("Status: **Draft Saved** (not yet published to live public website)")
        else:
            st.caption("Status: **Published & In Sync**")

    with h_actions:
        a1, a2, a3, a4 = st.columns(4, gap="small")
        with a1:
            if st.button("Save Draft", key="adm_save_draft", type="secondary", width="stretch"):
                st.session_state.admin_draft = save_draft_config(draft)
                st.session_state.admin_confirm_reset = False
                st.session_state.admin_confirm_logout = False
                st.session_state.admin_flash = "Draft saved cleanly. Public visitors still see the currently published website."
                st.rerun()
        with a2:
            if st.button("Publish Changes", key="adm_publish", type="primary", width="stretch"):
                st.session_state.admin_draft = publish_config(draft)
                st.session_state.admin_confirm_reset = False
                st.session_state.admin_confirm_logout = False
                st.session_state.admin_flash = "Published! Changes are now live across the public Signa website."
                st.rerun()
        with a3:
            if st.button("Reset to Default", key="adm_reset_btn", type="secondary", width="stretch"):
                st.session_state.admin_confirm_reset = True
                st.session_state.admin_confirm_logout = False
        with a4:
            if st.button("Log Out", key="adm_logout_btn", type="secondary", width="stretch"):
                if has_unsaved_edits:
                    st.session_state.admin_confirm_logout = True
                else:
                    st.session_state.admin_authenticated = False
                    st.rerun()

    if st.session_state.admin_flash:
        st.success(st.session_state.admin_flash)
        st.session_state.admin_flash = ""

    if has_unsaved_edits:
        st.warning(
            "You have unsaved changes in the editor. Click **Save Draft** or **Publish Changes** "
            "before closing or leaving `/admin`."
        )

    if st.session_state.admin_confirm_reset:
        st.warning("Confirm restoring all public website text, images, and design styles back to original Signa defaults?")
        r1, r2, _ = st.columns([1.0, 1.0, 2.5])
        with r1:
            if st.button("Confirm Reset to Default", key="adm_confirm_reset_yes", type="primary", width="stretch"):
                restored = reset_site_to_default()
                st.session_state.admin_draft = copy.deepcopy(restored)
                st.session_state.admin_editor_rev += 1
                st.session_state.admin_confirm_reset = False
                st.session_state.admin_flash = "Restored original Signa content and design across draft and live website."
                st.rerun()
        with r2:
            if st.button("Cancel Reset", key="adm_confirm_reset_no", type="secondary", width="stretch"):
                st.session_state.admin_confirm_reset = False
                st.rerun()

    if st.session_state.admin_confirm_logout:
        st.error("Discard unsaved edits and log out of Signa Admin?")
        lo1, lo2, _ = st.columns([1.0, 1.0, 2.5])
        with lo1:
            if st.button("Discard & Log Out", key="adm_confirm_logout_yes", type="primary", width="stretch"):
                st.session_state.pop("admin_draft", None)
                st.session_state.admin_confirm_logout = False
                st.session_state.admin_authenticated = False
                st.rerun()
        with lo2:
            if st.button("Stay in Editor", key="adm_confirm_logout_no", type="secondary", width="stretch"):
                st.session_state.admin_confirm_logout = False
                st.rerun()

    st.divider()

    # Main Split Studio: Left Editor Panel | Right Live Responsive Preview
    editor_col, preview_col = st.columns([1.05, 1.25], gap="large")

    with editor_col:
        tabs = st.tabs(
            [
                "Branding",
                "Home",
                "Recognition",
                "About",
                "Help / FAQ",
                "Footer",
                "Design & Images",
            ]
        )

        # --- TAB 1: BRANDING ---
        with tabs[0]:
            b = draft["branding"]
            b["website_name"] = st.text_input("Website Name", value=b["website_name"], key=f"b_name_v{rev}")
            b["brand_subtitle"] = st.text_input("Brand Subtitle", value=b["brand_subtitle"], key=f"b_sub_v{rev}")
            b["browser_tab_title"] = st.text_input("Browser Tab Title", value=b["browser_tab_title"], key=f"b_tab_v{rev}")
            b["tagline"] = st.text_input("Main Tagline", value=b["tagline"], key=f"b_tag_v{rev}")
            b["website_description"] = st.text_area(
                "Website Description", value=b["website_description"], height=90, key=f"b_desc_v{rev}"
            )
            b["footer_brand_description"] = st.text_input(
                "Footer Brand Description",
                value=b["footer_brand_description"],
                key=f"b_fdesc_v{rev}",
            )
            st.markdown("**Logo Image**")
            _render_image_field(b, "logo_image", "Logo Image", "logo", rev)

        # --- TAB 2: HOME PAGE ---
        with tabs[1]:
            h = draft["home"]
            h["hero_badge"] = st.text_input("Hero Badge", value=h["hero_badge"], key=f"h_badge_v{rev}")
            h["hero_heading"] = st.text_input("Hero Heading", value=h["hero_heading"], key=f"h_head_v{rev}")
            h["hero_subtitle"] = st.text_input("Hero Subtitle", value=h["hero_subtitle"], key=f"h_sub_v{rev}")
            h["hero_description"] = st.text_area(
                "Hero Description", value=h["hero_description"], height=90, key=f"h_desc_v{rev}"
            )
            c_btn1, c_btn2 = st.columns(2)
            with c_btn1:
                h["primary_cta_text"] = st.text_input(
                    "Primary Button Text", value=h["primary_cta_text"], key=f"h_pbtn_v{rev}"
                )
            with c_btn2:
                h["secondary_cta_text"] = st.text_input(
                    "Secondary Button Text", value=h["secondary_cta_text"], key=f"h_sbtn_v{rev}"
                )

            st.markdown("**Hero Illustration / Image**")
            _render_image_field(h, "hero_image", "Hero Image", "hero", rev)

            st.divider()
            h["features_heading"] = st.text_input(
                "Feature Section Heading", value=h["features_heading"], key=f"h_fhead_v{rev}"
            )
            h["features_subtitle"] = st.text_input(
                "Feature Section Subtitle", value=h["features_subtitle"], key=f"h_fsub_v{rev}"
            )

            st.markdown("**Feature Cards** (Add, edit, remove, or reorder)")
            cards_list = h["feature_cards"]
            for idx, card in enumerate(cards_list):
                with st.expander(f"Card {idx + 1}: {card['title']}", expanded=False):
                    card["title"] = st.text_input(
                        "Card Title", value=card["title"], key=f"fc_t_{idx}_v{rev}"
                    )
                    card["description"] = st.text_area(
                        "Card Description", value=card["description"], height=75, key=f"fc_d_{idx}_v{rev}"
                    )
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        if st.button("Move Up", key=f"fc_up_{idx}_v{rev}", disabled=idx == 0, width="stretch"):
                            _move_list_item(cards_list, idx, -1)
                            st.session_state.admin_editor_rev += 1
                            st.rerun()
                    with m2:
                        if st.button(
                            "Move Down",
                            key=f"fc_dn_{idx}_v{rev}",
                            disabled=idx == len(cards_list) - 1,
                            width="stretch",
                        ):
                            _move_list_item(cards_list, idx, 1)
                            st.session_state.admin_editor_rev += 1
                            st.rerun()
                    with m3:
                        if st.button(
                            "Remove Card",
                            key=f"fc_rm_{idx}_v{rev}",
                            disabled=len(cards_list) <= 1,
                            width="stretch",
                        ):
                            cards_list.pop(idx)
                            st.session_state.admin_editor_rev += 1
                            st.rerun()

            if len(cards_list) < 12:
                if st.button("+ Add Feature Card", key=f"fc_add_v{rev}", type="secondary"):
                    cards_list.append({"title": "New Feature", "description": "Describe this feature cleanly."})
                    st.session_state.admin_editor_rev += 1
                    st.rerun()

            st.divider()
            h["steps_heading"] = st.text_input("Steps Section Heading", value=h["steps_heading"], key=f"h_sthead_v{rev}")
            h["steps_subtitle"] = st.text_input("Steps Section Subtitle", value=h["steps_subtitle"], key=f"h_stsub_v{rev}")
            for s_idx, step_obj in enumerate(h["steps"]):
                with st.expander(f"Step {s_idx + 1}: {step_obj['title']}", expanded=False):
                    step_obj["title"] = st.text_input(
                        "Step Title", value=step_obj["title"], key=f"st_t_{s_idx}_v{rev}"
                    )
                    step_obj["description"] = st.text_area(
                        "Step Description", value=step_obj["description"], height=70, key=f"st_d_{s_idx}_v{rev}"
                    )

            st.divider()
            h["cta_heading"] = st.text_input("Final CTA Heading", value=h["cta_heading"], key=f"h_cta_h_v{rev}")
            h["cta_description"] = st.text_area(
                "Final CTA Description", value=h["cta_description"], height=75, key=f"h_cta_d_v{rev}"
            )

        # --- TAB 3: SIGN RECOGNITION ---
        with tabs[2]:
            st.info(
                "Labels and instructions edited here customize the visitor interface only; "
                "recognition models, supported gesture classes, and tracking pipelines stay protected."
            )
            r = draft["recognition"]
            r["page_heading"] = st.text_input("Page Heading", value=r["page_heading"], key=f"r_head_v{rev}")
            r["page_subtitle"] = st.text_area(
                "Page Subtitle", value=r["page_subtitle"], height=75, key=f"r_sub_v{rev}"
            )
            rc1, rc2 = st.columns(2)
            with rc1:
                r["start_button_label"] = st.text_input(
                    "Start Camera Button Label", value=r["start_button_label"], key=f"r_start_v{rev}"
                )
            with rc2:
                r["stop_button_label"] = st.text_input(
                    "Stop Camera Button Label", value=r["stop_button_label"], key=f"r_stop_v{rev}"
                )
            r["camera_instructions"] = st.text_input(
                "Camera Instructions", value=r["camera_instructions"], key=f"r_cinst_v{rev}"
            )
            r["help_instructions"] = st.text_input(
                "Help Instructions (optional caption below preview)",
                value=r["help_instructions"],
                key=f"r_hinst_v{rev}",
            )
            r["recognized_word_heading"] = st.text_input(
                "Running Word Card Heading", value=r["recognized_word_heading"], key=f"r_rw_v{rev}"
            )
            r["gestured_words_heading"] = st.text_input(
                "Recognized Text / Gestured Words Heading", value=r["gestured_words_heading"], key=f"r_gw_v{rev}"
            )
            r["paragraph_heading"] = st.text_input(
                "Paragraph Output Heading", value=r["paragraph_heading"], key=f"r_para_v{rev}"
            )
            r["clear_button_label"] = st.text_input(
                "Clear Button Label", value=r["clear_button_label"], key=f"r_clr_v{rev}"
            )
            r["empty_recognition_message"] = st.text_input(
                "Empty Recognition Message", value=r["empty_recognition_message"], key=f"r_emp_v{rev}"
            )
            r["empty_paragraph_message"] = st.text_input(
                "Empty Paragraph Message", value=r["empty_paragraph_message"], key=f"r_empp_v{rev}"
            )
            r["unrecognized_message"] = st.text_input(
                "Unrecognized Sign Message", value=r["unrecognized_message"], key=f"r_unrec_v{rev}"
            )
            r["camera_unavailable_message"] = st.text_input(
                "Camera Unavailable Error Message", value=r["camera_unavailable_message"], key=f"r_cerr_v{rev}"
            )
            r["service_unavailable_message"] = st.text_input(
                "Service Unavailable Message", value=r["service_unavailable_message"], key=f"r_serr_v{rev}"
            )

        # --- TAB 4: ABOUT SIGNA ---
        with tabs[3]:
            a = draft["about"]
            a["page_heading"] = st.text_input("About Heading", value=a["page_heading"], key=f"a_head_v{rev}")
            a["page_subtitle"] = st.text_input("About Subtitle", value=a["page_subtitle"], key=f"a_sub_v{rev}")
            a["what_is_heading"] = st.text_input("Section 1 Heading", value=a["what_is_heading"], key=f"a_wih_v{rev}")
            a["what_is_body"] = st.text_area("About Description", value=a["what_is_body"], height=90, key=f"a_wib_v{rev}")
            a["purpose_heading"] = st.text_input("Section 2 Heading", value=a["purpose_heading"], key=f"a_ph_v{rev}")
            a["purpose_body"] = st.text_area("Purpose Section", value=a["purpose_body"], height=90, key=f"a_pb_v{rev}")
            a["how_helps_heading"] = st.text_input("Section 3 Heading", value=a["how_helps_heading"], key=f"a_hhh_v{rev}")
            a["how_helps_body"] = st.text_area(
                "How Signa Helps (one point per line)", value=a["how_helps_body"], height=120, key=f"a_hhb_v{rev}"
            )
            a["who_uses_heading"] = st.text_input("Section 4 Heading", value=a["who_uses_heading"], key=f"a_wuh_v{rev}")
            a["who_uses_body"] = st.text_area(
                "Who Can Use Signa (one item per line)", value=a["who_uses_body"], height=110, key=f"a_wub_v{rev}"
            )
            a["capabilities_heading"] = st.text_input(
                "Section 5 Heading", value=a["capabilities_heading"], key=f"a_cph_v{rev}"
            )
            a["capabilities_body"] = st.text_area(
                "Current Capabilities Section", value=a["capabilities_body"], height=95, key=f"a_cpb_v{rev}"
            )
            st.markdown("**About Banner Illustration**")
            _render_image_field(a, "banner_image", "About Banner", "about", rev)

        # --- TAB 5: HELP / FAQ ---
        with tabs[4]:
            fq = draft["faq"]
            fq["page_heading"] = st.text_input("FAQ Heading", value=fq["page_heading"], key=f"fq_head_v{rev}")
            fq["page_subtitle"] = st.text_input("FAQ Subtitle", value=fq["page_subtitle"], key=f"fq_sub_v{rev}")

            faq_list = fq["items"]
            for idx, item in enumerate(faq_list):
                with st.expander(f"FAQ {idx + 1}: {item['question']}", expanded=False):
                    item["question"] = st.text_input(
                        "Question", value=item["question"], key=f"fq_q_{idx}_v{rev}"
                    )
                    item["answer"] = st.text_area(
                        "Answer", value=item["answer"], height=95, key=f"fq_a_{idx}_v{rev}"
                    )
                    f1, f2, f3 = st.columns(3)
                    with f1:
                        if st.button("Move Up", key=f"fq_up_{idx}_v{rev}", disabled=idx == 0, width="stretch"):
                            _move_list_item(faq_list, idx, -1)
                            st.session_state.admin_editor_rev += 1
                            st.rerun()
                    with f2:
                        if st.button(
                            "Move Down",
                            key=f"fq_dn_{idx}_v{rev}",
                            disabled=idx == len(faq_list) - 1,
                            width="stretch",
                        ):
                            _move_list_item(faq_list, idx, 1)
                            st.session_state.admin_editor_rev += 1
                            st.rerun()
                    with f3:
                        if st.button(
                            "Delete FAQ",
                            key=f"fq_del_{idx}_v{rev}",
                            disabled=len(faq_list) <= 1,
                            width="stretch",
                        ):
                            faq_list.pop(idx)
                            st.session_state.admin_editor_rev += 1
                            st.rerun()

            if len(faq_list) < 30:
                if st.button("+ Add FAQ Question", key=f"fq_add_v{rev}", type="secondary"):
                    faq_list.append(
                        {
                            "question": f"{len(faq_list) + 1}. New Question",
                            "answer": "Write a clear, helpful answer for visitors.",
                        }
                    )
                    st.session_state.admin_editor_rev += 1
                    st.rerun()

            st.divider()
            st.markdown("**Help / FAQ Illustration**")
            _render_image_field(fq, "illustration_image", "Help Illustration", "faq", rev)

        # --- TAB 6: FOOTER & NAVIGATION ---
        with tabs[5]:
            ft = draft["footer"]
            ft["description"] = st.text_input("Footer Description", value=ft["description"], key=f"ft_desc_v{rev}")
            ft["copyright_text"] = st.text_input(
                "Footer Copyright Text", value=ft["copyright_text"], key=f"ft_copy_v{rev}"
            )
            ft["show_footer_nav"] = st.checkbox(
                "Show navigation links inside footer",
                value=bool(ft.get("show_footer_nav", False)),
                key=f"ft_show_nav_v{rev}",
            )
            st.markdown("**Navigation Labels** (used in top bar and optional footer navigation)")
            for pk in PAGE_KEYS:
                ft["nav_labels"][pk] = st.text_input(
                    f"Label for '{pk}'",
                    value=ft["nav_labels"].get(pk, pk),
                    key=f"ft_lbl_{pk}_v{rev}",
                )

        # --- TAB 7: DESIGN & IMAGES ---
        with tabs[6]:
            d = draft["design"]
            st.markdown("**Colour Palette**")
            cp1, cp2, cp3, cp4 = st.columns(4)
            with cp1:
                d["primary_color"] = st.color_picker("Primary", value=d["primary_color"], key=f"d_prim_v{rev}")
                d["main_background"] = st.color_picker("Main Background", value=d["main_background"], key=f"d_mbg_v{rev}")
            with cp2:
                d["secondary_color"] = st.color_picker("Secondary", value=d["secondary_color"], key=f"d_sec_v{rev}")
                d["secondary_background"] = st.color_picker(
                    "Secondary Bg", value=d["secondary_background"], key=f"d_sbg_v{rev}"
                )
            with cp3:
                d["accent_color"] = st.color_picker("Accent", value=d["accent_color"], key=f"d_acc_v{rev}")
                d["main_text_color"] = st.color_picker("Main Text", value=d["main_text_color"], key=f"d_mtx_v{rev}")
            with cp4:
                d["border_color"] = st.color_picker("Borders", value=d["border_color"], key=f"d_brd_v{rev}")
                d["secondary_text_color"] = st.color_picker(
                    "Secondary Text", value=d["secondary_text_color"], key=f"d_stx_v{rev}"
                )

            st.markdown("**Accessibility Contrast Check**")
            _render_contrast_badge("Main Text on Main Background", d["main_text_color"], d["main_background"])
            _render_contrast_badge("Secondary Text on Main Background", d["secondary_text_color"], d["main_background"])
            _render_contrast_badge("White Label on Primary Button", "#FFFFFF", d["primary_color"])

            st.divider()
            st.markdown("**Typography**")
            font_options = list(SAFE_FONT_FAMILIES.keys())
            d["font_family"] = st.selectbox(
                "Font Family",
                options=font_options,
                index=font_options.index(d["font_family"]) if d["font_family"] in font_options else 0,
                key=f"d_font_v{rev}",
            )
            tf1, tf2, tf3 = st.columns(3)
            with tf1:
                d["heading_font_size_px"] = st.slider(
                    "Heading Size (px)", 28, 54, int(d["heading_font_size_px"]), key=f"d_hsz_v{rev}"
                )
            with tf2:
                d["body_font_size_px"] = st.slider(
                    "Body Size (px)", 13, 22, int(d["body_font_size_px"]), key=f"d_bsz_v{rev}"
                )
            with tf3:
                d["button_font_size_px"] = st.slider(
                    "Button Size (px)", 12, 18, int(d["button_font_size_px"]), key=f"d_btsz_v{rev}"
                )

            st.divider()
            st.markdown("**Layout & Surfaces**")
            ly1, ly2 = st.columns(2)
            with ly1:
                d["card_border_radius_px"] = st.slider(
                    "Card Border Radius (px)", 4, 28, int(d["card_border_radius_px"]), key=f"d_cr_v{rev}"
                )
                d["button_border_radius_px"] = st.slider(
                    "Button Border Radius (px)", 2, 24, int(d["button_border_radius_px"]), key=f"d_br_v{rev}"
                )
                shadow_opts = list(SHADOW_LEVELS.keys())
                d["card_shadow_intensity"] = st.selectbox(
                    "Card Shadow Intensity",
                    options=shadow_opts,
                    index=shadow_opts.index(d["card_shadow_intensity"])
                    if d["card_shadow_intensity"] in shadow_opts
                    else 1,
                    key=f"d_sh_v{rev}",
                )
            with ly2:
                d["section_spacing_px"] = st.slider(
                    "Section Spacing (px)", 12, 48, int(d["section_spacing_px"]), key=f"d_sp_v{rev}"
                )
                d["content_width_px"] = st.slider(
                    "Content Max Width (px)", 960, 1440, int(d["content_width_px"]), step=20, key=f"d_cw_v{rev}"
                )

            st.divider()
            st.markdown("**Uploaded Image Summary**")
            img_slots = [
                ("Logo Image", draft["branding"], "logo_image"),
                ("Hero Image", draft["home"], "hero_image"),
                ("About Banner", draft["about"], "banner_image"),
                ("Help Illustration", draft["faq"], "illustration_image"),
            ]
            for label_txt, target_dict, target_key in img_slots:
                c_img1, c_img2 = st.columns([2.2, 1.0], vertical_alignment="center")
                with c_img1:
                    st.write(f"**{label_txt}:** `{target_dict.get(target_key) or 'Default built-in'}`")
                with c_img2:
                    if target_dict.get(target_key):
                        if st.button(f"Remove {label_txt}", key=f"imgsum_rm_{target_key}_v{rev}", width="stretch"):
                            target_dict[target_key] = None
                            st.rerun()

        # Re-normalize draft in place after widget edits
        st.session_state.admin_draft = normalize_site_config(draft)

    # --- LIVE PREVIEW COLUMN ---
    with preview_col:
        st.markdown("### Live Preview")
        pv_c1, pv_c2 = st.columns([1.4, 1.0])
        with pv_c1:
            preview_page = st.selectbox(
                "Preview Page",
                options=PAGE_KEYS,
                key="adm_preview_page",
            )
        with pv_c2:
            viewport = st.radio(
                "Viewport",
                options=["Desktop", "Tablet", "Mobile"],
                horizontal=True,
                key="adm_preview_viewport",
            )

        preview_html = build_preview_html(
            st.session_state.admin_draft,
            preview_page,
            render_accessibility_hero_svg(),
        )
        vp_width = "stretch" if viewport == "Desktop" else (768 if viewport == "Tablet" else 390)
        st.iframe(
            preview_html,
            width=vp_width,
            height=780,
        )
