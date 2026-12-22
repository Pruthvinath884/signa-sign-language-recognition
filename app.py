"""
Signa – Indian Sign Language Recognition Platform
Entrypoint and URL router:
  - `/`      : Public-facing Signa platform (Home, Sign Recognition, About Signa, Help / FAQ)
  - `/admin` : Private authentication-protected Website Customization Studio

Launch command:
    streamlit run app.py
"""

import streamlit as st

from backend.site_content import load_published_config
from frontend.admin_editor import render_admin_route
from frontend.public_site import (
    get_hand_detector,
    get_recognizer,
    get_video_processor,
    get_webcam_manager,
    run_public_site,
)

__all__ = [
    "get_webcam_manager",
    "get_hand_detector",
    "get_recognizer",
    "get_video_processor",
    "main",
]


def _public_entry() -> None:
    run_public_site()


def _admin_entry() -> None:
    render_admin_route()


def main() -> None:
    pub_cfg = load_published_config()
    public_title = pub_cfg["branding"]["browser_tab_title"] or "Signa"
    pages = [
        st.Page(_public_entry, title=public_title, icon="🤟", default=True),
        st.Page(_admin_entry, title="Signa Admin", url_path="admin", visibility="hidden"),
    ]
    nav = st.navigation(pages, position="hidden")
    nav.run()


if __name__ == "__main__":
    main()
