"""
Server-side authentication utilities for Signa's private /admin customization route.

Never stores or exposes hardcoded credentials in application source code.
Reads credentials exclusively from server environment variables or
`.streamlit/secrets.toml`:
  - SIGNA_ADMIN_PASSWORD_HASH (recommended: pbkdf2_sha256$<iters>$<salt>$<digest>)
  - SIGNA_ADMIN_PASSWORD (plaintext fallback if hash is not set)

CLI helper to configure a local password hash safely:
    python -m backend.admin_auth --set-password
"""

import argparse
import getpass
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import time
from typing import Any, Dict, Optional, Tuple

from backend.config import BASE_DIR

SECRETS_TOML_PATH = BASE_DIR / ".streamlit" / "secrets.toml"
PBKDF2_ITERATIONS = 200_000
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_SECONDS = 60


def hash_password(password: str, iterations: int = PBKDF2_ITERATIONS) -> str:
    """Create a salted PBKDF2-SHA256 credential string."""
    if not password:
        raise ValueError("Password cannot be empty.")
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    )
    return f"pbkdf2_sha256${iterations}${salt}${dk.hex()}"


def verify_password_against_hash(password: str, stored_hash: str) -> bool:
    """Verify a candidate password against a `pbkdf2_sha256$<iters>$<salt>$<hex>` hash."""
    try:
        scheme, iter_str, salt, digest_hex = stored_hash.strip().split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        if iterations < 10_000:
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            iterations,
        ).hex()
        return hmac.compare_digest(candidate, digest_hex)
    except Exception:
        return False


def _read_streamlit_secret(key: str) -> Optional[str]:
    """Safely look up a Streamlit secret without failing if secrets.toml does not exist."""
    try:
        import streamlit as st

        if SECRETS_TOML_PATH.exists():
            val = st.secrets.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    return None


def get_configured_credentials() -> Tuple[Optional[str], Optional[str]]:
    """Return (password_hash, plain_password) from environment or .streamlit/secrets.toml."""
    pw_hash = (os.environ.get("SIGNA_ADMIN_PASSWORD_HASH") or "").strip() or _read_streamlit_secret(
        "SIGNA_ADMIN_PASSWORD_HASH"
    )
    pw_plain = (os.environ.get("SIGNA_ADMIN_PASSWORD") or "").strip() or _read_streamlit_secret(
        "SIGNA_ADMIN_PASSWORD"
    )
    return pw_hash, pw_plain


def is_admin_configured() -> bool:
    """Return True only when a server-side admin credential has been configured."""
    pw_hash, pw_plain = get_configured_credentials()
    return bool(pw_hash or pw_plain)


def verify_admin_credentials(candidate_password: str) -> bool:
    """Validate candidate password cleanly in constant time against server credentials."""
    if not candidate_password:
        return False
    pw_hash, pw_plain = get_configured_credentials()
    if pw_hash:
        return verify_password_against_hash(candidate_password, pw_hash)
    if pw_plain:
        return hmac.compare_digest(candidate_password.encode("utf-8"), pw_plain.encode("utf-8"))
    return False


def attempt_admin_login(candidate_password: str, state: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Authenticate an admin login attempt with per-session brute-force rate limiting.
    """
    if not is_admin_configured():
        return False, "Admin authentication is not configured on the server."

    now = time.monotonic()
    locked_until = float(state.get("admin_locked_until", 0.0) or 0.0)
    if now < locked_until:
        remaining = max(1, int(locked_until - now))
        return False, f"Too many failed attempts. Try again in {remaining}s."

    if verify_admin_credentials(candidate_password):
        state["admin_authenticated"] = True
        state["admin_failed_attempts"] = 0
        state["admin_locked_until"] = 0.0
        return True, "Authenticated."

    attempts = int(state.get("admin_failed_attempts", 0) or 0) + 1
    state["admin_failed_attempts"] = attempts
    if attempts >= MAX_LOGIN_ATTEMPTS:
        state["admin_locked_until"] = now + LOCKOUT_SECONDS
        state["admin_failed_attempts"] = 0
        return False, f"Too many failed attempts. Locked for {LOCKOUT_SECONDS} seconds."

    remaining_tries = MAX_LOGIN_ATTEMPTS - attempts
    return False, f"Invalid password. {remaining_tries} attempt(s) remaining before temporary lockout."


def write_secrets_toml_hash(password_hash: str, secrets_path: Path = SECRETS_TOML_PATH) -> Path:
    """Write or update SIGNA_ADMIN_PASSWORD_HASH inside .streamlit/secrets.toml safely."""
    secrets_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    if secrets_path.exists():
        for raw_line in secrets_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped.startswith("SIGNA_ADMIN_PASSWORD_HASH") or stripped.startswith("SIGNA_ADMIN_PASSWORD"):
                continue
            lines.append(raw_line)
    lines.append(f'SIGNA_ADMIN_PASSWORD_HASH = "{password_hash}"')
    secrets_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return secrets_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Configure Signa private admin authentication.")
    parser.add_argument(
        "--set-password",
        action="store_true",
        help="Prompt for a private admin password and write its PBKDF2-SHA256 hash to .streamlit/secrets.toml.",
    )
    parser.add_argument(
        "--generate-hash",
        action="store_true",
        help="Print a PBKDF2-SHA256 hash to stdout for SIGNA_ADMIN_PASSWORD_HASH without writing to disk.",
    )
    args = parser.parse_args()

    if not args.set_password and not args.generate_hash:
        parser.print_help()
        return

    pw1 = getpass.getpass("Enter new Signa Admin password (min 8 chars): ")
    if len(pw1) < 8:
        print("Error: Password must be at least 8 characters.")
        return
    pw2 = getpass.getpass("Confirm password: ")
    if pw1 != pw2:
        print("Error: Passwords do not match.")
        return

    pw_hash = hash_password(pw1)
    if args.generate_hash:
        print(f'SIGNA_ADMIN_PASSWORD_HASH="{pw_hash}"')
    else:
        target = write_secrets_toml_hash(pw_hash)
        print(f"Saved salted PBKDF2-SHA256 hash to: {target}")


if __name__ == "__main__":
    main()
