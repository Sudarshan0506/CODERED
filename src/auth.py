"""Email-based authentication and persistent access control for CampusPulse."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import streamlit as st

PBKDF2_ITERATIONS = 120_000
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 30
USERS_FILE = Path(__file__).resolve().parents[1] / ".campuspulse_users.json"
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(password: str, salt_hex: Optional[str] = None) -> str:
    """Create a salted PBKDF2-HMAC-SHA256 password digest string."""
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 digest in constant time."""
    try:
        scheme, iter_str, salt_hex, expected_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        computed = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            iterations,
        )
        return hmac.compare_digest(computed.hex(), expected_hex)
    except Exception:
        return False


def _seed_default_users() -> Dict[str, Dict[str, str]]:
    """Return initial salted email accounts (no 'admin' username/password defaults)."""
    return {
        "facilities@campuspulse.edu": {
            "password_hash": hash_password("SmartGrid#9426", salt_hex="a1b2c3d4e5f60718293a4b5c6d7e8f90"),
            "role": "Campus Energy Admin",
            "display_name": "Facilities & Energy Admin",
        },
        "operations@campuspulse.edu": {
            "password_hash": hash_password("CampusOps#7315", salt_hex="0f1e2d3c4b5a69788796a5b4c3d2e1f0"),
            "role": "Operations Engineer",
            "display_name": "Campus Operations Desk",
        },
    }


def _save_user_store(users: Dict[str, Dict[str, str]], store_path: Path = USERS_FILE) -> None:
    """Persist PBKDF2-hashed accounts atomically to local JSON storage."""
    tmp_path = store_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(users, indent=2), encoding="utf-8")
    tmp_path.replace(store_path)


def load_user_directory(store_path: Path = USERS_FILE) -> Dict[str, Dict[str, str]]:
    """Load persistent email accounts merged with optional environment overrides."""
    if not store_path.exists():
        users = _seed_default_users()
        _save_user_store(users, store_path)
    else:
        try:
            loaded = json.loads(store_path.read_text(encoding="utf-8"))
            users = {str(k).strip().lower(): dict(v) for k, v in loaded.items() if isinstance(v, dict)}
            if not users:
                users = _seed_default_users()
                _save_user_store(users, store_path)
        except Exception:
            users = _seed_default_users()

    env_raw = os.environ.get("CAMPUSPULSE_AUTH_JSON", "").strip()
    if env_raw:
        try:
            parsed = json.loads(env_raw)
            if isinstance(parsed, dict):
                for email, cfg in parsed.items():
                    if isinstance(cfg, dict) and "password" in cfg:
                        users[str(email).strip().lower()] = {
                            "password_hash": hash_password(str(cfg["password"])),
                            "role": str(cfg.get("role", "Authorized User")),
                            "display_name": str(cfg.get("display_name", email)),
                        }
        except Exception:
            pass

    return users


def validate_email_format(email: str) -> bool:
    """Return True if email matches standard user@domain.tld structure."""
    return bool(EMAIL_PATTERN.match(email.strip()))


def validate_password_strength(password: str) -> Tuple[bool, str]:
    """Ensure passwords meet minimum security hygiene (length >= 8, not 'admin')."""
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if password.strip().lower() in {"admin", "password", "12345678", "campuspulse"}:
        return False, "Please choose a stronger password than a common word."
    return True, ""


def authenticate_user(
    email: str,
    password: str,
    store_path: Path = USERS_FILE,
) -> Tuple[bool, Optional[Dict[str, str]], str]:
    """Validate email & password and return (ok, user_profile, status_message)."""
    clean_email = email.strip().lower()
    if not clean_email or not password:
        return False, None, "Please enter both email and password."

    users = load_user_directory(store_path=store_path)
    record = users.get(clean_email)
    if not record or not verify_password(password, record["password_hash"]):
        return False, None, "Invalid email or password."

    profile = {
        "email": clean_email,
        "role": record["role"],
        "display_name": record["display_name"],
        "authenticated_at": time.strftime("%d %b %Y, %H:%M"),
    }
    return True, profile, "Signed in successfully."


def update_user_credentials(
    current_email: str,
    current_password: str,
    new_email: str,
    new_password: str,
    new_display_name: Optional[str] = None,
    store_path: Path = USERS_FILE,
) -> Tuple[bool, Optional[Dict[str, str]], str]:
    """Update the signed-in user's email, password, and optional display name."""
    cur_email = current_email.strip().lower()
    target_email = new_email.strip().lower()

    users = load_user_directory(store_path=store_path)
    record = users.get(cur_email)
    if not record or not verify_password(current_password, record["password_hash"]):
        return False, None, "Current password is incorrect."

    if not validate_email_format(target_email):
        return False, None, "Please enter a valid email address (e.g., name@domain.com)."

    if target_email != cur_email and target_email in users:
        return False, None, f"An account for '{target_email}' already exists."

    if new_password:
        strong, msg = validate_password_strength(new_password)
        if not strong:
            return False, None, msg
        pw_hash = hash_password(new_password)
    else:
        pw_hash = record["password_hash"]

    updated_record = {
        "password_hash": pw_hash,
        "role": record["role"],
        "display_name": (new_display_name or record["display_name"]).strip() or record["display_name"],
    }
    if target_email != cur_email:
        users.pop(cur_email, None)
    users[target_email] = updated_record
    _save_user_store(users, store_path=store_path)

    profile = {
        "email": target_email,
        "role": updated_record["role"],
        "display_name": updated_record["display_name"],
        "authenticated_at": time.strftime("%d %b %Y, %H:%M"),
    }
    return True, profile, "Account credentials updated successfully."


def add_user_account(
    email: str,
    password: str,
    role: str,
    display_name: str,
    store_path: Path = USERS_FILE,
) -> Tuple[bool, str]:
    """Create a new authorized account in the local store."""
    clean_email = email.strip().lower()
    if not validate_email_format(clean_email):
        return False, "Please enter a valid email address."

    strong, msg = validate_password_strength(password)
    if not strong:
        return False, msg

    users = load_user_directory(store_path=store_path)
    if clean_email in users:
        return False, f"Account '{clean_email}' already exists."

    users[clean_email] = {
        "password_hash": hash_password(password),
        "role": role,
        "display_name": display_name.strip() or clean_email.split("@")[0],
    }
    _save_user_store(users, store_path=store_path)
    return True, f"Created access account for {clean_email}."


def remove_user_account(
    email: str,
    acting_email: str,
    store_path: Path = USERS_FILE,
) -> Tuple[bool, str]:
    """Remove a non-self authorized account."""
    target = email.strip().lower()
    if target == acting_email.strip().lower():
        return False, "You cannot remove the currently signed-in account."

    users = load_user_directory(store_path=store_path)
    if target not in users:
        return False, f"Account '{target}' not found."
    if len(users) <= 1:
        return False, "Cannot remove the last remaining access account."

    users.pop(target)
    _save_user_store(users, store_path=store_path)
    return True, f"Removed access for {target}."


def list_user_accounts(store_path: Path = USERS_FILE) -> List[Dict[str, str]]:
    """Return sanitized account list without password hashes."""
    users = load_user_directory(store_path=store_path)
    return [
        {
            "Email": email,
            "Display Name": info["display_name"],
            "Role": info["role"],
        }
        for email, info in sorted(users.items())
    ]


def is_authenticated() -> bool:
    """Return True if the current Streamlit session has a valid authenticated user."""
    return bool(st.session_state.get("auth_user"))


def logout_user() -> None:
    """Clear current user authentication state."""
    st.session_state.pop("auth_user", None)


def render_login_page() -> None:
    """Render the dark-navy CampusPulse login gate for unauthenticated visitors."""
    if "auth_failed_attempts" not in st.session_state:
        st.session_state["auth_failed_attempts"] = 0
    if "auth_lockout_until" not in st.session_state:
        st.session_state["auth_lockout_until"] = 0.0

    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] { display: none !important; }
        div[data-testid="collapsedControl"] { display: none !important; }
        .cp-login-header {
            text-align: center;
            padding: 1.4rem 1.2rem 1.0rem 1.2rem;
            border-radius: 18px 18px 0 0;
            background: linear-gradient(135deg, rgba(14, 30, 62, 0.96), rgba(9, 20, 44, 0.98));
            border: 1px solid rgba(0, 229, 255, 0.25);
            border-bottom: none;
            margin-top: 2.2rem;
        }
        .cp-login-title {
            font-size: 1.75rem;
            font-weight: 800;
            margin: 0.45rem 0 0.2rem 0;
            background: linear-gradient(90deg, #FFFFFF 0%, #7DD3FC 60%, #00E5FF 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .cp-login-sub {
            color: #94A3B8;
            font-size: 0.9rem;
        }
        div[data-testid="stForm"] {
            background: rgba(11, 22, 46, 0.92);
            border: 1px solid rgba(0, 229, 255, 0.25);
            border-top: 1px solid rgba(56, 189, 248, 0.14);
            border-radius: 0 0 18px 18px;
            padding: 1.35rem 1.5rem 1.5rem 1.5rem;
            box-shadow: 0 18px 40px rgba(2, 8, 23, 0.65);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    _, center_col, _ = st.columns([1.15, 1.4, 1.15])
    with center_col:
        st.markdown(
            """
            <div class="cp-login-header">
                <span class="cp-badge">🔒 Protected Operations Link</span>
                <h1 class="cp-login-title">CampusPulse</h1>
                <div class="cp-login-sub">
                    Smart Campus Operations &amp; Energy Intelligence<br>
                    Sign in with your authorized campus email to continue
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        now = time.time()
        lock_remaining = int(max(0.0, st.session_state["auth_lockout_until"] - now))

        with st.form("campuspulse_login_form", clear_on_submit=False):
            email = st.text_input("Campus Email", placeholder="name@campuspulse.edu")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submitted = st.form_submit_button(
                "Sign In to CampusPulse",
                type="primary",
                width="stretch",
                disabled=lock_remaining > 0,
            )

        if lock_remaining > 0:
            st.error(f"Too many failed attempts. Please wait {lock_remaining}s before retrying.")
        elif submitted:
            ok, profile, msg = authenticate_user(email, password)
            if ok and profile is not None:
                st.session_state["auth_user"] = profile
                st.session_state["auth_failed_attempts"] = 0
                st.session_state["auth_lockout_until"] = 0.0
                st.rerun()
            else:
                st.session_state["auth_failed_attempts"] += 1
                if st.session_state["auth_failed_attempts"] >= MAX_FAILED_ATTEMPTS:
                    st.session_state["auth_lockout_until"] = time.time() + LOCKOUT_SECONDS
                    st.session_state["auth_failed_attempts"] = 0
                    st.error(f"Too many failed attempts. Login locked for {LOCKOUT_SECONDS}s.")
                else:
                    remaining_tries = MAX_FAILED_ATTEMPTS - st.session_state["auth_failed_attempts"]
                    st.error(f"{msg} ({remaining_tries} attempt(s) remaining)")

        st.caption(
            "Authorized campus personnel only. You can update your email and password after signing in under Access Settings."
        )
