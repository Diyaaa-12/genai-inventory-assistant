"""Demo login and role checks.

Why this file exists: slide 6 promises "role-based access". Passwords are never
stored; we store a salted PBKDF2-SHA256 hash (Python standard library, so there
is no extra package to justify). Roles:
  viewer        - read-only
  dept_manager  - approves/rejects requests for their own department
  admin         - everything, including orders above the approval threshold
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

from sqlalchemy import select
from sqlalchemy.orm import Session

from inventory_ai import config
from inventory_ai.db.models import User

ROLES = ("viewer", "dept_manager", "admin")
PBKDF2_ITERATIONS = 200_000  # slows down brute-force guessing


def hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Return (hash_hex, salt_hex). A new random salt is made when none is given."""
    salt_hex = salt_hex or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), PBKDF2_ITERATIONS)
    return digest.hex(), salt_hex


def verify_password(password: str, hash_hex: str, salt_hex: str) -> bool:
    """Recompute the hash with the stored salt and compare in constant time."""
    candidate, _ = hash_password(password, salt_hex)
    return hmac.compare_digest(candidate, hash_hex)


def authenticate(session: Session, username: str, password: str) -> User | None:
    """Return the user if the username and password match, else None."""
    user = session.scalar(select(User).where(User.username == username))
    if user and verify_password(password, user.password_hash, user.salt):
        return user
    return None


def can_approve(user: User, department_code: str) -> bool:
    """Admins approve anything; managers only their own department; viewers nothing."""
    if user.role == "admin":
        return True
    return user.role == "dept_manager" and user.department_code == department_code


# Demo accounts (also listed in README). Passwords are demo-only.
DEMO_USERS = [
    # username, password, role, department
    ("admin", "admin123", "admin", None),
    ("fc_manager", "fc123", "dept_manager", "FC"),
    ("hk_manager", "hk123", "dept_manager", "HK"),
    ("fm_manager", "fm123", "dept_manager", "FM"),
    ("viewer", "viewer123", "viewer", None),
]


# ---------------------------------------------------------------- API tokens
# The REST API is stateless (several copies can run behind a load balancer), so it cannot keep a
# login session in memory. After a password check it hands out a signed token:
#     base64(payload JSON) + "." + HMAC-SHA256(payload, API_SECRET)
# Any API copy with the same secret can verify it without a database lookup. Changing the payload
# breaks the signature. This is the idea behind JWT, written with the standard library only.

def create_token(username: str, role: str, department_code: str | None,
                 secret: str | None = None, hours: float | None = None) -> str:
    payload = {"sub": username, "role": role, "dept": department_code,
               "exp": int(time.time() + 3600 * (hours if hours is not None else config.API_TOKEN_HOURS))}
    body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()
    return body + "." + _sign(body, secret or config.API_SECRET)


def verify_token(token: str, secret: str | None = None) -> dict | None:
    """The payload if the signature is valid and the token has not expired, else None."""
    try:
        body, signature = token.split(".", 1)
        if not hmac.compare_digest(signature, _sign(body, secret or config.API_SECRET)):
            return None                                   # forged or altered
        payload = json.loads(base64.urlsafe_b64decode(body.encode()))
    except (ValueError, json.JSONDecodeError):
        return None                                       # not a token at all
    return payload if payload.get("exp", 0) > time.time() else None


def _sign(body: str, secret: str) -> str:
    return hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()
