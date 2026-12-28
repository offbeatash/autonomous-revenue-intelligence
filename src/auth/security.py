"""
Authentication, Argon2 password hashing, JWT access tokens, and rotating refresh tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import re
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import Header, HTTPException
import jwt
from jwt import InvalidTokenError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from src.agents.sql_tools import get_engine_cached

_PASSWORD_HASHER = PasswordHasher()
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
VALID_ROLES = {"admin", "analyst", "viewer"}
JWT_ISSUER = "autonomous-revenue-intelligence"
JWT_AUDIENCE = "ari-api"


@dataclass(frozen=True)
class AuthContext:
    user_id: int
    email: str
    org_id: int
    role: str
    auth_method: str = "jwt"


def _get_jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    app_env = os.getenv("APP_ENV", "development").strip().lower()
    if not secret or secret.startswith("CHANGE_ME"):
        raise HTTPException(
            status_code=503,
            detail="JWT_SECRET_KEY is not configured.",
        )
    if app_env == "production" and (len(secret) < 32 or secret.lower() in {"secret", "changeme", "test", "dev"}):
        raise HTTPException(
            status_code=503,
            detail="JWT_SECRET_KEY is too weak for production (minimum 32 characters required).",
        )
    return secret


def validate_email(email: str) -> str:
    cleaned = email.strip().lower()
    if not _EMAIL_RE.fullmatch(cleaned) or len(cleaned) > 255:
        raise ValueError("Invalid email address.")
    return cleaned


def validate_password(password: str) -> str:
    if len(password) < 8 or len(password) > 128:
        raise ValueError("Password must be between 8 and 128 characters.")
    return password


def hash_password(password: str) -> str:
    return _PASSWORD_HASHER.hash(validate_password(password))


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _PASSWORD_HASHER.verify(password_hash, password)
    except VerifyMismatchError:
        return False


def hash_refresh_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_access_token(ctx: AuthContext) -> str:
    minutes = int(os.getenv("JWT_ACCESS_TOKEN_MINUTES", "15"))
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(ctx.user_id),
        "email": ctx.email,
        "org_id": int(ctx.org_id),
        "role": ctx.role,
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=minutes)).timestamp()),
        "jti": secrets.token_hex(8),
    }
    return jwt.encode(payload, _get_jwt_secret(), algorithm="HS256")


def decode_access_token(token: str) -> AuthContext:
    try:
        payload = jwt.decode(
            token,
            _get_jwt_secret(),
            algorithms=["HS256"],
            issuer=JWT_ISSUER,
            audience=JWT_AUDIENCE,
        )
        role = str(payload["role"])
        if role not in VALID_ROLES:
            raise InvalidTokenError("Invalid role claim.")
        return AuthContext(
            user_id=int(payload["sub"]),
            email=str(payload["email"]),
            org_id=int(payload["org_id"]),
            role=role,
            auth_method="jwt",
        )
    except (InvalidTokenError, KeyError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired access token.") from exc


def register_user_and_org(
    email: str,
    password: str,
    org_name: str,
    full_name: str | None = None,
    engine=None,
) -> AuthContext:
    """Register a new user and create their own organization with role='admin'."""
    norm_email = validate_email(email)
    pw_hash = hash_password(password)
    clean_org = org_name.strip()
    if len(clean_org) < 2 or len(clean_org) > 200:
        raise ValueError("Organization name must be between 2 and 200 characters.")
    base_slug = re.sub(r"[^a-z0-9]+", "-", clean_org.lower()).strip("-") or "org"
    slug = f"{base_slug[:90]}-{secrets.token_hex(4)}"

    target_engine = engine or get_engine_cached(role="auth")
    try:
        with target_engine.begin() as conn:
            try:
                existing = conn.execute(
                    text("SELECT user_id FROM dbo.users WHERE email = :email"),
                    {"email": norm_email},
                ).scalar()
                if existing is not None:
                    raise HTTPException(status_code=409, detail="Email is already registered.")

                org_id = conn.execute(
                    text(
                        """
                        INSERT INTO dbo.organizations (name, slug, status)
                        OUTPUT INSERTED.org_id
                        VALUES (:name, :slug, 'active')
                        """
                    ),
                    {"name": clean_org, "slug": slug},
                ).scalar_one()

                user_id = conn.execute(
                    text(
                        """
                        INSERT INTO dbo.users (email, password_hash, full_name, is_active)
                        OUTPUT INSERTED.user_id
                        VALUES (:email, :pw_hash, :full_name, 1)
                        """
                    ),
                    {"email": norm_email, "pw_hash": pw_hash, "full_name": (full_name or "").strip() or None},
                ).scalar_one()

                conn.execute(
                    text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oid, @read_only = 0"),
                    {"oid": int(org_id)},
                )
                conn.execute(
                    text(
                        """
                        INSERT INTO dbo.organization_memberships (org_id, user_id, role)
                        VALUES (:org_id, :user_id, 'admin')
                        """
                    ),
                    {"org_id": int(org_id), "user_id": int(user_id)},
                )
            finally:
                try:
                    conn.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = NULL, @read_only = 0"))
                except Exception:
                    pass
    except IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Email or organization is already registered.") from exc

    return AuthContext(user_id=int(user_id), email=norm_email, org_id=int(org_id), role="admin")


def authenticate_user(email: str, password: str, org_id: int | None = None, engine=None) -> AuthContext:
    norm_email = validate_email(email)
    target_engine = engine or get_engine_cached(role="auth")
    with target_engine.connect() as conn:
        row = conn.execute(
            text("EXEC dbo.usp_auth_login_lookup @email = :email, @org_id = :oid"),
            {"email": norm_email, "oid": org_id},
        ).mappings().first()
        if not row or not bool(row["is_active"]):
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        if not verify_password(password, str(row["password_hash"])):
            raise HTTPException(status_code=401, detail="Invalid email or password.")
        if row["org_id"] is None or row["role"] is None:
            raise HTTPException(status_code=403, detail="User has no active organization membership.")

    return AuthContext(
        user_id=int(row["user_id"]),
        email=str(row["email"]),
        org_id=int(row["org_id"]),
        role=str(row["role"]),
    )


def issue_refresh_token(ctx: AuthContext, engine=None) -> str:
    raw_token = secrets.token_urlsafe(48)
    token_hash = hash_refresh_token(raw_token)
    days = int(os.getenv("JWT_REFRESH_TOKEN_DAYS", "7"))
    expires_at = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=days)

    target_engine = engine or get_engine_cached(role="auth")
    with target_engine.begin() as conn:
        try:
            conn.execute(
                text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oid, @read_only = 0"),
                {"oid": int(ctx.org_id)},
            )
            conn.execute(
                text(
                    """
                    INSERT INTO dbo.refresh_tokens (user_id, org_id, token_hash, expires_at)
                    VALUES (:uid, :oid, :thash, :exp)
                    """
                ),
                {"uid": ctx.user_id, "oid": ctx.org_id, "thash": token_hash, "exp": expires_at},
            )
        finally:
            try:
                conn.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = NULL, @read_only = 0"))
            except Exception:
                pass
    return raw_token


def rotate_refresh_token(raw_token: str, engine=None) -> tuple[AuthContext, str]:
    token_hash = hash_refresh_token(raw_token)
    new_raw = secrets.token_urlsafe(48)
    new_hash = hash_refresh_token(new_raw)
    days = int(os.getenv("JWT_REFRESH_TOKEN_DAYS", "7"))
    new_exp = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(days=days)
    target_engine = engine or get_engine_cached(role="auth")

    with target_engine.begin() as conn:
        row = conn.execute(
            text(
                """
                EXEC dbo.usp_auth_rotate_refresh_token
                    @token_hash = :thash,
                    @new_hash = :new_hash,
                    @new_expires_at = :new_exp
                """
            ),
            {"thash": token_hash, "new_hash": new_hash, "new_exp": new_exp},
        ).mappings().first()

        if not row or row["outcome"] == "not_found":
            raise HTTPException(status_code=401, detail="Invalid refresh token.")
        if row["outcome"] == "replay_detected":
            raise HTTPException(status_code=401, detail="Refresh token replay detected; session revoked.")
        if row["outcome"] != "ok":
            raise HTTPException(status_code=401, detail="Refresh token expired or inactive.")

        ctx = AuthContext(
            user_id=int(row["user_id"]),
            email=str(row["email"]),
            org_id=int(row["org_id"]),
            role=str(row["role"]),
        )
    return ctx, new_raw


def revoke_refresh_token(raw_token: str, engine=None) -> None:
    token_hash = hash_refresh_token(raw_token)
    target_engine = engine or get_engine_cached(role="auth")
    with target_engine.begin() as conn:
        conn.execute(
            text("EXEC dbo.usp_auth_revoke_refresh_token @token_hash = :thash"),
            {"thash": token_hash},
        )


def add_organization_member(
    org_id: int,
    email: str,
    password: str,
    role: str,
    full_name: str | None = None,
    engine=None,
) -> dict:
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported role: {role}")
    norm_email = validate_email(email)
    pw_hash = hash_password(password)
    target_engine = engine or get_engine_cached(role="auth")
    with target_engine.begin() as conn:
        try:
            conn.execute(
                text("EXEC sys.sp_set_session_context @key = N'org_id', @value = :oid, @read_only = 0"),
                {"oid": int(org_id)},
            )
            user_id = conn.execute(
                text("SELECT user_id FROM dbo.users WHERE email = :email"),
                {"email": norm_email},
            ).scalar()
            if user_id is None:
                user_id = conn.execute(
                    text(
                        """
                        INSERT INTO dbo.users (email, password_hash, full_name, is_active)
                        OUTPUT INSERTED.user_id
                        VALUES (:email, :pw_hash, :full_name, 1)
                        """
                    ),
                    {"email": norm_email, "pw_hash": pw_hash, "full_name": (full_name or "").strip() or None},
                ).scalar_one()

            existing_mem = conn.execute(
                text("SELECT membership_id FROM dbo.organization_memberships WHERE org_id = :oid AND user_id = :uid"),
                {"oid": int(org_id), "uid": int(user_id)},
            ).scalar()
            if existing_mem is not None:
                raise HTTPException(status_code=409, detail="User is already a member of this organization.")

            conn.execute(
                text(
                    """
                    INSERT INTO dbo.organization_memberships (org_id, user_id, role)
                    VALUES (:oid, :uid, :role)
                    """
                ),
                {"oid": int(org_id), "uid": int(user_id), "role": role},
            )
        finally:
            try:
                conn.execute(text("EXEC sys.sp_set_session_context @key = N'org_id', @value = NULL, @read_only = 0"))
            except Exception:
                pass
    return {"user_id": int(user_id), "email": norm_email, "org_id": int(org_id), "role": role}


def get_current_context(
    authorization: str | None = Header(default=None, alias="Authorization"),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> AuthContext:
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        if not token:
            raise HTTPException(status_code=401, detail="Missing bearer token.")
        return decode_access_token(token)

    app_env = os.getenv("APP_ENV", "development").strip().lower()
    allow_dev_key = os.getenv("ALLOW_DEV_API_KEY", "0").strip() == "1"
    if app_env != "production" and allow_dev_key:
        expected_key = os.getenv("API_KEY", "").strip()
        if expected_key and x_api_key and hmac.compare_digest(x_api_key, expected_key):
            dev_org_id = int(os.getenv("DEV_ORG_ID", "1"))
            return AuthContext(
                user_id=0,
                email="dev-service@local",
                org_id=dev_org_id,
                role="analyst",
                auth_method="dev_api_key",
            )

    raise HTTPException(status_code=401, detail="Authentication required (Bearer JWT).")


def require_roles(*allowed_roles: str):
    def _dep(authorization: str | None = Header(default=None, alias="Authorization"),
             x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> AuthContext:
        ctx = get_current_context(authorization=authorization, x_api_key=x_api_key)
        if ctx.role not in allowed_roles:
            raise HTTPException(status_code=403, detail=f"Role '{ctx.role}' lacks permission for this action.")
        return ctx
    return _dep
