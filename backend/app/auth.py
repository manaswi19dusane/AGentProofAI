import secrets
from datetime import datetime, timedelta, timezone

import bcrypt
from anyio import to_thread
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import environment
from app.db.database import get_db
from app.db.repository import Repository


ALGORITHM = "HS256"
ALLOWED_ALGORITHMS = {"HS256", "HS384", "HS512"}
_hasher = PasswordHasher()
dummy_password_hash = _hasher.hash(secrets.token_urlsafe(32))
bearer_scheme = HTTPBearer(auto_error=False)


def get_password_hash(password: str) -> str:
    return _hasher.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        if hashed_password.startswith(("$2a$", "$2b$", "$2y$")):
            return bcrypt.checkpw(plain_password.encode(), hashed_password.encode())
        return _hasher.verify(hashed_password, plain_password)
    except (InvalidHashError, VerificationError, ValueError, TypeError):
        return False


def _signing_config() -> tuple[str, str, int]:
    values = environment()
    key = values.get("JWT_SECRET_KEY") or ""
    algorithm = values.get("JWT_ALGORITHM") or ALGORITHM
    try:
        minutes = int(values.get("JWT_ACCESS_TOKEN_EXPIRE_MINUTES") or values.get("ACCESS_TOKEN_EXPIRE_MINUTES") or 60)
        if len(key.encode()) < 32 or algorithm not in ALLOWED_ALGORITHMS or not 1 <= minutes <= 1440:
            raise ValueError
    except ValueError as exc:
        raise HTTPException(503, "Authentication is unavailable.") from exc
    return key, algorithm, minutes


def create_access_token(subject: str, expires_delta: timedelta | None = None) -> str:
    key, algorithm, minutes = _signing_config()
    now = datetime.now(timezone.utc)
    expires_at = now + (expires_delta if expires_delta is not None else timedelta(minutes=minutes))
    return jwt.encode({"sub": subject, "iat": now, "exp": expires_at}, key, algorithm=algorithm)


def credentials_error(detail: str = "Could not validate credentials.") -> HTTPException:
    return HTTPException(401, detail, headers={"WWW-Authenticate": "Bearer"})


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
):
    if credentials is None:
        raise credentials_error()
    key, algorithm, _ = _signing_config()
    try:
        payload = jwt.decode(credentials.credentials, key, algorithms=[algorithm],
                             options={"require_exp": True, "require_sub": True})
    except JWTError as exc:
        raise credentials_error() from exc
    subject = payload["sub"]
    repo = Repository(db)
    async with db.begin():
        if subject.startswith("uid:"):
            ident = subject.removeprefix("uid:")
            if not (1 <= len(ident) <= 10 and ident.isascii() and ident.isdecimal() and 0 < int(ident) < 2**31):
                raise credentials_error()
            user = await repo.user(int(ident))
        else:
            # Phase 1-3 tokens used the account email as their signed subject.
            user = await repo.user_by_email(subject)
        if user is None or not user.is_active:
            raise credentials_error()
    request.state.authenticated = True
    request.state.actor_id = user.id
    return user


async def authenticate(repo: Repository, email: str, password: str):
    # Release the DB connection while the password hash runs, then reload
    # the row under a lock before changing the hash or issuing a token.
    db = repo.session
    async with db.begin():
        user = await repo.user_by_email(email)
        expected = user.hashed_password if user else dummy_password_hash
        user_id = user.id if user else None
    matched = await to_thread.run_sync(verify_password, password, expected)
    replacement = None
    if user_id and matched and (not expected.startswith("$argon2") or _hasher.check_needs_rehash(expected)):
        replacement = await to_thread.run_sync(get_password_hash, password)
    async with db.begin():
        current = await repo.user_by_email(email, lock=True)
        valid = user_id is not None and matched and current is not None and current.is_active and current.id == user_id
        if valid and current.hashed_password != expected:
            valid = await to_thread.run_sync(verify_password, password, current.hashed_password)
        elif valid and replacement:
            current.hashed_password = replacement
        token = create_access_token(f"uid:{user_id}") if valid else None
        repo.audit("login", "success" if valid else "denied", user_id)
    if token is None:
        raise credentials_error("Incorrect email or password.")
    return token
