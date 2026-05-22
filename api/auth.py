from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from bson import ObjectId
from passlib.context import CryptContext
from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

MONGODB_URI = (os.environ.get("MONGODB_URI") or "").strip()
MONGODB_DB_NAME = (os.environ.get("MONGODB_DB_NAME") or "textsum").strip()
MONGODB_USER_COLLECTION = (os.environ.get("MONGODB_USER_COLLECTION") or "users").strip()

JWT_SECRET_KEY = (os.environ.get("JWT_SECRET_KEY") or "").strip()
JWT_ALGORITHM = (os.environ.get("JWT_ALGORITHM") or "HS256").strip()
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.environ.get("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
REFRESH_TOKEN_EXPIRE_DAYS = int(os.environ.get("REFRESH_TOKEN_EXPIRE_DAYS", "7"))

_pwd = CryptContext(schemes=["bcrypt"], deprecated="auto")
_mongo_client: MongoClient | None = None


class AuthError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _require_auth_env() -> None:
    if not MONGODB_URI:
        raise AuthError("AUTH_CONFIG_ERROR", "Thiếu MONGODB_URI cho luồng xác thực.", 503)
    if not JWT_SECRET_KEY:
        raise AuthError("AUTH_CONFIG_ERROR", "Thiếu JWT_SECRET_KEY cho luồng xác thực.", 503)


def _get_client() -> MongoClient:
    global _mongo_client
    _require_auth_env()
    if _mongo_client is None:
        _mongo_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
    return _mongo_client


def _users_col() -> Collection:
    client = _get_client()
    return client[MONGODB_DB_NAME][MONGODB_USER_COLLECTION]


def get_database():
    client = _get_client()
    return client[MONGODB_DB_NAME]


def init_auth_indexes() -> None:
    col = _users_col()
    col.create_index([("email", ASCENDING)], unique=True, name="uq_users_email")
    col.create_index([("role", ASCENDING)], name="idx_users_role")
    col.create_index([("lastLoginAt", ASCENDING)], name="idx_users_last_login")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_email(email: str) -> str:
    val = email.strip().lower()
    if not EMAIL_RE.fullmatch(val):
        raise AuthError("INVALID_BODY", "Email không hợp lệ.", 400)
    return val


def _to_auth_user(doc: dict[str, Any]) -> dict[str, Any]:
    last_login = doc.get("lastLoginAt")
    return {
        "id": str(doc["_id"]),
        "email": str(doc["email"]),
        "fullName": str(doc.get("fullName") or ""),
        "isActive": bool(doc.get("isActive", True)),
        "role": str(doc.get("role", "user")),
        "lastLoginAt": last_login.isoformat() if last_login else None,
    }


def hash_password(password: str) -> str:
    return _pwd.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return _pwd.verify(plain_password, hashed_password)


def _sign_token(payload: dict[str, Any], expires_delta: timedelta) -> str:
    now = _utc_now()
    to_encode = {
        **payload,
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
    }
    return jwt.encode(to_encode, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def create_access_token(user_id: str, email: str, role: str = "user") -> str:
    return _sign_token(
        {"sub": user_id, "email": email, "role": role, "type": "access"},
        timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
    )


def create_refresh_token(user_id: str, email: str, role: str = "user") -> str:
    return _sign_token(
        {"sub": user_id, "email": email, "role": role, "type": "refresh"},
        timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS),
    )


def decode_token(token: str) -> dict[str, Any]:
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError as e:
        raise AuthError("UNAUTHORIZED", "Token đã hết hạn.", 401) from e
    except jwt.InvalidTokenError as e:
        raise AuthError("UNAUTHORIZED", "Token không hợp lệ.", 401) from e
    return payload


def register_user(email: str, password: str, full_name: str) -> dict[str, Any]:
    if len(password) < 8:
        raise AuthError("INVALID_BODY", "Mật khẩu tối thiểu 8 ký tự.", 400)
    full_name = full_name.strip()
    if not full_name:
        raise AuthError("INVALID_BODY", "Họ tên không được để trống.", 400)
    email = _normalize_email(email)
    col = _users_col()
    now = _utc_now()
    doc = {
        "email": email,
        "passwordHash": hash_password(password),
        "fullName": full_name,
        "isActive": True,
        "role": "user",
        "createdAt": now,
        "updatedAt": now,
    }
    try:
        result = col.insert_one(doc)
    except DuplicateKeyError as e:
        raise AuthError("EMAIL_EXISTS", "Email đã được đăng ký.", 409) from e
    created = col.find_one({"_id": result.inserted_id})
    if not created:
        raise AuthError("AUTH_FAILED", "Không thể tạo tài khoản.", 503)
    return _to_auth_user(created)


def login_user(email: str, password: str) -> dict[str, Any]:
    email = _normalize_email(email)
    col = _users_col()
    doc = col.find_one({"email": email})
    if not doc or not verify_password(password, str(doc.get("passwordHash", ""))):
        raise AuthError("INVALID_CREDENTIALS", "Email hoặc mật khẩu không đúng.", 401)
    if not bool(doc.get("isActive", True)):
        raise AuthError("USER_DISABLED", "Tài khoản đã bị vô hiệu hóa.", 403)
    
    # Cập nhật lastLoginAt
    now = _utc_now()
    col.update_one({"_id": doc["_id"]}, {"$set": {"lastLoginAt": now}})
    doc["lastLoginAt"] = now
    
    return _to_auth_user(doc)


def build_token_pair(user: dict[str, Any]) -> dict[str, Any]:
    role = user.get("role", "user")
    access_token = create_access_token(user["id"], user["email"], role)
    refresh_token = create_refresh_token(user["id"], user["email"], role)
    return {
        "accessToken": access_token,
        "refreshToken": refresh_token,
        "tokenType": "bearer",
        "expiresIn": ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    }


def get_user_by_id(user_id: str) -> dict[str, Any]:
    col = _users_col()
    try:
        oid = ObjectId(user_id)
    except Exception as e:
        raise AuthError("UNAUTHORIZED", "Token người dùng không hợp lệ.", 401) from e
    doc = col.find_one({"_id": oid})
    if not doc:
        raise AuthError("UNAUTHORIZED", "Không tìm thấy người dùng.", 401)
    if not bool(doc.get("isActive", True)):
        raise AuthError("USER_DISABLED", "Tài khoản đã bị vô hiệu hóa.", 403)
    return _to_auth_user(doc)


def refresh_access_token(refresh_token: str) -> dict[str, Any]:
    payload = decode_token(refresh_token)
    if payload.get("type") != "refresh":
        raise AuthError("UNAUTHORIZED", "Refresh token không hợp lệ.", 401)
    user_id = str(payload.get("sub") or "")
    if not user_id:
        raise AuthError("UNAUTHORIZED", "Refresh token không hợp lệ.", 401)
    user = get_user_by_id(user_id)
    return build_token_pair(user)


def get_current_user_from_access_token(token: str) -> dict[str, Any]:
    payload = decode_token(token)
    if payload.get("type") != "access":
        raise AuthError("UNAUTHORIZED", "Access token không hợp lệ.", 401)
    user_id = str(payload.get("sub") or "")
    if not user_id:
        raise AuthError("UNAUTHORIZED", "Access token không hợp lệ.", 401)
    return get_user_by_id(user_id)
