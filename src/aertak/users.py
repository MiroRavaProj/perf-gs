"""Who may use the web pages: password hashes, sessions and access keys."""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time

from aertak import config

SESSION_S = 7 * 24 * 3600
TRIES, TRY_S = 8, 900.0
N, R, P = 2 ** 15, 8, 1
ADMIN = "admin"
PERMISSIONS = {
    "download": "Download files",
    "upload": "Create projects and add photos",
    "run": "Start and stop processing",
    "edit": "Rename and star",
    "share": "Make share links",
    "delete": "Delete projects, models and photos",
    ADMIN: "Administrator: everything, and manages users and access keys",
}
_NAME = re.compile(r"[a-z0-9][a-z0-9._@-]{0,59}")


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=N, r=R, p=P, maxmem=128 * 1024 * 1024)


class Users:
    def __init__(self) -> None:
        self._file = config.HOME / "users.json"
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[str, float]] = {}
        self._failed: dict[str, list[float]] = {}
        self.data = config.read_json(self._file) or {"users": {}, "keys": {}}

    def _save(self) -> None:
        config.write_json(self._file, self.data)

    @property
    def any(self) -> bool:
        return bool(self.data["users"])

    def set_password(self, name: str, password: str) -> None:
        """Give a user this password; a user that does not exist yet is made an administrator."""
        name = name.strip().lower()
        with self._lock:
            known = name in self.data["users"]
        if known:
            self.change(name, password)
        else:
            self.add(name, password, [ADMIN], None)

    @staticmethod
    def _hashed(password: str) -> dict:
        if len(password) < 10:
            raise ValueError("the password needs at least 10 characters")
        salt = secrets.token_bytes(16)
        return {"salt": salt.hex(), "hash": _hash(password, salt).hex()}

    @staticmethod
    def _checked(permissions: list[str]) -> list[str]:
        unknown = set(permissions) - set(PERMISSIONS)
        if unknown:
            raise ValueError(f"unknown permission {sorted(unknown)[0]}")
        return [p for p in PERMISSIONS if p in permissions]

    def add(self, name: str, password: str, permissions: list[str], projects: list[str] | None) -> None:
        """A new user; ``projects`` are the ids of those they may see, None for all."""
        name = name.strip().lower()
        if not _NAME.fullmatch(name):
            raise ValueError("a user name is made of letters, digits, dots, dashes, underscores and @")
        user = {**self._hashed(password), "permissions": self._checked(permissions), "projects": projects,
                "created": time.time()}
        with self._lock:
            if name in self.data["users"]:
                raise ValueError(f"there is already a user called {name}")
            self.data["users"][name] = user
            self._save()

    def change(self, name: str, password: str | None = None, permissions: list[str] | None = None,
               **projects) -> None:
        """Change what is given; ``projects=None`` means all of them."""
        new = self._hashed(password) if password is not None else {}
        if permissions is not None:
            new["permissions"] = self._checked(permissions)
        if projects:
            new["projects"] = projects["projects"]
        with self._lock:
            user = self._user(name)
            if permissions is not None and ADMIN not in permissions:
                self._keep_an_admin(name)
            user.update(new)
            if password is not None:
                self._end_sessions(name)
            self._save()

    def remove(self, name: str) -> None:
        with self._lock:
            self._user(name)
            self._keep_an_admin(name)
            del self.data["users"][name]
            self._end_sessions(name)
            self._save()

    def let_see(self, name: str, project: str) -> None:
        """Add a project to those a user may see."""
        with self._lock:
            user = self.data["users"].get(name)
            if user and user.get("projects") is not None and project not in user["projects"]:
                user["projects"] = [*user["projects"], project]
                self._save()

    def _user(self, name: str) -> dict:
        if name not in self.data["users"]:
            raise ValueError(f"there is no user called {name}")
        return self.data["users"][name]

    def _keep_an_admin(self, without: str) -> None:
        if not any(ADMIN in u.get("permissions", [ADMIN]) for n, u in self.data["users"].items() if n != without):
            raise ValueError("there must be at least one administrator")

    def _end_sessions(self, name: str) -> None:
        self._sessions = {t: s for t, s in self._sessions.items() if s[0] != name}

    def all(self) -> list[dict]:
        with self._lock:
            return [{"name": n, "permissions": u.get("permissions", [ADMIN]), "projects": u.get("projects")}
                    for n, u in sorted(self.data["users"].items())]

    def rights(self, name: str) -> dict:
        """What a user may do, and the projects they may see (None for all)."""
        user = self.data["users"].get(name)
        if user is None:
            return {"permissions": [], "projects": []}
        given = user.get("permissions", [ADMIN])
        if ADMIN in given:
            return {"permissions": list(PERMISSIONS), "projects": None}
        return {"permissions": given, "projects": user.get("projects")}

    def login(self, name: str, password: str, where: str) -> str | None:
        """A session, or None; ValueError when there were too many wrong tries."""
        now, name = time.time(), name.strip().lower()
        with self._lock:
            recent = [t for t in self._failed.get(where, []) if now - t < TRY_S]
            if len(recent) >= TRIES:
                raise ValueError("too many wrong passwords; try again in 15 minutes")
            self._failed[where] = [*recent, now]
            user = self.data["users"].get(name)
        salt = bytes.fromhex(user["salt"]) if user else b"\0" * 16
        right = hmac.compare_digest(_hash(password, salt), bytes.fromhex(user["hash"]) if user else b"")
        if not right:
            return None
        token = secrets.token_urlsafe(32)
        with self._lock:
            if self.data["users"].get(name) is not user:
                return None
            self._failed.pop(where, None)
            self._sessions = {t: s for t, s in self._sessions.items() if s[1] > now}
            self._sessions[token] = (name, now + SESSION_S)
        return token

    def logout(self, token: str) -> None:
        self._sessions.pop(token, None)

    def of_session(self, token: str | None) -> str | None:
        user, until = self._sessions.get(token or "", ("", 0.0))
        return user if until > time.time() and user in self.data["users"] else None

    def new_key(self, title: str) -> str:
        key = "ak_" + secrets.token_urlsafe(32)
        with self._lock:
            self.data["keys"][hashlib.sha256(key.encode()).hexdigest()] = {
                "title": title.strip()[:60] or "key", "created": time.time()}
            self._save()
        return key

    def keys(self) -> list[dict]:
        return [{"id": k[:12], **v} for k, v in self.data["keys"].items()]

    def remove_key(self, key_id: str) -> None:
        with self._lock:
            self.data["keys"] = {k: v for k, v in self.data["keys"].items()
                                 if not (len(key_id) >= 12 and k.startswith(key_id))}
            self._save()

    def of_key(self, key: str | None) -> str | None:
        found = self.data["keys"].get(hashlib.sha256((key or "").encode()).hexdigest())
        return f"key: {found['title']}" if found else None
