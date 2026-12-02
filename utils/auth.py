"""Simple user management: sign up, login, roles (Admin / Analyst / User) and an activity log.

Passwords are stored as salted PBKDF2 hashes, never as plain text.
Note: on Streamlit Community Cloud the file system resets when the app restarts,
so new accounts and the activity log are kept only until the next restart.
"""
import csv
import hashlib
import json
import os
import secrets
from datetime import datetime

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "app")
USERS_FILE = os.path.join(DATA_DIR, "users.json")
LOG_FILE = os.path.join(DATA_DIR, "activity_log.csv")
ROLES = ["User", "Analyst", "Admin"]
LOG_FIELDS = ["timestamp", "username", "role", "action", "detail", "disease", "confidence", "severity", "age", "gender"]

DEMO_USERS = [
    ("admin", "admin123", "Admin", "Admin User"),
    ("analyst", "analyst123", "Analyst", "Data Analyst"),
    ("demo", "demo123", "User", "Demo Patient"),
]


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000).hex()


def _load() -> dict:
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(USERS_FILE):
        users = {}
        for u, p, r, n in DEMO_USERS:
            salt = secrets.token_hex(8)
            users[u] = {"salt": salt, "hash": _hash(p, salt), "role": r, "name": n,
                        "created": datetime.now().isoformat(timespec="seconds")}
        _save(users)
        return users
    with open(USERS_FILE) as f:
        return json.load(f)


def _save(users: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


def login(username: str, password: str):
    users = _load()
    u = users.get(username.strip().lower())
    if u and secrets.compare_digest(u["hash"], _hash(password, u["salt"])):
        return {"username": username.strip().lower(), "role": u["role"], "name": u["name"]}
    return None


def signup(username: str, password: str, name: str):
    username = username.strip().lower()
    if len(username) < 3 or not username.isalnum():
        return False, "Username must be at least 3 letters or numbers."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    users = _load()
    if username in users:
        return False, "That username is already taken."
    salt = secrets.token_hex(8)
    users[username] = {"salt": salt, "hash": _hash(password, salt), "role": "User", "name": name.strip() or username,
                       "created": datetime.now().isoformat(timespec="seconds")}
    _save(users)
    return True, "Account created. You can log in now."


def list_users():
    return [{"username": k, "name": v["name"], "role": v["role"], "created": v.get("created", "")} for k, v in _load().items()]


def set_role(username: str, role: str) -> None:
    users = _load()
    if username in users and role in ROLES:
        users[username]["role"] = role
        _save(users)


def log_activity(user: dict, action: str, detail: str = "", **extra) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "username": user.get("username", ""),
               "role": user.get("role", ""), "action": action, "detail": detail}
        row.update({k: v for k, v in extra.items() if k in LOG_FIELDS})
        w.writerow(row)


def read_log():
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE) as f:
        return list(csv.DictReader(f))
