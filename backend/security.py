"""Local operator authentication and process-level permissions."""

import base64
import os
import re
import secrets
import stat
from pathlib import Path
from urllib.parse import urlsplit

TOKEN_FILE = ".operator-token"


def read_operator_token(directory: Path) -> str:
    path = directory / TOKEN_FILE
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_size > 128
        or (os.name == "posix" and (info.st_mode & 0o077 or info.st_uid != os.getuid()))
    ):
        raise RuntimeError(
            "Operator token file must be private and owned by the operator"
        )
    token = path.read_bytes().strip()
    if not re.fullmatch(rb"km_[A-Za-z0-9_-]{43}", token):
        raise RuntimeError(
            "Invalid operator token file. Stop the server and rotate the token."
        )
    return token.decode("ascii")


def operator_token(directory: Path) -> str:
    path = directory / TOKEN_FILE
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return read_operator_token(directory)
    else:
        with os.fdopen(fd, "w", encoding="ascii") as f:
            value = "km_" + secrets.token_urlsafe(32)
            f.write(value)
        return value


def authorized(header: str, token: str) -> bool:
    scheme, _, value = header.partition(" ")
    if not token or not value.isascii() or len(value) > 128:
        return False
    if scheme.lower() == "basic":
        expected = base64.b64encode(("operator:" + token).encode()).decode()
    elif scheme.lower() == "bearer":
        expected = token
    else:
        return False
    return secrets.compare_digest(value, expected)


def host_enabled() -> bool:
    return os.getenv("KINEMETIS_ALLOW_HOST") == "1"


def provider_allowed(provider: str, url: str) -> bool:
    if provider == "mock":
        return True
    if provider in ("openai", "deepseek"):
        return not url and os.getenv("KINEMETIS_ALLOW_HOSTED") == "1"
    if provider in ("ollama", "vllm"):
        loopback = not url or urlsplit(url).hostname in ("127.0.0.1", "localhost")
        if not loopback:
            return False
        if url and os.getenv(provider.upper() + "_API_KEY"):
            trusted = os.getenv("KINEMETIS_" + provider.upper() + "_URL", "").strip()
            return bool(trusted) and url.rstrip("/") == trusted.rstrip("/")
        return True
    # A compatible key is bound to exactly one operator-selected endpoint.
    trusted = os.getenv("KINEMETIS_COMPATIBLE_URL", "").strip().rstrip("/")
    return provider == "compatible" and bool(trusted) and url.rstrip("/") == trusted
