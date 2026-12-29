"""Open the existing controller or start it in this console."""

import os
import threading
import time
import webbrowser
from pathlib import Path

import httpx
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8765"


def ready():
    try:
        with httpx.Client(trust_env=False, timeout=1) as client:
            response = client.get(URL + "/openapi.json")
            return (
                response.status_code == 401
                and response.headers.get("www-authenticate")
                == 'Basic realm="KineMetis"'
            )
    except (httpx.HTTPError, KeyError, ValueError, AttributeError):
        return False


def show():
    for _ in range(40):
        if ready():
            webbrowser.open(URL)
            return
        time.sleep(0.25)


if __name__ == "__main__":
    os.chdir(ROOT)
    print(
        "Sign in as operator with the password from DATA_DIR/.operator-token (default .data)."
    )
    if ready():
        webbrowser.open(URL)
    else:
        threading.Thread(target=show, daemon=True).start()
        uvicorn.run(
            "backend.main:app",
            app_dir=str(ROOT),
            host="127.0.0.1",
            port=8765,
            access_log=False,
        )
