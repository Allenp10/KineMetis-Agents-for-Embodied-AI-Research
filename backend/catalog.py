"""Operator-only model discovery. Keys supplied here live for this controller session."""

import re
from typing import Literal

import httpx
from fastapi import HTTPException
from pydantic import SecretStr

from .messages import Strict
from .remote import BASE, credential
from .security import provider_allowed
from .store import clean

Hosted = Literal["openai", "deepseek"]


class Lookup(Strict):
    key: SecretStr | None = None


async def discover(e, provider: Hosted, body: Lookup):
    if not provider_allowed(provider, ""):
        raise HTTPException(403, "Hosted providers are disabled on this server.")
    key = body.key.get_secret_value().strip() if body.key else credential(e, provider)
    if not key or not re.fullmatch(r"[!-~]{8,1024}", key):
        raise HTTPException(400, "Enter a valid provider key.")
    models = set()
    try:
        async with httpx.AsyncClient(
            trust_env=False, timeout=10, follow_redirects=False
        ) as client:
            params = {}
            for _ in range(10):
                response = await client.get(
                    BASE[provider] + "/models",
                    params=params,
                    headers={"Authorization": "Bearer " + key},
                )
                response.raise_for_status()
                page = response.json()
                for entry in page["data"]:
                    name = entry.get("id")
                    if (
                        isinstance(name, str)
                        and re.fullmatch(r"[a-zA-Z0-9][\w.:/-]{0,199}", name)
                        and key not in name
                        and clean(name) == name
                    ):
                        models.add(name)
                if provider != "openai" or not page.get("has_more"):
                    break
                params = {"after": page["last_id"]}
            else:
                raise ValueError
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
        raise HTTPException(
            502,
            "Model lookup failed. Check the key, account permissions and connection.",
        ) from None
    if not models:
        raise HTTPException(422, "No model IDs returned for this account.")
    if body.key:
        if e.jobs or e.experiments.jobs:
            raise HTTPException(
                409, "Wait for active work to finish before replacing a key."
            )
        e.keys[provider] = SecretStr(key)
    return {"models": sorted(models), "session": provider in e.keys}
