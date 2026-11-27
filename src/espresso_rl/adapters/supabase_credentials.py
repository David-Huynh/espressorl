from __future__ import annotations

import hmac
import json
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Callable
from urllib import error, request

from espresso_rl.domain.community import CommunityUploadCredentials
from espresso_rl.domain.ed25519 import (
    DEFAULT_REGISTRATION_POW_BITS,
    generate_keypair,
    sign as ed25519_sign,
    solve_registration_pow,
)


@dataclass(frozen=True)
class SupabaseCredentialRegistrarConfig:
    registration_url: str
    timeout_s: float = 10.0
    auth_scheme: str = "ed25519"
    pow_difficulty_bits: int = DEFAULT_REGISTRATION_POW_BITS


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: str


HttpTransport = Callable[[request.Request, float], HttpResponse]


class SupabaseCredentialRegistrar:
    def __init__(
        self,
        config: SupabaseCredentialRegistrarConfig,
        transport: HttpTransport | None = None,
        clock: Callable[[], int] = lambda: int(time.time()),
    ) -> None:
        if not config.registration_url:
            raise ValueError("registration_url is required")
        self._config = config
        self._transport = transport or _default_transport
        self._clock = clock

    def register_install(self) -> CommunityUploadCredentials:
        if self._config.auth_scheme == "ed25519":
            seed, pub = generate_keypair()
            pub_hex = pub.hex()
            now = int(self._clock())
            nonce = solve_registration_pow(
                public_key_hex=pub_hex,
                timestamp=now,
                difficulty_bits=self._config.pow_difficulty_bits,
            )
            payload = {
                "action": "register",
                "auth_scheme": "ed25519",
                "ed25519_public_key": pub_hex,
                "pow_timestamp": now,
                "pow_nonce": nonce,
            }
            return self._request_credentials(payload, local_ed25519=(seed.hex(), pub_hex))
        return self._request_credentials({"action": "register"})

    def rotate_credentials(self, current: CommunityUploadCredentials) -> CommunityUploadCredentials:
        if current.is_ed25519 or self._config.auth_scheme == "ed25519":
            seed, pub = generate_keypair()
            pub_hex = pub.hex()
            payload = {
                "action": "rotate",
                "auth_scheme": "ed25519",
                "ed25519_public_key": pub_hex,
            }
            return self._request_credentials(payload, current=current, local_ed25519=(seed.hex(), pub_hex))
        return self._request_credentials({"action": "rotate"}, current=current)

    def revoke_credentials(self, current: CommunityUploadCredentials) -> None:
        self._request_json({"action": "revoke"}, current=current)

    def _request_credentials(
        self,
        payload: dict,
        current: CommunityUploadCredentials | None = None,
        *,
        local_ed25519: tuple[str, str] | None = None,
    ) -> CommunityUploadCredentials:
        data = self._request_json(payload, current=current)
        server_scheme = str(data.get("auth_scheme") or "").strip().lower()
        upload_secret = str(data.get("upload_secret") or "")
        if local_ed25519 is not None and (server_scheme == "ed25519" or not upload_secret):
            seed_hex, pub_hex = local_ed25519
            return CommunityUploadCredentials(
                install_id=str(data.get("install_id") or ""),
                upload_token_id=str(data.get("upload_token_id") or ""),
                auth_scheme="ed25519",
                ed25519_public_key=str(data.get("ed25519_public_key") or pub_hex),
                ed25519_private_seed=seed_hex,
            )
        return CommunityUploadCredentials(
            install_id=str(data.get("install_id") or ""),
            upload_token_id=str(data.get("upload_token_id") or ""),
            upload_secret=upload_secret,
            auth_scheme="hmac",
        )

    def _request_json(
        self,
        payload: dict,
        current: CommunityUploadCredentials | None = None,
    ) -> dict:
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True)
        headers = {
            "Content-Type": "application/json",
        }
        if current is not None:
            timestamp = str(int(self._clock()))
            if current.is_ed25519:
                sig = ed25519_sign(
                    bytes.fromhex(current.ed25519_private_seed),
                    f"{timestamp}.{body}".encode("utf-8"),
                ).hex()
                headers.update(
                    {
                        "X-EspressoRL-Install-ID": current.install_id,
                        "X-EspressoRL-Token-ID": current.upload_token_id,
                        "X-EspressoRL-Timestamp": timestamp,
                        "X-EspressoRL-Auth-Scheme": "ed25519",
                        "X-EspressoRL-Signature": sig,
                    }
                )
            else:
                headers.update(
                    {
                        "X-EspressoRL-Install-ID": current.install_id,
                        "X-EspressoRL-Token-ID": current.upload_token_id,
                        "X-EspressoRL-Timestamp": timestamp,
                        "X-EspressoRL-Auth-Scheme": "hmac",
                        "X-EspressoRL-Signature": _signature(current.upload_secret, timestamp, body),
                    }
                )
        req = request.Request(
            self._config.registration_url,
            data=body.encode("utf-8"),
            headers=headers,
            method="POST",
        )
        response = self._transport(req, self._config.timeout_s)
        if response.status >= 400:
            raise RuntimeError(f"supabase credential request failed with HTTP {response.status}: {response.body[:500]}")
        if not response.body:
            return {}
        return json.loads(response.body)


class JsonCommunityCredentialStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> CommunityUploadCredentials | None:
        if not self._path.exists():
            return None
        try:
            payload = json.loads(self._path.read_text())
            scheme = str(payload.get("auth_scheme") or ("ed25519" if payload.get("ed25519_private_seed") else "hmac"))
            return CommunityUploadCredentials(
                install_id=str(payload.get("install_id") or ""),
                upload_token_id=str(payload.get("upload_token_id") or ""),
                upload_secret=str(payload.get("upload_secret") or ""),
                auth_scheme=scheme,
                ed25519_public_key=str(payload.get("ed25519_public_key") or ""),
                ed25519_private_seed=str(payload.get("ed25519_private_seed") or ""),
            )
        except Exception:
            return None

    def save(self, credentials: CommunityUploadCredentials) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        record: dict[str, str] = {
            "auth_scheme": credentials.auth_scheme,
            "install_id": credentials.install_id,
            "upload_token_id": credentials.upload_token_id,
        }
        if credentials.is_ed25519:
            record["ed25519_public_key"] = credentials.ed25519_public_key
            record["ed25519_private_seed"] = credentials.ed25519_private_seed
        else:
            record["upload_secret"] = credentials.upload_secret
        self._path.write_text(json.dumps(record, indent=2, sort_keys=True))
        self._path.chmod(0o600)

    def clear(self) -> None:
        try:
            self._path.unlink()
        except FileNotFoundError:
            return


def _default_transport(req: request.Request, timeout_s: float) -> HttpResponse:
    try:
        with request.urlopen(req, timeout=timeout_s) as response:
            return HttpResponse(
                status=response.status,
                body=response.read().decode("utf-8"),
            )
    except error.HTTPError as exc:
        return HttpResponse(
            status=exc.code,
            body=exc.read().decode("utf-8"),
        )


def _signature(secret: str, timestamp: str, payload_json: str) -> str:
    message = f"{timestamp}.{payload_json}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), message, sha256).hexdigest()
