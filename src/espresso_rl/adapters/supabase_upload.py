from __future__ import annotations

import hmac
import json
import logging
import time
from dataclasses import dataclass
from hashlib import sha256
from typing import Callable
from urllib import error, request

from espresso_rl.domain.ed25519 import sign as ed25519_sign
from espresso_rl.domain.models import UploadQueueItem, UploadQueueStatus
from espresso_rl.application.upload_validation import MAX_UPLOAD_PAYLOAD_BYTES, validate_upload_envelope
from espresso_rl.ports.repositories import UploadQueueRepository

logger = logging.getLogger(__name__)


class UploadRejected(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class UploadCredentialRejected(Exception):
    """Upload credentials are invalid or revoked; local records must be retained."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class UploadRateLimited(Exception):
    """Server backpressure (HTTP 429). Retry after ``retry_after`` seconds."""

    def __init__(self, retry_after: int | None, message: str = "rate limited") -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(frozen=True)
class SignedUploadConfig:
    ingest_url: str
    install_id: str
    upload_secret: str = ""
    upload_token_id: str = ""
    auth_scheme: str = "hmac"
    ed25519_private_seed: str = ""
    ed25519_public_key: str = ""
    timeout_s: float = 10.0
    max_payload_bytes: int = MAX_UPLOAD_PAYLOAD_BYTES


class SignedSupabaseUploadClient:
    """
    Adapter for a Supabase Edge Function or compatible ingestion endpoint.

    The core only writes upload queue items. This adapter signs each queued
    payload with an install-local Ed25519 key (preferred) or legacy HMAC secret
    and posts it to the configured endpoint.
    """

    def __init__(self, config: SignedUploadConfig) -> None:
        if not config.ingest_url:
            raise ValueError("ingest_url is required")
        scheme = (config.auth_scheme or "hmac").strip().lower()
        if scheme == "ed25519":
            if len(config.ed25519_private_seed) != 64:
                raise ValueError("ed25519_private_seed is required for ed25519 auth_scheme")
        elif not config.upload_secret:
            raise ValueError("upload_secret is required")
        self._config = config

    def upload(self, item: UploadQueueItem) -> None:
        validation = validate_upload_envelope(
            item.payload_json,
            item.payload_hash,
            expected_install_id=self._config.install_id,
            max_payload_bytes=self._config.max_payload_bytes,
        )
        if not validation.ok:
            status = 413 if "payload too large" in validation.errors else 422
            raise UploadRejected(status, "local envelope failed: " + "; ".join(validation.errors[:3]))

        body = item.payload_json.encode("utf-8")
        timestamp = str(int(time.time()))
        scheme = (self._config.auth_scheme or "hmac").strip().lower()
        signature = self._signature(timestamp, item.payload_json)
        headers = {
            "Content-Type": "application/json",
            "X-EspressoRL-Install-ID": self._config.install_id,
            "X-EspressoRL-Timestamp": timestamp,
            "X-EspressoRL-Auth-Scheme": scheme,
            "X-EspressoRL-Signature": signature,
            "X-EspressoRL-Payload-Hash": item.payload_hash,
            "X-EspressoRL-Upload-ID": item.upload_id,
        }
        if self._config.upload_token_id:
            headers["X-EspressoRL-Token-ID"] = self._config.upload_token_id

        req = request.Request(
            self._config.ingest_url,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self._config.timeout_s) as response:
                if response.status >= 400:
                    if response.status in (401, 403):
                        raise UploadCredentialRejected(response.status, response.reason)
                    raise UploadRejected(response.status, response.reason)
        except error.HTTPError as exc:
            message = _read_error_message(exc)
            if exc.code == 429:
                raise UploadRateLimited(_retry_after_seconds(exc), message) from exc
            if exc.code in (401, 403):
                raise UploadCredentialRejected(exc.code, message) from exc
            if 400 <= exc.code < 500:
                raise UploadRejected(exc.code, message) from exc
            raise RuntimeError(f"upload failed with HTTP {exc.code}: {message}") from exc

    def _signature(self, timestamp: str, payload_json: str) -> str:
        message = f"{timestamp}.{payload_json}".encode("utf-8")
        if (self._config.auth_scheme or "hmac").strip().lower() == "ed25519":
            return ed25519_sign(bytes.fromhex(self._config.ed25519_private_seed), message).hex()
        return hmac.new(
            self._config.upload_secret.encode("utf-8"),
            message,
            sha256,
        ).hexdigest()


class UploadQueueWorker:
    def __init__(
        self,
        queue: UploadQueueRepository,
        client: SignedSupabaseUploadClient,
        clock: Callable[[], int] = lambda: int(time.time()),
        on_queue_changed: Callable[[], None] | None = None,
    ) -> None:
        self._queue = queue
        self._client = client
        self._clock = clock
        self._on_queue_changed = on_queue_changed

    def run_once(self, limit: int = 25) -> int:
        now = int(self._clock())
        uploaded = 0
        attempted = False
        for item in self._queue.list_ready(now=now, limit=limit):
            attempted = True
            try:
                validation = validate_upload_envelope(item.payload_json, item.payload_hash)
                if not validation.ok:
                    raise UploadRejected(422, "local preflight failed: " + "; ".join(validation.errors[:3]))
                self._queue.update_status(
                    item.upload_id,
                    UploadQueueStatus.UPLOADING,
                    now=now,
                )
                self._client.upload(item)
                self._queue.update_status(
                    item.upload_id,
                    UploadQueueStatus.UPLOADED,
                    now=int(self._clock()),
                )
                uploaded += 1
            except UploadCredentialRejected as exc:
                rejected_at = int(self._clock())
                self._queue.update_status(
                    item.upload_id,
                    UploadQueueStatus.REJECTED,
                    now=rejected_at,
                    error_message=f"upload credential rejected: HTTP {exc.status}: {exc}",
                )
                self._queue.purge_rejected_artifacts(
                    now=rejected_at,
                    limit=1,
                    local_record_id=item.local_record_id,
                    delete_linked_records=False,
                )
                logger.warning(
                    "Upload credential rejected for %s; discarded queued upload snapshot and retained local record",
                    item.upload_id,
                )
            except UploadRejected as exc:
                rejected_at = int(self._clock())
                self._queue.update_status(
                    item.upload_id,
                    UploadQueueStatus.REJECTED,
                    now=rejected_at,
                    error_message=f"HTTP {exc.status}: {exc}",
                )
                self._queue.purge_rejected_artifacts(
                    now=rejected_at,
                    limit=1,
                    local_record_id=item.local_record_id,
                    delete_linked_records=False,
                )
                logger.warning(
                    "Upload rejected for %s: HTTP %d %s; discarded queued upload snapshot and retained local record",
                    item.upload_id,
                    exc.status,
                    exc,
                )
            except UploadRateLimited as exc:
                # Backpressure, not a failure: defer until the bucket resets and do
                # not charge an attempt, so rate limiting can never dead-letter.
                now = int(self._clock())
                delay = exc.retry_after if exc.retry_after is not None else _seconds_until_utc_day_reset(now)
                retry_at = now + max(delay, 60)
                self._queue.update_status(
                    item.upload_id,
                    UploadQueueStatus.PENDING,
                    now=now,
                    error_message=f"rate limited; retry at {retry_at}",
                    next_retry_at=retry_at,
                )
                logger.info("Upload %s rate limited; deferring to %s", item.upload_id, retry_at)
            except Exception as exc:
                now = int(self._clock())
                attempts = item.attempt_count + 1
                retry_at = now + _retry_delay_s(attempts)
                self._queue.update_status(
                    item.upload_id,
                    UploadQueueStatus.FAILED,
                    now=now,
                    error_message=str(exc),
                    next_retry_at=retry_at,
                )
                logger.warning("Upload failed for %s; retry at %s", item.upload_id, retry_at)
        if attempted and self._on_queue_changed is not None:
            try:
                self._on_queue_changed()
            except Exception:
                logger.exception("Upload queue status callback failed")
        return uploaded


def _retry_delay_s(attempt_count: int) -> int:
    return min(3600, 60 * (2 ** min(attempt_count, 5)))


def _seconds_until_utc_day_reset(now: int) -> int:
    # Seconds remaining until the next UTC midnight, when daily rate buckets reset.
    return 86_400 - (now % 86_400)


def _retry_after_seconds(exc: error.HTTPError) -> int | None:
    raw = exc.headers.get("Retry-After") if exc.headers else None
    if not raw:
        return None
    try:
        return max(0, int(str(raw).strip()))
    except (TypeError, ValueError):
        return None


def _read_error_message(exc: error.HTTPError) -> str:
    try:
        payload = exc.read().decode("utf-8")
        parsed = json.loads(payload)
        if isinstance(parsed, dict) and "error" in parsed:
            return str(parsed["error"])
        return payload[:500]
    except Exception:
        return exc.reason
