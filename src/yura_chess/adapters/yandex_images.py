"""Yandex Dialogs image resources: upload once, reuse by position.

The image is optional by construction. Every failure path — no credentials, no
quota, a slow API, a closed budget — returns `None`, and the caller answers with
speech alone. The PNG is uploaded straight from memory; only the resulting
`image_id` is persisted.
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from threading import Lock
from time import monotonic
from urllib.parse import quote

import anyio
from sqlalchemy.orm import Session, sessionmaker

from yura_chess.settings import Settings
from yura_chess.storage.database import database_thread_limiter
from yura_chess.storage.models import BoardImageCacheRow, RequestReplayRow

logger = logging.getLogger(__name__)

UPLOAD_URL_TEMPLATE = "https://dialogs.yandex.net/api/v1/skills/{skill_id}/images"
DELETE_URL_TEMPLATE = f"{UPLOAD_URL_TEMPLATE}/{{image_id}}"
QUOTA_URL = "https://dialogs.yandex.net/api/v1/status"


@dataclass(frozen=True)
class RemoteImage:
    image_id: str
    created_at: datetime


_EVICTING = object()


Uploader = Callable[[bytes], str | None]
QuotaCheck = Callable[[], tuple[int, int] | None]
Deleter = Callable[[str], bool]
RemoteLister = Callable[[], list[RemoteImage] | None]


@dataclass(frozen=True)
class EvictionCandidate:
    position_hash: str
    image_id: str
    last_used_at: datetime


class BoardImageCache:
    """`position_hash -> image_id`, with TTL and LRU bounds."""

    def __init__(self, session: Session, ttl_days: int, max_entries: int) -> None:
        self._session = session
        self._ttl_days = ttl_days
        self._max_entries = max_entries

    def get(self, position_hash: str, now: datetime) -> str | None:
        row = self._session.get(BoardImageCacheRow, position_hash)
        if row is None:
            return None
        row.last_used_at = now
        self._session.flush()
        return row.image_id

    def put(self, position_hash: str, image_id: str, now: datetime) -> None:
        self._session.merge(BoardImageCacheRow(position_hash=position_hash, image_id=image_id, last_used_at=now))
        self._session.flush()

    def count(self) -> int:
        return self._session.query(BoardImageCacheRow).count()

    def eviction_candidates(
        self,
        now: datetime,
        batch_size: int,
        grace_seconds: int,
        emergency: bool,
        excluded_image_ids: frozenset[str] = frozenset(),
    ) -> list[EvictionCandidate]:
        """Return idle LRU rows without forgetting their remote IDs."""
        idle_cutoff = now - timedelta(days=self._ttl_days)
        grace_cutoff = now - timedelta(seconds=grace_seconds)
        eligible = self._session.query(BoardImageCacheRow).filter(BoardImageCacheRow.last_used_at < grace_cutoff)
        if excluded_image_ids:
            eligible = eligible.filter(BoardImageCacheRow.image_id.notin_(excluded_image_ids))
        idle_count = eligible.filter(BoardImageCacheRow.last_used_at < idle_cutoff).count()
        surplus_count = max(0, self.count() - self._max_entries)
        requested = max(idle_count, surplus_count, batch_size if emergency else 0)
        if requested == 0:
            return []
        rows = eligible.order_by(BoardImageCacheRow.last_used_at.asc()).limit(min(batch_size, requested)).all()
        return [
            EvictionCandidate(
                position_hash=row.position_hash,
                image_id=row.image_id,
                last_used_at=row.last_used_at,
            )
            for row in rows
        ]

    def is_current(self, candidate: EvictionCandidate, now: datetime, grace_seconds: int) -> bool:
        row = self._session.get(BoardImageCacheRow, candidate.position_hash)
        return bool(
            row is not None
            and row.image_id == candidate.image_id
            and row.last_used_at == candidate.last_used_at
            and row.last_used_at < now - timedelta(seconds=grace_seconds)
        )

    def forget(self, candidate: EvictionCandidate) -> None:
        row = self._session.get(BoardImageCacheRow, candidate.position_hash)
        if row is not None and row.image_id == candidate.image_id:
            self._session.delete(row)
            self._session.flush()


class YandexImageClient:
    """Thin HTTP client for the Dialogs image API.

    Deliberately stdlib-only and blocking; callers run it off the event loop and
    under the remaining webhook budget.
    """

    def __init__(self, settings: Settings) -> None:
        self._skill_id = settings.yandex_skill_id
        self._token = settings.yandex_oauth_token
        self._timeout = settings.image_upload_timeout_seconds
        self._upload_http_timeout = max(
            settings.image_upload_timeout_seconds, settings.image_upload_http_timeout_seconds
        )

    @property
    def configured(self) -> bool:
        return bool(self._skill_id and self._token is not None and self._token.get_secret_value())

    def upload(self, png: bytes) -> str | None:
        if not self.configured:
            return None
        boundary = uuid.uuid4().hex
        body = _multipart_body(png, boundary)
        request = urllib.request.Request(
            UPLOAD_URL_TEMPLATE.format(skill_id=self._skill_id),
            data=body,
            method="POST",
            headers={
                "Authorization": f"OAuth {self._token.get_secret_value()}" if self._token else "",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self._upload_http_timeout) as response:  # noqa: S310 - fixed https host
                payload = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as error:
            # Quota, auth and network failures are all "no card this turn".
            logger.warning("board image upload failed", extra={"error": type(error).__name__})
            return None
        image_id = payload.get("image", {}).get("id")
        return image_id if isinstance(image_id, str) and image_id else None

    def list_images(self) -> list[RemoteImage] | None:
        """Return every skill-scoped remote image with a parsed UTC timestamp, or `None` on failure."""
        if not self.configured:
            return None
        request = urllib.request.Request(
            UPLOAD_URL_TEMPLATE.format(skill_id=self._skill_id),
            headers={"Authorization": f"OAuth {self._token.get_secret_value()}" if self._token else ""},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._upload_http_timeout) as response:  # noqa: S310 - fixed https host
                payload = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as error:
            logger.warning("board image list failed", extra={"error": type(error).__name__})
            return None
        if not isinstance(payload, dict) or not isinstance(payload.get("images"), list):
            logger.warning("board image list malformed")
            return None
        images_raw = payload["images"]
        total = payload.get("total")
        if total is not None and (isinstance(total, bool) or not isinstance(total, int) or total != len(images_raw)):
            logger.warning("board image list total mismatch")
            return None
        parsed: list[RemoteImage] = []
        seen_ids: set[str] = set()
        for entry in images_raw:
            if not isinstance(entry, dict):
                logger.warning("board image list entry malformed")
                return None
            image_id = entry.get("id")
            created_raw = entry.get("createdAt")
            if (
                not isinstance(image_id, str)
                or not image_id
                or image_id != image_id.strip()
                or image_id in seen_ids
                or not isinstance(created_raw, str)
                or not created_raw
            ):
                logger.warning("board image list entry incomplete or duplicate")
                return None
            try:
                created_at = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
            except ValueError:
                logger.warning("board image list timestamp invalid")
                return None
            if created_at.tzinfo is None:
                logger.warning("board image list timestamp missing timezone")
                return None
            seen_ids.add(image_id)
            parsed.append(RemoteImage(image_id=image_id, created_at=created_at.astimezone(UTC)))
        return parsed

    def quota(self) -> tuple[int, int] | None:
        """`(used_bytes, total_bytes)` for images, or `None` when unavailable."""
        if not self.configured:
            return None
        request = urllib.request.Request(
            QUOTA_URL,
            headers={"Authorization": f"OAuth {self._token.get_secret_value()}" if self._token else ""},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310 - fixed https host
                images = json.loads(response.read())["images"]["quota"]
            return int(images["used"]), int(images["total"])
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError, OSError) as error:
            logger.warning("image quota check failed", extra={"error": type(error).__name__})
            return None

    def delete(self, image_id: str) -> bool:
        """Delete one remote image; a missing image is already clean."""
        if not self.configured:
            return False
        request = urllib.request.Request(
            DELETE_URL_TEMPLATE.format(skill_id=self._skill_id, image_id=quote(image_id, safe="")),
            method="DELETE",
            headers={"Authorization": f"OAuth {self._token.get_secret_value()}" if self._token else ""},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout):  # noqa: S310 - fixed https host
                return True
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return True
            logger.warning("board image delete failed", extra={"error": type(error).__name__, "status": error.code})
            return False
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            logger.warning("board image delete failed", extra={"error": type(error).__name__})
            return False


def _multipart_body(png: bytes, boundary: str) -> bytes:
    return b"".join(
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="board.png"\r\n'.encode(),
            b"Content-Type: image/png\r\n\r\n",
            png,
            f"\r\n--{boundary}--\r\n".encode(),
        )
    )


class BoardImageService:
    """Cache lookup first, upload only if the request can still afford it."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        settings: Settings,
        uploader: Uploader | None = None,
        quota: QuotaCheck | None = None,
        deleter: Deleter | None = None,
        lister: RemoteLister | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings
        client = YandexImageClient(settings)
        self._uploader = uploader or client.upload
        self._quota = quota or client.quota
        self._deleter = deleter or client.delete
        self._lister = lister or client.list_images
        self._quota_blocked = False
        self._upload_lock = Lock()
        self._state_lock = Lock()
        self._evicting_ids: set[str] = set()
        self._evicting_hashes: set[str] = set()
        # Dedicated bounded limiter keeps detached HTTP uploads off both the DB limiter and Stockfish's default pool.
        self._upload_limiter = anyio.CapacityLimiter(2)

    async def image_id_for(self, position_hash: str, render: Callable[[], bytes], budget_seconds: float) -> str | None:
        """Return a usable `image_id`, or `None` if the answer must go without one."""
        if not self._settings.board_image_enabled:
            return None
        now = datetime.now()
        limiter = database_thread_limiter(self._session_factory)
        cached = await anyio.to_thread.run_sync(self._lookup, position_hash, now, limiter=limiter)
        if cached is _EVICTING:
            return None
        if isinstance(cached, str):
            return cached
        if budget_seconds < self._settings.image_upload_timeout_seconds or self._upload_lock.locked():
            # Not enough of the webhook budget left, or another upload already owns the single slot.
            return None
        # Abandon the waiter when the webhook budget closes while letting the single
        # serialized upload thread finish persisting `image_id` to `board_image_cache`.
        wait_budget = min(budget_seconds, self._settings.image_upload_timeout_seconds)
        try:
            async with asyncio.timeout(wait_budget):
                return await anyio.to_thread.run_sync(
                    self._upload_if_allowed,
                    position_hash,
                    render,
                    now,
                    abandon_on_cancel=True,
                    limiter=self._upload_limiter,
                )
        except TimeoutError:
            return None

    def maintain_cache(self) -> list[str]:
        """Delete remote LRU images first, then forget their local mappings.

        The API is the source of truth for what is stored remotely, so a failed
        quota check means the cache is left alone rather than trimmed on a guess.
        """
        quota = self._quota()
        if quota is None:
            return []
        used, total = quota
        was_blocked = self._quota_blocked
        invalid_quota = total <= 0
        self._quota_blocked = self._quota_exhausted(quota)
        now = datetime.now()
        protected_ids = self._protected_ids()
        excluded = self._ordinary_eviction_exclusions(protected_ids)
        # Never trigger emergency destruction of valid local mappings on invalid/zero total quota.
        candidates = self._eviction_candidates(
            now, emergency=self._quota_blocked and not invalid_quota, excluded_image_ids=excluded
        )
        deleted: list[str] = []
        for candidate in candidates:
            if not self._claim_for_eviction(candidate, now, protected_ids):
                continue
            try:
                if not self._deleter(candidate.image_id):
                    continue
                self._forget(candidate)
                deleted.append(candidate.image_id)
            finally:
                self._release_eviction(candidate.image_id, candidate.position_hash)
        if deleted:
            refreshed = self._quota()
            if refreshed is not None:
                used, total = refreshed
                invalid_quota = total <= 0
                self._quota_blocked = self._quota_exhausted(refreshed)
        if self._quota_blocked and (not was_blocked or not deleted):
            with self._session_factory.begin() as session:
                mapped_count = self._cache(session).count()
            reason = "invalid quota" if invalid_quota else "quota"
            logger.warning(
                "board image uploads blocked by %s (used=%d total=%d mapped=%d deleted=%d)",
                reason,
                used,
                total,
                mapped_count,
                len(deleted),
                extra={
                    "used_bytes": used,
                    "total_bytes": total,
                    "mapped_count": mapped_count,
                    "deleted_count": len(deleted),
                },
            )
        return deleted

    def reconcile_remote_orphans(self) -> list[str]:
        """Bounded, opt-in cleanup of untracked remote skill images older than grace.

        Runs only when explicitly enabled for a skill whose `/images` inventory is
        dedicated to generated board PNGs. Protects every locally mapped cache row,
        every retained replay card image ID, every explicit allowlisted static ID,
        and every remote image newer than `board_image_orphan_grace_hours`.
        """
        if not self._settings.board_image_enabled or not self._settings.board_image_reconcile_remote:
            return []
        started = monotonic()
        budget = self._settings.board_image_reconcile_budget_seconds
        remote_images = self._lister()
        if remote_images is None or monotonic() - started >= budget:
            return []
        protected = self._protected_ids()
        cutoff = datetime.now(UTC) - timedelta(hours=self._settings.board_image_orphan_grace_hours)
        initial_refs = self._referenced_image_ids()
        if monotonic() - started >= budget:
            return []
        candidates = sorted(
            (
                img
                for img in remote_images
                if img.created_at < cutoff and img.image_id not in protected and img.image_id not in initial_refs
            ),
            key=lambda img: img.created_at,
        )
        if not candidates:
            return []
        deleted: list[str] = []
        attempted = 0
        for candidate in candidates:
            if attempted >= self._settings.board_image_reconcile_batch_size:
                break
            if monotonic() - started >= budget:
                break
            # Recheck live DB references and claim under _state_lock right before HTTP DELETE.
            if not self._claim_orphan_for_delete(candidate.image_id, protected):
                continue
            try:
                if monotonic() - started >= budget:
                    break
                attempted += 1
                if not self._deleter(candidate.image_id):
                    break
                deleted.append(candidate.image_id)
            finally:
                self._release_eviction(candidate.image_id)
        if deleted:
            refreshed = self._quota()
            if refreshed is not None:
                self._quota_blocked = self._quota_exhausted(refreshed)
            logger.warning(
                "reconciled remote board image orphans (deleted=%d attempted=%d)",
                len(deleted),
                attempted,
                extra={"deleted_count": len(deleted), "attempted_count": attempted},
            )
        return deleted

    def _protected_ids(self) -> frozenset[str]:
        return frozenset(part.strip() for part in self._settings.board_image_protected_ids.split(",") if part.strip())

    def _ordinary_eviction_exclusions(self, protected_ids: frozenset[str]) -> frozenset[str]:
        """IDs that ordinary TTL/LRU eviction must not delete remotely (protected, replay-backed, or multi-mapped)."""
        with self._session_factory.begin() as session:
            replay_ids = self._replay_image_ids(session)
            id_counts: dict[str, int] = {}
            for (image_id,) in session.query(BoardImageCacheRow.image_id).all():
                id_counts[image_id] = id_counts.get(image_id, 0) + 1
            shared_ids = {image_id for image_id, count in id_counts.items() if count > 1}
        return protected_ids | replay_ids | shared_ids

    def _claim_for_eviction(self, candidate: EvictionCandidate, now: datetime, protected_ids: frozenset[str]) -> bool:
        if candidate.image_id in protected_ids:
            return False
        with self._state_lock:
            if candidate.image_id in self._evicting_ids or candidate.position_hash in self._evicting_hashes:
                return False
            with self._session_factory.begin() as session:
                if not self._cache(session).is_current(
                    candidate, now, self._settings.board_image_cleanup_grace_seconds
                ):
                    return False
                other_mapping = (
                    session.query(BoardImageCacheRow.position_hash)
                    .filter(
                        BoardImageCacheRow.image_id == candidate.image_id,
                        BoardImageCacheRow.position_hash != candidate.position_hash,
                    )
                    .first()
                )
                if other_mapping is not None:
                    return False
                if self._is_replay_referenced(session, candidate.image_id):
                    return False
            self._evicting_ids.add(candidate.image_id)
            self._evicting_hashes.add(candidate.position_hash)
            return True

    def _claim_orphan_for_delete(self, image_id: str, protected_ids: frozenset[str]) -> bool:
        if image_id in protected_ids:
            return False
        with self._state_lock:
            if image_id in self._evicting_ids:
                return False
            with self._session_factory.begin() as session:
                mapped = (
                    session.query(BoardImageCacheRow.position_hash)
                    .filter(BoardImageCacheRow.image_id == image_id)
                    .first()
                )
                if mapped is not None or self._is_replay_referenced(session, image_id):
                    return False
            self._evicting_ids.add(image_id)
            return True

    def _release_eviction(self, image_id: str, position_hash: str | None = None) -> None:
        with self._state_lock:
            self._evicting_ids.discard(image_id)
            if position_hash is not None:
                self._evicting_hashes.discard(position_hash)

    def _referenced_image_ids(self) -> set[str]:
        with self._session_factory.begin() as session:
            mapped = {image_id for (image_id,) in session.query(BoardImageCacheRow.image_id).all()}
            return mapped | self._replay_image_ids(session)

    @staticmethod
    def _replay_image_ids(session: Session) -> set[str]:
        payloads = (
            session.query(RequestReplayRow.alice_response_payload)
            .filter(RequestReplayRow.alice_response_payload.like('%"image_id"%'))
            .all()
        )
        return {image_id for (payload,) in payloads if (image_id := _extract_replay_image_id(payload)) is not None}

    @staticmethod
    def _is_replay_referenced(session: Session, image_id: str) -> bool:
        payloads = (
            session.query(RequestReplayRow.alice_response_payload)
            .filter(RequestReplayRow.alice_response_payload.contains(image_id, autoescape=True))
            .all()
        )
        return any(_extract_replay_image_id(payload) == image_id for (payload,) in payloads)

    def _lookup(self, position_hash: str, now: datetime) -> str | object | None:
        with self._state_lock:
            if position_hash in self._evicting_hashes:
                return _EVICTING
            with self._session_factory.begin() as session:
                row = session.get(BoardImageCacheRow, position_hash)
                if row is None:
                    return None
                if row.image_id in self._evicting_ids:
                    return _EVICTING
                row.last_used_at = now
                session.flush()
                return row.image_id

    def _upload(self, render: Callable[[], bytes]) -> str | None:
        return self._uploader(render())

    def _store(self, position_hash: str, image_id: str, now: datetime) -> None:
        with self._state_lock:
            if position_hash in self._evicting_hashes:
                return
            with self._session_factory.begin() as session:
                self._cache(session).put(position_hash, image_id, now)

    def _upload_if_allowed(self, position_hash: str, render: Callable[[], bytes], now: datetime) -> str | None:
        if not self._upload_lock.acquire(blocking=False):
            return None
        try:
            cached = self._lookup(position_hash, now)
            if cached is _EVICTING:
                return None
            if isinstance(cached, str):
                return cached
            if not self._may_upload():
                return None
            image_id = self._upload(render)
            if image_id is None:
                return None
            try:
                self._store(position_hash, image_id, now)
            except Exception as error:  # noqa: BLE001 - never crash detached upload thread or delete on ambiguous commit
                logger.warning(
                    "board image cache persist failed after upload (%s)",
                    type(error).__name__,
                    extra={"error": type(error).__name__},
                )
                return None
            return image_id
        finally:
            self._upload_lock.release()

    def _may_upload(self) -> bool:
        if self._quota_blocked:
            return False
        with self._session_factory.begin() as session:
            hard_limit = self._settings.board_image_cache_limit + self._settings.board_image_cache_burst
            return self._cache(session).count() < hard_limit

    def _eviction_candidates(
        self,
        now: datetime,
        emergency: bool,
        excluded_image_ids: frozenset[str] = frozenset(),
    ) -> list[EvictionCandidate]:
        with self._session_factory.begin() as session:
            return self._cache(session).eviction_candidates(
                now,
                self._settings.board_image_cleanup_batch_size,
                self._settings.board_image_cleanup_grace_seconds,
                emergency,
                excluded_image_ids=excluded_image_ids,
            )

    def _forget(self, candidate: EvictionCandidate) -> None:
        with self._session_factory.begin() as session:
            self._cache(session).forget(candidate)

    def _quota_exhausted(self, quota: tuple[int, int]) -> bool:
        used, total = quota
        return total <= 0 or used / total >= self._settings.board_image_quota_stop_ratio

    def _cache(self, session: Session) -> BoardImageCache:
        return BoardImageCache(session, self._settings.board_image_ttl_days, self._settings.board_image_cache_limit)


def _extract_replay_image_id(payload: str | None) -> str | None:
    if not payload:
        return None
    try:
        data = json.loads(payload)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    response = data.get("response")
    if not isinstance(response, dict):
        return None
    card = response.get("card")
    if not isinstance(card, dict):
        return None
    image_id = card.get("image_id")
    return image_id if isinstance(image_id, str) and image_id else None
