"""The screen card is an extra, never a dependency.

Two properties are load-bearing here: the renderer writes nothing to disk, and
every failure of the image path still leaves a complete voice answer.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from io import BytesIO, StringIO
from pathlib import Path
from threading import Event
from urllib.error import HTTPError, URLError
from urllib.request import Request

import anyio
import chess
import chess.pgn
import pytest
from PIL import Image, ImageDraw
from sqlalchemy.orm import Session, sessionmaker

from yura_chess.adapters.alice.models import (
    CARD_DESCRIPTION_LIMIT,
    CARD_ITEMS_LIMIT,
    AliceRequest,
    AliceResponse,
    BigImageCard,
    ItemsListCard,
    ResponseBody,
)
from yura_chess.adapters.alice.webhook import _attach_card, _card_for
from yura_chess.adapters.yandex_images import (
    BoardImageCache,
    BoardImageService,
    EvictionCandidate,
    RemoteImage,
    YandexImageClient,
)
from yura_chess.application.conversation import ConversationReply, ConversationState
from yura_chess.domain.game import GameStatus, PlayerColor
from yura_chess.domain.preferences import BoardOrientation, PlayerPreferences
from yura_chess.domain.results import TurnResult, TurnStatus
from yura_chess.presentation.board_image import BOARD_PIXELS, CARD_HEIGHT, CARD_WIDTH, position_hash, render_png
from yura_chess.presentation.help_speech import SECTIONS
from yura_chess.presentation.response_composer import (
    BoardCard,
    TextCard,
    compose_board_card,
    compose_help_card,
    compose_pgn_card,
    compose_position_card,
    compose_turn,
)
from yura_chess.settings import Settings
from yura_chess.storage.models import BoardImageCacheRow, RequestReplayRow

MATE_FEN = "6k1/5ppp/8/8/8/8/8/R6K w - - 0 1"


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "environment": "test",
        "database_url": "mysql+pymysql://user:pass@127.0.0.1:13306/unused?charset=utf8mb4",
        "identity_salt": "test-identity-salt",
        "image_upload_timeout_seconds": 1.0,
    }
    return Settings(**(base | overrides))  # type: ignore[arg-type]


def _result(**overrides: object) -> TurnResult:
    defaults: dict[str, object] = {
        "status": TurnStatus.OK,
        "game_id": "11111111-1111-1111-1111-111111111111",
        "revision": 3,
        "fen": chess.STARTING_FEN,
        "moves": ("e2e4", "e7e5"),
        "player_color": PlayerColor.WHITE,
        "game_status": GameStatus.ACTIVE,
        "engine_move": "e7e5",
    }
    return TurnResult(**(defaults | overrides))  # type: ignore[arg-type]


class TestRendering:
    def test_renders_a_png_of_the_expected_size(self) -> None:
        png = render_png(chess.Board(), PlayerColor.WHITE, "e2e4")

        image = Image.open(BytesIO(png))
        assert image.format == "PNG"
        assert image.size == (CARD_WIDTH, CARD_HEIGHT)
        assert image.mode == "P"
        assert len(png) < 25_000

    def test_full_board_fits_inside_the_yandex_card_safe_area(self) -> None:
        horizontal_margin = (CARD_WIDTH - BOARD_PIXELS) // 2
        vertical_margin = (CARD_HEIGHT - BOARD_PIXELS) // 2
        yandex_card_ratio = 552 / 245
        cropped_height = CARD_WIDTH / yandex_card_ratio
        vertical_crop = (CARD_HEIGHT - cropped_height) / 2

        assert horizontal_margin > 0
        assert vertical_margin > vertical_crop
        assert CARD_HEIGHT - BOARD_PIXELS <= 12

    def test_uses_chess_piece_symbols_instead_of_letters(self, monkeypatch: pytest.MonkeyPatch) -> None:
        drawn: list[str] = []
        original_text = ImageDraw.ImageDraw.text

        def record_text(self: ImageDraw.ImageDraw, xy: object, text: str, *args: object, **kwargs: object) -> None:
            drawn.append(text)
            original_text(self, xy, text, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(ImageDraw.ImageDraw, "text", record_text)

        render_png(chess.Board(), PlayerColor.WHITE)

        assert set("♙♘♗♖♕♔♟♞♝♜♛♚").issubset(drawn)

    def test_writes_nothing_to_disk(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        before = set(tmp_path.rglob("*"))

        render_png(chess.Board(), PlayerColor.BLACK, "e2e4")

        assert set(tmp_path.rglob("*")) == before

    def test_orientation_flips_the_board(self) -> None:
        board = chess.Board()

        assert render_png(board, PlayerColor.WHITE) != render_png(board, PlayerColor.BLACK)

    def test_last_move_highlight_changes_the_picture(self) -> None:
        board = chess.Board()

        assert render_png(board, PlayerColor.WHITE, "e2e4") != render_png(board, PlayerColor.WHITE, "d2d4")

    def test_malformed_last_move_still_renders(self) -> None:
        assert render_png(chess.Board(), PlayerColor.WHITE, "not-a-move")


class TestPositionHash:
    def test_is_stable_for_the_same_inputs(self) -> None:
        board = chess.Board()

        assert position_hash(board, PlayerColor.WHITE, "e2e4") == position_hash(board, PlayerColor.WHITE, "e2e4")

    @pytest.mark.parametrize(
        ("orientation", "last_move"),
        [(PlayerColor.BLACK, "e2e4"), (PlayerColor.WHITE, "d2d4"), (PlayerColor.WHITE, None)],
    )
    def test_covers_every_input_that_changes_pixels(self, orientation: PlayerColor, last_move: str | None) -> None:
        board = chess.Board()
        baseline = position_hash(board, PlayerColor.WHITE, "e2e4")

        assert position_hash(board, orientation, last_move) != baseline

    def test_ignores_state_that_does_not_change_pixels(self) -> None:
        """Move counters differ, placement does not: the same picture, the same key."""
        first = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
        second = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 9 40")

        assert position_hash(first, PlayerColor.WHITE, None) == position_hash(second, PlayerColor.WHITE, None)


class TestCardComposition:
    def test_no_card_without_a_screen(self) -> None:
        assert compose_board_card(_result(), has_screen=False) is None

    def test_card_for_a_screen_capable_request(self) -> None:
        card = compose_board_card(_result(), has_screen=True)

        assert card is not None
        assert card.position_hash == position_hash(chess.Board(), PlayerColor.WHITE, "e7e5")
        assert Image.open(BytesIO(card.render())).format == "PNG"

    def test_card_is_drawn_from_the_stored_orientation(self) -> None:
        card = compose_board_card(_result(), has_screen=True, orientation=PlayerColor.BLACK)
        own_side = compose_board_card(_result(), has_screen=True)

        assert card is not None and own_side is not None
        assert card.position_hash == position_hash(chess.Board(), PlayerColor.BLACK, "e7e5")
        assert card.position_hash != own_side.position_hash
        assert card.title == own_side.title

    def test_card_for_dispatch_also_withholds_the_board_card_without_a_screen(self) -> None:
        result = _result(fen=MATE_FEN, engine_move="a1a8")
        reply = ConversationReply(compose_turn(result), ConversationState(), result)

        assert _card_for(reply, has_screen=True) is not None
        assert _card_for(reply, has_screen=False) is None

    def test_screen_interface_is_read_from_meta(self) -> None:
        base = {"session": {"message_id": 1, "session_id": "s", "skill_id": "k"}, "version": "1.0"}

        assert AliceRequest.model_validate(base | {"meta": {"interfaces": {"screen": {}}}}).has_screen
        assert not AliceRequest.model_validate(base | {"meta": {"interfaces": {}}}).has_screen


class _FakeSessionFactory:
    """Enough of `sessionmaker` for the service to be exercised without MariaDB."""

    def __init__(self, store: dict[str, BoardImageCacheRow]) -> None:
        self.store = store

    def begin(self) -> _FakeSessionContext:
        return _FakeSessionContext(self.store)


class _FakeSessionContext:
    def __init__(self, store: dict[str, BoardImageCacheRow]) -> None:
        self._store = store

    def __enter__(self) -> _FakeSession:
        return _FakeSession(self._store)

    def __exit__(self, *args: object) -> None:
        return None


class _FakeSession:
    def __init__(self, store: dict[str, BoardImageCacheRow]) -> None:
        self._store = store

    def get(self, _model: type[BoardImageCacheRow], key: str) -> BoardImageCacheRow | None:
        return self._store.get(key)

    def merge(self, row: BoardImageCacheRow) -> BoardImageCacheRow:
        row.created_at = row.created_at or datetime.now()
        self._store[row.position_hash] = row
        return row

    def delete(self, row: BoardImageCacheRow) -> None:
        self._store.pop(row.position_hash, None)

    def query(self, _model: type[BoardImageCacheRow]) -> _FakeQuery:
        return _FakeQuery(self._store)

    def flush(self) -> None:
        return None


class _FakeQuery:
    def __init__(self, store: dict[str, BoardImageCacheRow]) -> None:
        self._store = store

    def count(self) -> int:
        return len(self._store)


@pytest.mark.anyio
class TestBoardImageService:
    async def test_uploads_once_and_reuses_the_cached_id(self) -> None:
        uploads: list[bytes] = []
        service = BoardImageService(
            _FakeSessionFactory({}),  # type: ignore[arg-type]
            _settings(),
            uploader=lambda png: uploads.append(png) or "img-1",  # type: ignore[func-returns-value]
        )

        first = await service.image_id_for("hash-1", lambda: b"png", budget_seconds=3.0)
        second = await service.image_id_for("hash-1", lambda: b"png", budget_seconds=3.0)

        assert (first, second) == ("img-1", "img-1")
        assert len(uploads) == 1

    async def test_failed_upload_returns_no_image(self) -> None:
        service = BoardImageService(_FakeSessionFactory({}), _settings(), uploader=lambda png: None)  # type: ignore[arg-type]

        assert await service.image_id_for("hash-1", lambda: b"png", budget_seconds=3.0) is None

    async def test_concurrent_cache_misses_do_not_create_duplicate_remote_images(self) -> None:
        started = Event()
        release = Event()
        uploads = 0

        def uploader(png: bytes) -> str:
            nonlocal uploads
            uploads += 1
            if uploads == 1:
                started.set()
                release.wait(timeout=2)
            return f"img-{uploads}"

        service = BoardImageService(_FakeSessionFactory({}), _settings(), uploader=uploader)  # type: ignore[arg-type]
        first = asyncio.create_task(service.image_id_for("hash-1", lambda: b"png", budget_seconds=3.0))
        assert await asyncio.to_thread(started.wait, 1)

        second = await service.image_id_for("hash-2", lambda: b"png", budget_seconds=3.0)
        release.set()

        assert await first == "img-1"
        assert second is None
        assert uploads == 1

    async def test_exhausted_budget_skips_the_upload_entirely(self) -> None:
        uploads: list[bytes] = []
        service = BoardImageService(
            _FakeSessionFactory({}),  # type: ignore[arg-type]
            _settings(),
            uploader=lambda png: uploads.append(png) or "img-1",  # type: ignore[func-returns-value]
        )

        assert await service.image_id_for("hash-1", lambda: b"png", budget_seconds=0.2) is None
        assert uploads == []

    async def test_slow_upload_returns_none_at_timeout_and_still_persists_to_cache(self) -> None:
        """Abandoning the waiter preserves webhook budget without orphaning the remote upload."""
        started = Event()
        release = Event()
        finished = Event()
        uploads = 0
        store: dict[str, BoardImageCacheRow] = {}

        def slow(_png: bytes) -> str | None:
            nonlocal uploads
            uploads += 1
            started.set()
            release.wait(timeout=2.0)
            return "img-late"

        service = BoardImageService(
            _FakeSessionFactory(store),  # type: ignore[arg-type]
            _settings(image_upload_timeout_seconds=0.1, image_upload_http_timeout_seconds=5.0),
            uploader=slow,
        )
        original_store = service._store

        def track_store(pos_hash: str, image_id: str, now: datetime) -> None:
            original_store(pos_hash, image_id, now)
            finished.set()

        service._store = track_store  # type: ignore[method-assign]
        try:
            first = await service.image_id_for("hash-late", lambda: b"png", budget_seconds=1.0)
            assert started.is_set()
            assert first is None
        finally:
            release.set()

        assert await asyncio.to_thread(finished.wait, 2.0)
        assert store["hash-late"].image_id == "img-late"
        second = await service.image_id_for("hash-late", lambda: b"png", budget_seconds=1.0)
        assert second == "img-late"
        assert uploads == 1

    async def test_late_store_failure_logs_warning_and_upload_uses_dedicated_limiter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        warnings: list[str] = []
        monkeypatch.setattr(
            "yura_chess.adapters.yandex_images.logger.warning",
            lambda msg, *args, **kwargs: warnings.append(msg % args if args else msg),
        )
        default_limiter = anyio.to_thread.current_default_thread_limiter()
        observed_default_borrowed: list[int] = []
        started = Event()
        release = Event()
        store_done = Event()

        def upload_probe(_png: bytes) -> str:
            observed_default_borrowed.append(default_limiter.borrowed_tokens)
            started.set()
            release.wait(timeout=2.0)
            return "img-persist-fail"

        service = BoardImageService(
            _FakeSessionFactory({}),  # type: ignore[arg-type]
            _settings(image_upload_timeout_seconds=0.1, image_upload_http_timeout_seconds=5.0),
            uploader=upload_probe,
        )

        def fail_store(_pos_hash: str, _image_id: str, _now: datetime) -> None:
            try:
                raise RuntimeError("db commit error")
            finally:
                store_done.set()

        service._store = fail_store  # type: ignore[method-assign]
        try:
            assert await service.image_id_for("hash-err", lambda: b"png", budget_seconds=1.0) is None
            assert started.is_set()
        finally:
            release.set()

        assert await asyncio.to_thread(store_done.wait, 2.0)
        assert observed_default_borrowed == [0]
        assert any("board image cache persist failed after upload (RuntimeError)" in w for w in warnings)

    async def test_disabled_by_settings(self) -> None:
        service = BoardImageService(
            _FakeSessionFactory({}),  # type: ignore[arg-type]
            _settings(board_image_enabled=False),
            uploader=lambda png: "img-1",
        )

        assert await service.image_id_for("hash-1", lambda: b"png", budget_seconds=3.0) is None

    async def test_idle_entry_is_reused_until_background_cleanup(self) -> None:
        stale = BoardImageCacheRow(position_hash="hash-1", image_id="old")
        stale.created_at = datetime.now() - timedelta(days=90)
        stale.last_used_at = stale.created_at
        uploads: list[bytes] = []
        service = BoardImageService(
            _FakeSessionFactory({"hash-1": stale}),  # type: ignore[arg-type]
            _settings(board_image_ttl_days=30),
            uploader=lambda png: uploads.append(png) or "img-new",  # type: ignore[func-returns-value]
        )

        assert await service.image_id_for("hash-1", lambda: b"png", budget_seconds=3.0) == "old"
        assert uploads == []


@pytest.mark.anyio
class TestAttachCard:
    """Whatever the image path does, the spoken answer leaves the adapter intact."""

    def _response(self) -> AliceResponse:
        return AliceResponse(response=ResponseBody(text="Мой ход. Е2 Е4."), version="1.0")

    async def _attach(self, has_screen: bool, images: BoardImageService | None, budget: float = 3.0) -> AliceResponse:
        card = _card_for(ConversationReply(compose_turn(_result()), ConversationState(), _result()), has_screen)
        return await _attach_card(self._response(), card, images, budget)

    async def _service(self, uploader: object) -> BoardImageService:
        return BoardImageService(_FakeSessionFactory({}), _settings(), uploader=uploader)  # type: ignore[arg-type]

    async def test_big_image_only_for_a_screen(self) -> None:
        service = await self._service(lambda png: "img-1")

        assert (await self._attach(True, service)).response.card == BigImageCard(image_id="img-1", title="Ваш ход")
        assert (await self._attach(False, service)).response.card is None

    async def test_unavailable_image_api_leaves_the_answer_untouched(self) -> None:
        def failing(_png: bytes) -> str | None:
            raise OSError("image api down")

        response = await self._attach(True, await self._service(failing))

        assert response.response.card is None
        assert response.response.text == "Мой ход. Е2 Е4."

    async def test_slow_upload_is_abandoned_with_the_answer_intact(self) -> None:
        """A trickling upload must not eat the budget the composed reply needs."""
        started = Event()
        release = Event()

        def slow(_png: bytes) -> str | None:
            started.set()
            release.wait(timeout=2.0)
            return "img-1"

        # Enough budget to start the upload, far too little to finish it.
        try:
            response = await _attach_card(
                self._response(), compose_board_card(_result(), True), await self._service(slow), 1.0
            )
        finally:
            release.set()

        assert started.is_set()
        assert response.response.card is None
        assert response.response.text == "Мой ход. Е2 Е4."

    async def test_no_image_service_configured(self) -> None:
        assert (await self._attach(True, None)).response.card is None


class TestQuotaGuardedEviction:
    def test_eviction_is_skipped_when_quota_is_unavailable(self) -> None:
        service = BoardImageService(
            _FakeSessionFactory({"hash-1": BoardImageCacheRow(position_hash="hash-1", image_id="img-1")}),  # type: ignore[arg-type]
            _settings(),
            uploader=lambda png: None,
            quota=lambda: None,
        )

        assert service.maintain_cache() == []

    def test_quota_blocked_logs_formatted_warning_on_transition_progress_and_stall(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        warnings: list[tuple[str, dict[str, object]]] = []
        monkeypatch.setattr(
            "yura_chess.adapters.yandex_images.logger.warning",
            lambda msg, *args, extra=None, **kwargs: warnings.append((msg % args if args else msg, dict(extra or {}))),
        )
        candidate = EvictionCandidate("hash-1", "img-1", datetime.now() - timedelta(hours=2))
        entry = BoardImageCacheRow(position_hash="hash-1", image_id="img-1")
        entry.created_at = candidate.last_used_at
        entry.last_used_at = candidate.last_used_at
        store = {"hash-1": entry}
        batches: list[list[EvictionCandidate]] = [[candidate], [candidate], []]
        service = BoardImageService(
            _FakeSessionFactory(store),  # type: ignore[arg-type]
            _settings(),
            uploader=lambda png: "img-new",
            quota=lambda: (83_912_539, 104_857_600),
            deleter=lambda _id: True,
        )
        service._ordinary_eviction_exclusions = lambda _protected: frozenset()  # type: ignore[method-assign]
        service._eviction_candidates = lambda _now, emergency, excluded_image_ids=frozenset(): batches.pop(0)  # type: ignore[method-assign]
        service._claim_for_eviction = lambda _cand, _now, _protected: True  # type: ignore[method-assign]
        service._forget = lambda _cand: None  # type: ignore[method-assign]

        # 1) Transition False -> True warns even when a deletion succeeded.
        assert service.maintain_cache() == ["img-1"]
        # 2) Still blocked, but making progress: no duplicate warning.
        assert service.maintain_cache() == ["img-1"]
        # 3) Still blocked with zero deletions (stalled): warns again.
        assert service.maintain_cache() == []

        assert len(warnings) == 2
        assert (
            warnings[0][0] == "board image uploads blocked by quota (used=83912539 total=104857600 mapped=1 deleted=1)"
        )
        assert (
            warnings[1][0] == "board image uploads blocked by quota (used=83912539 total=104857600 mapped=1 deleted=0)"
        )
        assert warnings[1][1] == {
            "used_bytes": 83_912_539,
            "total_bytes": 104_857_600,
            "mapped_count": 1,
            "deleted_count": 0,
        }

    @pytest.mark.anyio
    async def test_invalid_zero_total_blocks_uploads_without_emergency_eviction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        warnings: list[tuple[str, dict[str, object]]] = []
        monkeypatch.setattr(
            "yura_chess.adapters.yandex_images.logger.warning",
            lambda msg, *args, extra=None, **kwargs: warnings.append((msg % args if args else msg, dict(extra or {}))),
        )
        entry = BoardImageCacheRow(position_hash="hash-1", image_id="img-1")
        entry.created_at = datetime.now() - timedelta(hours=2)
        entry.last_used_at = entry.created_at
        eviction_flags: list[bool] = []
        deleted: list[str] = []
        uploads: list[bytes] = []
        service = BoardImageService(
            _FakeSessionFactory({"hash-1": entry}),  # type: ignore[arg-type]
            _settings(),
            uploader=lambda png: uploads.append(png) or "img-2",  # type: ignore[func-returns-value]
            quota=lambda: (0, 0),
            deleter=lambda image_id: deleted.append(image_id) or True,  # type: ignore[func-returns-value]
        )

        def record_eviction(
            _now: datetime, emergency: bool, excluded_image_ids: frozenset[str] = frozenset()
        ) -> list[object]:
            eviction_flags.append(emergency)
            return []

        service._ordinary_eviction_exclusions = lambda _protected: frozenset()  # type: ignore[method-assign]
        service._eviction_candidates = record_eviction  # type: ignore[method-assign]
        assert service.maintain_cache() == []
        assert await service.image_id_for("hash-2", lambda: b"png", budget_seconds=3.0) is None

        assert eviction_flags == [False]
        assert deleted == []
        assert uploads == []
        assert warnings == [
            (
                "board image uploads blocked by invalid quota (used=0 total=0 mapped=1 deleted=0)",
                {"used_bytes": 0, "total_bytes": 0, "mapped_count": 1, "deleted_count": 0},
            )
        ]

    def test_unconfigured_client_never_calls_the_api(self) -> None:
        client = YandexImageClient(_settings())

        assert not client.configured
        assert client.upload(b"png") is None
        assert client.quota() is None


class _HttpResponse:
    def __enter__(self) -> _HttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestYandexImageClient:
    def test_delete_uses_the_skill_resource_and_encodes_the_image_id(self, monkeypatch: pytest.MonkeyPatch) -> None:
        requests: list[Request] = []

        def urlopen(request: Request, timeout: float) -> _HttpResponse:
            requests.append(request)
            return _HttpResponse()

        monkeypatch.setattr("yura_chess.adapters.yandex_images.urllib.request.urlopen", urlopen)
        client = YandexImageClient(_settings(yandex_skill_id="skill-1", yandex_oauth_token="secret"))

        assert client.delete("image/with space")
        assert requests[0].get_method() == "DELETE"
        assert requests[0].full_url.endswith("/skills/skill-1/images/image%2Fwith%20space")

    @pytest.mark.parametrize("error", [HTTPError("url", 404, "missing", None, None), URLError("offline")])
    def test_delete_treats_missing_as_success_and_network_failure_as_retryable(
        self,
        monkeypatch: pytest.MonkeyPatch,
        error: HTTPError | URLError,
    ) -> None:
        def urlopen(request: Request, timeout: float) -> _HttpResponse:
            raise error

        monkeypatch.setattr("yura_chess.adapters.yandex_images.urllib.request.urlopen", urlopen)
        client = YandexImageClient(_settings(yandex_skill_id="skill-1", yandex_oauth_token="secret"))

        assert client.delete("image-1") is isinstance(error, HTTPError)

    def test_list_images_parses_utc_timestamps_and_rejects_malformed_payloads(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _JsonResponse(_HttpResponse):
            def __init__(self, body: bytes) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body

        client = YandexImageClient(_settings(yandex_skill_id="skill-1", yandex_oauth_token="secret"))

        valid_body = json.dumps(
            {
                "total": 2,
                "images": [
                    {"id": "1/aaa", "createdAt": "2026-07-22T15:40:20.253745Z", "size": 16000},
                    {"id": "2/bbb", "createdAt": "2026-08-01T10:00:00+03:00", "size": 15000},
                ],
            }
        ).encode()
        monkeypatch.setattr(
            "yura_chess.adapters.yandex_images.urllib.request.urlopen",
            lambda request, timeout: _JsonResponse(valid_body),
        )
        listed = client.list_images()
        assert listed == [
            RemoteImage("1/aaa", datetime(2026, 7, 22, 15, 40, 20, 253745, tzinfo=UTC)),
            RemoteImage("2/bbb", datetime(2026, 8, 1, 7, 0, 0, tzinfo=UTC)),
        ]

        for bad in (
            b"{}",
            b'{"images": "nope"}',
            b'{"total": 3, "images": [{"id": "1/aaa", "createdAt": "2026-07-22T15:40:20Z"}]}',
            b'{"total": 2, "images": [{"id": "1/dup", "createdAt": "2026-07-22T15:40:20Z"}, '
            b'{"id": "1/dup", "createdAt": "2027-01-02T09:00:00Z"}]}',
            b'{"images": [{"id": "", "createdAt": "2026-07-22T15:40:20Z"}]}',
            b'{"images": [{"id": " 1/aaa ", "createdAt": "2026-07-22T15:40:20Z"}]}',
            b'{"images": [{"id": "1/aaa", "createdAt": "2026-07-22T15:40:20"}]}',
            b'{"images": [{"id": "1/aaa", "createdAt": "not-a-date"}]}',
            b"not-json",
        ):
            monkeypatch.setattr(
                "yura_chess.adapters.yandex_images.urllib.request.urlopen",
                lambda request, timeout, body=bad: _JsonResponse(body),
            )
            assert client.list_images() is None


def _seed_cached_image(
    session_factory: sessionmaker[Session],
    position_hash: str,
    image_id: str,
    last_used_at: datetime,
) -> None:
    with session_factory.begin() as session:
        row = BoardImageCacheRow(position_hash=position_hash, image_id=image_id)
        row.created_at = last_used_at
        row.last_used_at = last_used_at
        session.add(row)


def _cached_image(session_factory: sessionmaker[Session], position_hash: str) -> BoardImageCacheRow | None:
    with session_factory() as session:
        return session.get(BoardImageCacheRow, position_hash)


@pytest.mark.usefixtures("clean_image_cache")
class TestSustainableImageLifecycle:
    @pytest.mark.anyio
    async def test_remote_eviction_then_revisit_regenerates_the_position(
        self,
        session_factory: sessionmaker[Session],
    ) -> None:
        position_hash = f"{1:064d}"
        _seed_cached_image(session_factory, position_hash, "img-old", datetime.now() - timedelta(days=8))
        deleted: list[str] = []
        service = BoardImageService(
            session_factory,
            _settings(board_image_ttl_days=7),
            uploader=lambda png: "img-new",
            quota=lambda: (0, 100),
            deleter=lambda image_id: deleted.append(image_id) or True,
        )

        assert service.maintain_cache() == ["img-old"]
        assert deleted == ["img-old"]
        assert _cached_image(session_factory, position_hash) is None
        assert await service.image_id_for(position_hash, lambda: b"png", budget_seconds=3.0) == "img-new"
        assert _cached_image(session_factory, position_hash).image_id == "img-new"  # type: ignore[union-attr]

    def test_failed_remote_delete_keeps_the_mapping_for_retry(
        self,
        session_factory: sessionmaker[Session],
    ) -> None:
        position_hash = f"{2:064d}"
        _seed_cached_image(session_factory, position_hash, "img-old", datetime.now() - timedelta(days=8))
        service = BoardImageService(
            session_factory,
            _settings(board_image_ttl_days=7),
            quota=lambda: (90, 100),
            deleter=lambda image_id: False,
        )

        assert service.maintain_cache() == []
        assert _cached_image(session_factory, position_hash).image_id == "img-old"  # type: ignore[union-attr]

    @pytest.mark.anyio
    async def test_hard_cache_ceiling_falls_back_without_uploading(
        self,
        session_factory: sessionmaker[Session],
    ) -> None:
        now = datetime.now()
        _seed_cached_image(session_factory, f"{3:064d}", "img-3", now)
        _seed_cached_image(session_factory, f"{4:064d}", "img-4", now)
        uploads: list[bytes] = []
        service = BoardImageService(
            session_factory,
            _settings(board_image_cache_limit=1, board_image_cache_burst=1),
            uploader=lambda png: uploads.append(png) or "img-new",  # type: ignore[func-returns-value]
        )

        assert await service.image_id_for(f"{5:064d}", lambda: b"png", budget_seconds=3.0) is None
        assert uploads == []

    def test_remote_reconciliation_is_disabled_by_default_and_when_board_images_disabled(
        self, session_factory: sessionmaker[Session]
    ) -> None:
        lister_calls = 0
        attempts: list[str] = []

        def record_list() -> list[RemoteImage]:
            nonlocal lister_calls
            lister_calls += 1
            return []

        def record_delete(image_id: str) -> bool:
            attempts.append(image_id)
            return True

        for settings in (
            _settings(),
            _settings(board_image_enabled=False, board_image_reconcile_remote=True),
        ):
            service = BoardImageService(session_factory, settings, deleter=record_delete, lister=record_list)
            assert service.reconcile_remote_orphans() == []

        assert lister_calls == 0
        assert attempts == []

    def test_ordinary_eviction_and_reconciliation_protect_replays_allowlist_shared_and_avoid_starvation(
        self,
        session_factory: sessionmaker[Session],
    ) -> None:
        now = datetime.now()
        now_utc = datetime.now(UTC)
        three_days_ago = now - timedelta(days=3)
        oldest_utc = now_utc - timedelta(hours=96)

        # Older protected/replay/shared rows must not be deleted AND must not starve a slightly newer eligible row.
        _seed_cached_image(session_factory, f"{20:064d}", "img-replay-3d", three_days_ago - timedelta(hours=3))
        _seed_cached_image(session_factory, f"{21:064d}", "img-static-3d", three_days_ago - timedelta(hours=2))
        _seed_cached_image(session_factory, f"{22:064d}", "img-shared", three_days_ago - timedelta(hours=1))
        _seed_cached_image(session_factory, f"{23:064d}", "img-shared", now)
        _seed_cached_image(session_factory, f"{24:064d}", "img-eligible-3d", three_days_ago)

        with session_factory.begin() as session:
            session.add(
                RequestReplayRow(
                    skill_id="skill-1",
                    session_id="sess-replay",
                    message_id="msg-replay",
                    request_fingerprint="c" * 64,
                    owner_key="d" * 64,
                    alice_response_payload=json.dumps({"response": {"card": {"image_id": "img-replay-3d"}}}),
                )
            )

        attempts: list[str] = []

        def record_delete(image_id: str) -> bool:
            attempts.append(image_id)
            return True

        remote_inventory = [
            RemoteImage("img-replay-3d", oldest_utc),
            RemoteImage("img-static-3d", oldest_utc),
            RemoteImage("img-shared", oldest_utc),
            RemoteImage("img-eligible-3d", oldest_utc),
            RemoteImage("img-remote-orphan", oldest_utc),
        ]
        service = BoardImageService(
            session_factory,
            _settings(
                board_image_ttl_days=2,
                board_image_cleanup_batch_size=1,
                board_image_reconcile_remote=True,
                board_image_protected_ids="img-static-3d",
                board_image_orphan_grace_hours=24,
            ),
            quota=lambda: (20, 100),
            deleter=record_delete,
            lister=lambda: remote_inventory,
        )

        # Ordinary TTL eviction skips protected/replay/shared rows and still frees the eligible row with batch_size=1.
        assert service.maintain_cache() == ["img-eligible-3d"]
        assert attempts == ["img-eligible-3d"]
        assert _cached_image(session_factory, f"{20:064d}") is not None
        assert _cached_image(session_factory, f"{21:064d}") is not None
        assert _cached_image(session_factory, f"{22:064d}") is not None
        assert _cached_image(session_factory, f"{23:064d}") is not None
        assert _cached_image(session_factory, f"{24:064d}") is None

        # Subsequent orphan reconciliation also protects replay/static/mapped IDs and only deletes true orphans.
        remote_inventory[:] = [img for img in remote_inventory if img.image_id != "img-eligible-3d"]
        assert service.reconcile_remote_orphans() == ["img-remote-orphan"]
        assert attempts == ["img-eligible-3d", "img-remote-orphan"]
        with session_factory.begin() as session:
            session.query(RequestReplayRow).delete()

    @pytest.mark.anyio
    async def test_public_image_id_for_during_failing_delete_skips_upload_and_preserves_retry(
        self,
        session_factory: sessionmaker[Session],
    ) -> None:
        pos_hash = f"{25:064d}"
        _seed_cached_image(session_factory, pos_hash, "img-old", datetime.now() - timedelta(days=5))
        delete_started = Event()
        release_delete = Event()
        uploads: list[bytes] = []
        delete_outcomes = [False, True]

        def gated_delete(image_id: str) -> bool:
            outcome = delete_outcomes.pop(0)
            if not outcome:
                delete_started.set()
                release_delete.wait(timeout=2.0)
            return outcome

        service = BoardImageService(
            session_factory,
            _settings(board_image_ttl_days=2),
            uploader=lambda png: uploads.append(png) or "img-new",  # type: ignore[func-returns-value]
            quota=lambda: (20, 100),
            deleter=gated_delete,
        )

        evict_task = asyncio.create_task(asyncio.to_thread(service.maintain_cache))
        assert await asyncio.to_thread(delete_started.wait, 2.0)
        try:
            # Overlapping public lookup sees the active eviction claim and returns no card without uploading.
            assert await service.image_id_for(pos_hash, lambda: b"png", budget_seconds=3.0) is None
        finally:
            release_delete.set()

        assert await evict_task == []
        assert uploads == []
        # Failed DELETE preserved the old mapping so the next maintenance pass retries and succeeds.
        retained = _cached_image(session_factory, pos_hash)
        assert retained is not None and retained.image_id == "img-old"
        assert service.maintain_cache() == ["img-old"]
        assert _cached_image(session_factory, pos_hash) is None

    def test_remote_reconciliation_protects_mapped_replays_allowlist_recent_and_stops_on_error(
        self,
        session_factory: sessionmaker[Session],
    ) -> None:
        now_utc = datetime.now(UTC)
        old = now_utc - timedelta(hours=48)
        older = now_utc - timedelta(hours=72)
        oldest = now_utc - timedelta(hours=96)
        recent = now_utc - timedelta(hours=2)

        _seed_cached_image(session_factory, f"{10:064d}", "img-mapped", datetime.now())
        _seed_cached_image(session_factory, f"{11:064d}", "img-mapped", datetime.now())
        with session_factory.begin() as session:
            session.add(
                RequestReplayRow(
                    skill_id="skill-1",
                    session_id="sess-1",
                    message_id="msg-1",
                    request_fingerprint="a" * 64,
                    owner_key="b" * 64,
                    alice_response_payload=json.dumps({"response": {"card": {"image_id": "img-replay"}}}),
                )
            )

        inventory = [
            RemoteImage("img-mapped", oldest),
            RemoteImage("img-replay", oldest),
            RemoteImage("img-static", oldest),
            RemoteImage("img-recent", recent),
            RemoteImage("img-orphan-2", older),
            RemoteImage("img-orphan-1", oldest),
            RemoteImage("img-orphan-raced", old),
            RemoteImage("img-orphan-3", old + timedelta(minutes=1)),
            RemoteImage("img-orphan-4", old + timedelta(minutes=2)),
        ]
        attempts: list[str] = []
        quota_values = [(40, 100)]

        def delete_with_race_and_error(image_id: str) -> bool:
            attempts.append(image_id)
            if image_id == "img-orphan-1":
                # Simulate an image becoming mapped between initial snapshot and its turn.
                _seed_cached_image(session_factory, f"{12:064d}", "img-orphan-raced", datetime.now())
                return True
            if image_id == "img-orphan-2":
                return True
            return False

        service = BoardImageService(
            session_factory,
            _settings(
                board_image_reconcile_remote=True,
                board_image_protected_ids="img-static, other-static",
                board_image_orphan_grace_hours=24,
                board_image_reconcile_batch_size=10,
            ),
            quota=lambda: quota_values.pop(0),
            deleter=delete_with_race_and_error,
            lister=lambda: inventory,
        )
        service._quota_blocked = True

        reconciled = service.reconcile_remote_orphans()

        assert reconciled == ["img-orphan-1", "img-orphan-2"]
        # img-orphan-raced was never attempted; img-orphan-3 failed and stopped before img-orphan-4.
        assert attempts == ["img-orphan-1", "img-orphan-2", "img-orphan-3"]
        assert service._quota_blocked is False
        with session_factory.begin() as session:
            session.query(RequestReplayRow).delete()

    def test_remote_reconciliation_enforces_wall_clock_budget_and_batch_cap(
        self,
        session_factory: sessionmaker[Session],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        oldest = datetime.now(UTC) - timedelta(hours=96)
        inventory = [
            RemoteImage("img-a", oldest),
            RemoteImage("img-b", oldest + timedelta(minutes=1)),
            RemoteImage("img-c", oldest + timedelta(minutes=2)),
        ]
        clock = [0.0]
        monkeypatch.setattr("yura_chess.adapters.yandex_images.monotonic", lambda: clock[0])

        def slow_list() -> list[RemoteImage]:
            clock[0] += 5.0
            return inventory

        attempts: list[str] = []
        service = BoardImageService(
            session_factory,
            _settings(
                board_image_reconcile_remote=True,
                board_image_reconcile_budget_seconds=1.0,
                board_image_reconcile_batch_size=10,
            ),
            quota=lambda: (20, 100),
            deleter=lambda image_id: attempts.append(image_id) or True,  # type: ignore[func-returns-value]
            lister=slow_list,
        )
        assert service.reconcile_remote_orphans() == []
        assert attempts == []

        # Budget also prevents DELETE when DB claim itself crosses the deadline.
        clock[0] = 0.0
        fast_service = BoardImageService(
            session_factory,
            _settings(
                board_image_reconcile_remote=True,
                board_image_reconcile_budget_seconds=1.0,
                board_image_reconcile_batch_size=2,
            ),
            quota=lambda: (20, 100),
            deleter=lambda image_id: attempts.append(image_id) or True,  # type: ignore[func-returns-value]
            lister=lambda: inventory,
        )
        original_claim = fast_service._claim_orphan_for_delete

        def slow_claim(image_id: str, protected_ids: frozenset[str]) -> bool:
            clock[0] += 2.0
            return original_claim(image_id, protected_ids)

        fast_service._claim_orphan_for_delete = slow_claim  # type: ignore[method-assign]
        assert fast_service.reconcile_remote_orphans() == []
        assert attempts == []

        # Within budget, batch_size=2 caps attempts to the two oldest orphans.
        clock[0] = 0.0
        fast_service._claim_orphan_for_delete = original_claim  # type: ignore[method-assign]
        assert fast_service.reconcile_remote_orphans() == ["img-a", "img-b"]
        assert attempts == ["img-a", "img-b"]


@pytest.mark.usefixtures("clean_image_cache")
class TestCacheAgainstDatabase:
    """Eviction runs against MariaDB, since its ordering is a SQL concern."""

    def test_evicts_expired_and_least_recently_used(self, session: Session) -> None:
        now = datetime.now()
        cache = BoardImageCache(session, ttl_days=30, max_entries=1)
        for index, age_days in enumerate((90, 1, 2)):
            row = BoardImageCacheRow(position_hash=f"{index:064d}", image_id=f"img-{index}")
            row.created_at = now - timedelta(days=age_days)
            row.last_used_at = now - timedelta(days=age_days)
            session.add(row)
        session.flush()

        candidates = cache.eviction_candidates(now, batch_size=10, grace_seconds=0, emergency=False)

        assert {candidate.image_id for candidate in candidates} == {"img-0", "img-2"}
        assert all(session.get(BoardImageCacheRow, candidate.position_hash) is not None for candidate in candidates)
        for candidate in candidates:
            cache.forget(candidate)
        assert cache.get(f"{1:064d}", now) == "img-1"


class TestCardSelection:
    """Which card an answer offers, and to whom."""

    def _reply(self, **overrides: object) -> ConversationReply:
        result = _result()
        defaults: dict[str, object] = {"speech": compose_turn(result), "state": ConversationState(), "turn": result}
        return ConversationReply(**(defaults | overrides))  # type: ignore[arg-type]

    def test_a_voice_only_device_is_offered_nothing(self) -> None:
        assert _card_for(self._reply(), has_screen=False) is None
        assert _card_for(self._reply(card=compose_help_card()), has_screen=False) is None

    def test_a_turn_is_drawn_from_the_stored_orientation(self) -> None:
        pinned = replace(PlayerPreferences(owner_key="o"), board_orientation=BoardOrientation.BLACK)

        card = _card_for(self._reply(preferences=pinned), has_screen=True)
        own_side = _card_for(self._reply(), has_screen=True)

        assert isinstance(card, BoardCard) and isinstance(own_side, BoardCard)
        assert card.position_hash == position_hash(chess.Board(), PlayerColor.BLACK, "e7e5")
        assert card.position_hash != own_side.position_hash

    def test_a_position_without_a_game_wins_over_the_turn(self) -> None:
        """A puzzle carries its own board; nothing about it comes from a game row."""
        board = chess.Board(MATE_FEN)
        puzzle_card = compose_position_card(board, PlayerColor.BLACK, "a1a7", "Задача")

        card = _card_for(self._reply(card=puzzle_card), has_screen=True)

        assert card is puzzle_card
        assert puzzle_card.position_hash == position_hash(board, PlayerColor.BLACK, "a1a7")

    def test_a_text_card_needs_no_image_service(self) -> None:
        assert isinstance(_card_for(self._reply(card=compose_pgn_card("1. e4 e5 *")), has_screen=True), TextCard)


@pytest.mark.anyio
class TestTextCardAttachment:
    async def test_the_listing_is_sent_without_uploading_anything(self) -> None:
        response = AliceResponse(response=ResponseBody(text="Разделы справки."), version="1.0")

        attached = await _attach_card(response, compose_help_card(), None, 3.0)

        card = attached.response.card
        assert isinstance(card, ItemsListCard)
        assert card.header.text == "Справка"
        assert len(card.items) <= CARD_ITEMS_LIMIT
        assert attached.response.text == "Разделы справки."
        # The screen names the same topics the spoken menu offers, none dropped.
        listing = " ".join(item.description or "" for item in card.items)
        assert all(f"«{section.title}»" in listing for section in SECTIONS)

    async def test_an_over_long_export_is_clipped_rather_than_dropped(self) -> None:
        response = AliceResponse(response=ResponseBody(text="PGN"), version="1.0")

        attached = await _attach_card(response, compose_pgn_card("1. e4 e5 " * 200), None, 3.0)

        card = attached.response.card
        assert isinstance(card, ItemsListCard)
        assert card.items[0].description is not None
        assert len(card.items[0].description) <= CARD_DESCRIPTION_LIMIT

    async def test_a_whole_game_stays_re_importable_on_the_screen(self) -> None:
        """A PGN cut in the middle of a move could not be read back as a game."""
        exported = chess.pgn.Game()
        exported.headers["Event"] = "Yura Chess"
        board = chess.Board()
        node: chess.pgn.GameNode = exported
        for _ in range(60):
            move = next(iter(board.legal_moves))
            node = node.add_main_variation(move)
            board.push(move)
        export = str(exported)
        response = AliceResponse(response=ResponseBody(text="PGN"), version="1.0")

        attached = await _attach_card(response, compose_pgn_card(export), None, 3.0)

        card = attached.response.card
        assert isinstance(card, ItemsListCard)
        shown = " ".join(item.description or "" for item in card.items)
        assert shown.split() == export.split()
        assert chess.pgn.read_game(StringIO(shown)) is not None
