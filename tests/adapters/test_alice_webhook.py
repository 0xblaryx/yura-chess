"""Golden tests for the Alice webhook: identity, ownership, replay and deadline."""

from __future__ import annotations

import asyncio
import hmac
import json
import re
import time
from datetime import date
from hashlib import sha256
from threading import Event
from time import monotonic
from typing import Any

import anyio
import chess
import httpx
import pytest
from pydantic import SecretStr
from settings_fixtures import TEST_IDENTITY_SALT, UNREACHABLE_DATABASE_URL
from sqlalchemy import Engine, select, text
from sqlalchemy.orm import Session, sessionmaker

from yura_chess.adapters.alice.models import (
    CARD_ITEMS_LIMIT,
    STATE_LIMIT_BYTES,
    TEXT_LIMIT,
    TTS_LIMIT,
    AliceRequest,
    AliceResponse,
    ResponseBody,
)
from yura_chess.adapters.alice.webhook import (
    DAILY_BUTTON_TITLE,
    REVIEW_PROMPT_TEXT,
    _attach_review_prompt,
    _clip_tts,
    _conversation_state,
    _session_state_update,
)
from yura_chess.adapters.yandex_images import BoardImageService
from yura_chess.application.command_router import (
    CommandKind,
    PendingClarification,
    RematchColor,
    RematchRequest,
    ReviewQuestion,
    ReviewRequest,
    TrainingQuestion,
    TrainingRequest,
)
from yura_chess.application.conversation import ConversationService, ConversationState, PendingAction
from yura_chess.application.game_service import GameService, RequestContext
from yura_chess.application.player_identity import UnidentifiedRequestError, owner_key, traffic_source
from yura_chess.application.puzzle_service import PuzzleService
from yura_chess.domain.game import GameStatus, PlayerColor
from yura_chess.engine.stockfish import EngineUnavailableError, StockfishPool
from yura_chess.main import create_app
from yura_chess.presentation.board_image import position_hash
from yura_chess.presentation.feedback_speech import REVIEW_BUTTON_TITLE, REVIEW_BUTTON_URL, REVIEW_PROMPT
from yura_chess.presentation.help_speech import HelpState, HelpTopic
from yura_chess.presentation.move_speech import PAUSE_MARKUP
from yura_chess.settings import Settings
from yura_chess.storage.database import database_thread_limiter, run_transaction, session_scope
from yura_chess.storage.game_repository import GameRepository, RevisionConflictError
from yura_chess.storage.models import PuzzleProfileRow, UsageRequestRow, UsageUserRow
from yura_chess.storage.puzzle_repository import PuzzleRepository

pytestmark = pytest.mark.anyio

SKILL = "skill-under-test"
USER_A = "alice-user-a"
USER_B = "alice-user-b"


class FakeEngine:
    """Answers with the first legal move; never a real Stockfish process."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.searches = 0

    async def best_move(
        self,
        board: chess.Board,
        search_time: float | None = None,
        skill_level: int | None = None,
    ) -> str:
        self.searches += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        return next(iter(board.legal_moves)).uci()


def build_client(
    session_factory: sessionmaker[Session],
    engine: FakeEngine | None = None,
    deadline: float = 4.5,
    skill_id: str | None = None,
    board_images: BoardImageService | None = None,
) -> httpx.AsyncClient:
    """Wire the app by hand: the lifespan would open its own database engine."""
    settings = Settings(  # type: ignore[call-arg]
        environment="test",
        database_url=UNREACHABLE_DATABASE_URL,
        identity_salt=TEST_IDENTITY_SALT,
        webhook_deadline_seconds=deadline,
        yandex_skill_id=skill_id,
    )
    app = create_app(settings)
    app.state.session_factory = session_factory
    app.state.engine_pool = engine or FakeEngine()
    if board_images is not None:
        app.state.board_images = board_images
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def alice_request(
    message_id: int,
    session_id: str = "session-1",
    user_id: str | None = USER_A,
    command: str = "",
    new: bool = False,
    state: dict[str, Any] | None = None,
    session_state: dict[str, Any] | None = None,
    screen: bool = False,
) -> dict[str, Any]:
    session: dict[str, Any] = {
        "message_id": message_id,
        "session_id": session_id,
        "skill_id": SKILL,
        "new": new,
        "application": {"application_id": "device-1"},
    }
    if user_id is not None:
        session["user"] = {"user_id": user_id}
    return {
        "meta": {"locale": "ru-RU", "interfaces": {"screen": {}} if screen else {}},
        "session": session,
        "request": {"command": command, "original_utterance": command, "type": "SimpleUtterance"},
        "state": {"user": state or {}, "session": session_state or {}},
        "version": "1.0",
    }


def games_count(database_engine: Engine) -> int:
    with database_engine.begin() as connection:
        return int(connection.execute(text("SELECT COUNT(*) FROM games")).scalar_one())


async def test_a_new_session_opens_a_game_and_returns_minimal_state(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        response = await client.post("/alice/webhook", json=alice_request(1, new=True))

    assert response.status_code == 200
    body = response.json()
    assert body["version"] == "1.0"
    assert set(body["user_state_update"]) == {"game_id", "revision"}
    assert "Шахматы с Юрой" in body["response"]["text"]
    assert "пешка е два е четыре" in body["response"]["text"]
    assert '<speaker audio="alice-sounds-game-boot-1.opus">' in body["response"]["tts"]
    assert "скажите «помощь»" in body["response"]["text"]
    assert len(body["response"]["text"]) <= TEXT_LIMIT
    assert len(str(body["user_state_update"]).encode("utf-8")) <= STATE_LIMIT_BYTES


async def test_a_matching_skill_id_is_let_through(session_factory: sessionmaker[Session]) -> None:
    async with build_client(session_factory, skill_id=SKILL) as client:
        response = await client.post("/alice/webhook", json=alice_request(1, new=True))

    assert response.status_code == 200
    assert "user_state_update" in response.json()


async def test_a_mismatched_skill_id_is_refused_without_touching_any_game(
    session_factory: sessionmaker[Session],
    database_engine: Engine,
) -> None:
    async with build_client(session_factory, skill_id="a-different-skill") as client:
        response = await client.post("/alice/webhook", json=alice_request(1, new=True))

    body = response.json()
    assert "user_state_update" not in body
    assert "Не удалось определить пользователя" in body["response"]["text"]
    assert games_count(database_engine) == 0


async def test_an_absent_skill_id_setting_lets_any_skill_id_through(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory, skill_id=None) as client:
        response = await client.post("/alice/webhook", json=alice_request(1, new=True))

    assert response.status_code == 200
    assert "user_state_update" in response.json()


def mate_request(session_factory: sessionmaker[Session], *, screen: bool = False) -> dict[str, Any]:
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    with session_scope(session_factory) as session:
        game = GameRepository(session).create_game(
            owner, PlayerColor.WHITE, initial_fen="6k1/5ppp/8/8/8/8/8/R5RK w - - 0 1"
        )
    return alice_request(
        2, command="ладья а один а восемь", state={"game_id": game.id, "revision": game.revision}, screen=screen
    )


@pytest.mark.parametrize("screen", [False, True])
async def test_finished_game_offers_review_on_voice_and_screen_and_replays_once(
    screen: bool, session_factory: sessionmaker[Session]
) -> None:
    payload = mate_request(session_factory, screen=screen)
    async with build_client(session_factory) as client:
        offered = (await client.post("/alice/webhook", json=payload)).json()
        replayed = (await client.post("/alice/webhook", json=payload)).json()
        later = (
            await client.post("/alice/webhook", json=alice_request(3, command="новая игра белыми", screen=screen))
        ).json()

    assert offered == replayed
    assert REVIEW_PROMPT_TEXT in offered["response"]["text"]
    assert REVIEW_PROMPT.spoken() in offered["response"]["tts"]
    assert "не напоминай мне об отзывах" in offered["response"]["text"]
    assert REVIEW_PROMPT_TEXT not in later["response"]["text"]
    if screen:
        assert offered["response"]["buttons"][0]["url"] == REVIEW_BUTTON_URL
    else:
        assert "buttons" not in offered["response"]
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    with session_scope(session_factory) as session:
        assert session.get(UsageUserRow, owner).review_prompt_count == 1
        marked = session.scalars(select(UsageRequestRow).where(UsageRequestRow.review_prompt_kind == "automatic")).all()
        assert len(marked) == 1


async def test_repeat_sessions_and_unknown_commands_do_not_prompt_for_reviews(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        for index in range(4):
            response = (
                await client.post(
                    "/alice/webhook", json=alice_request(1, session_id=f"visit-{index}", new=True, screen=True)
                )
            ).json()
            buttons = response["response"].get("buttons", [])
            assert all(button["title"] != REVIEW_BUTTON_TITLE for button in buttons)
            assert REVIEW_PROMPT_TEXT not in response["response"]["text"]
            if index == 1:
                assert buttons == [{"title": DAILY_BUTTON_TITLE, "hide": True}]
            else:
                assert buttons == []
        failed = (await client.post("/alice/webhook", json=alice_request(2, command="абракадабра", screen=True))).json()
        assert REVIEW_PROMPT_TEXT not in failed["response"]["text"]


@pytest.mark.parametrize("screen", [False, True])
async def test_requested_review_instructions_are_available_without_starting_a_game_and_count_once(
    screen: bool, session_factory: sessionmaker[Session], database_engine: Engine
) -> None:
    payload = alice_request(1, command="где оставить отзыв", new=True, screen=screen)
    async with build_client(session_factory) as client:
        first = (await client.post("/alice/webhook", json=payload)).json()
        replayed = (await client.post("/alice/webhook", json=payload)).json()
    assert first == replayed
    assert "yurachess.ru/reviews" in first["response"]["text"]
    assert "юра чесс точка ру" in first["response"]["tts"]
    assert "На колонке" in first["response"]["text"]
    assert games_count(database_engine) == 0
    if screen:
        assert first["response"]["buttons"][0]["url"] == REVIEW_BUTTON_URL
    else:
        assert "buttons" not in first["response"]
    with session_scope(session_factory) as session:
        marked = session.scalars(select(UsageRequestRow).where(UsageRequestRow.review_prompt_kind == "requested")).all()
        assert len(marked) == 1


async def test_voice_opt_out_survives_new_session_but_explicit_instructions_remain_available(
    session_factory: sessionmaker[Session],
) -> None:
    payload = mate_request(session_factory)
    async with build_client(session_factory) as client:
        await client.post("/alice/webhook", json=alice_request(1, command="не проси отзывы", new=True))
        finished = (await client.post("/alice/webhook", json=payload)).json()
        requested = (
            await client.post(
                "/alice/webhook", json=alice_request(1, command="где оставить отзыв", session_id="next", new=True)
            )
        ).json()
    assert REVIEW_PROMPT_TEXT not in finished["response"]["text"]
    assert "yurachess.ru/reviews" in requested["response"]["text"]
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    with session_scope(session_factory) as session:
        assert session.get(UsageUserRow, owner).review_prompts_disabled


@pytest.mark.parametrize("prior_streak", [0, 2])
async def test_clean_puzzle_milestone_prompts_voice_players_and_replays_without_double_counting(
    prior_streak: int, session_factory: sessionmaker[Session]
) -> None:
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    with session_scope(session_factory) as session:
        session.add(PuzzleProfileRow(owner_key=owner, clean_streak=prior_streak))
        session.flush()
        PuzzleRepository(session).start_attempt(owner, "001cr")
    payload = alice_request(1, command="слон д семь е восемь")
    async with build_client(session_factory) as client:
        solved = (await client.post("/alice/webhook", json=payload)).json()
        replayed = (await client.post("/alice/webhook", json=payload)).json()
    assert "решена" in solved["response"]["text"]
    assert solved == replayed
    assert (REVIEW_PROMPT_TEXT in solved["response"]["text"]) is (prior_streak == 2)
    assert "buttons" not in solved["response"]
    with session_scope(session_factory) as session:
        assert session.get(UsageUserRow, owner).review_prompt_count == int(prior_streak == 2)


async def test_review_claim_rolls_back_when_the_prompt_response_cannot_be_cached(
    monkeypatch: pytest.MonkeyPatch,
    session_factory: sessionmaker[Session],
) -> None:
    payload = mate_request(session_factory, screen=True)
    async with build_client(session_factory) as client:

        def fail_to_store(*args: object, **kwargs: object) -> None:
            raise RuntimeError("cache unavailable")

        monkeypatch.setattr(GameRepository, "store_alice_response", fail_to_store)
        response = (await client.post("/alice/webhook", json=payload)).json()

    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    with session_scope(session_factory) as session:
        prompted_at = session.get(UsageUserRow, owner).review_prompted_at

    assert "buttons" not in response["response"]
    assert prompted_at is None


async def test_a_resignation_does_not_prompt_for_a_review(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        moved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="пешка е два е четыре",
                    state=opened["user_state_update"],
                    session_state=opened.get("session_state"),
                ),
            )
        ).json()
        asked = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="сдаюсь",
                    state=moved["user_state_update"],
                    session_state=moved["session_state"],
                ),
            )
        ).json()
        resigned = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    4,
                    command="да",
                    state=moved["user_state_update"],
                    session_state=asked["session_state"],
                    screen=True,
                ),
            )
        ).json()

    buttons = resigned["response"].get("buttons", [])
    assert all(button["title"] != REVIEW_BUTTON_TITLE for button in buttons)
    assert buttons == [{"title": DAILY_BUTTON_TITLE, "hide": True}]
    assert "задача дня" in resigned["response"]["text"]
    assert REVIEW_PROMPT_TEXT not in resigned["response"]["text"]


@pytest.mark.parametrize("command", ["помощь", "что ты умеешь"])
async def test_moderation_help_commands_return_an_instruction_on_the_first_alice_request(
    command: str,
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        response = await client.post("/alice/webhook", json=alice_request(1, command=command, new=True))

    assert response.status_code == 200
    text = response.json()["response"]["text"]
    assert "играете в шахматы голосом против компьютера" in text
    assert "новая игра белыми" in text
    assert "пешка е два е четыре" in text


async def test_a_sequence_of_requests_stays_on_the_same_game(
    session_factory: sessionmaker[Session],
    database_engine: Engine,
) -> None:
    async with build_client(session_factory) as client:
        first = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        state = first["user_state_update"]
        second = (
            await client.post(
                "/alice/webhook",
                json=alice_request(2, state=state, session_state=first.get("session_state")),
            )
        ).json()

    assert second["user_state_update"]["game_id"] == state["game_id"]
    assert games_count(database_engine) == 1


async def test_a_new_session_recovers_and_confirms_the_latest_unfinished_game(
    session_factory: sessionmaker[Session],
    database_engine: Engine,
) -> None:
    async with build_client(session_factory) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        moved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="пешка е два е четыре",
                    state=opened["user_state_update"],
                    session_state=opened.get("session_state"),
                ),
            )
        ).json()
        prompted = (
            await client.post(
                "/alice/webhook",
                json=alice_request(1, session_id="session-2", new=True),
            )
        ).json()
        resumed = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    session_id="session-2",
                    command="да",
                    session_state=prompted["session_state"],
                ),
            )
        ).json()

    assert "назовите ход" in prompted["response"]["text"]
    assert "Чтобы услышать инструкцию" not in prompted["response"]["text"]
    assert "Последние два хода" in prompted["response"]["text"]
    assert prompted["session_state"]["pending_action"]["kind"] == "continue"
    assert prompted["session_state"]["game_id"] == moved["user_state_update"]["game_id"]
    assert resumed["user_state_update"]["game_id"] == moved["user_state_update"]["game_id"]
    assert games_count(database_engine) == 1


@pytest.mark.parametrize("command", ["помощь", "что ты умеешь"])
async def test_returning_moderator_can_request_help_during_resume_confirmation(
    command: str,
    session_factory: sessionmaker[Session],
    database_engine: Engine,
) -> None:
    async with build_client(session_factory) as client:
        await client.post("/alice/webhook", json=alice_request(1, new=True))
        prompted = (
            await client.post(
                "/alice/webhook",
                json=alice_request(1, session_id="moderation-return", new=True),
            )
        ).json()
        helped = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    session_id="moderation-return",
                    command=command,
                    session_state=prompted["session_state"],
                ),
            )
        ).json()

    assert "Шахматы с Юрой" in prompted["response"]["text"]
    assert "Чтобы услышать инструкцию" not in prompted["response"]["text"]
    assert "играете в шахматы голосом против компьютера" in helped["response"]["text"]
    assert "пешка е два е четыре" in helped["response"]["text"]
    assert "pending_action" not in helped["session_state"]
    assert helped["session_state"]["help"] == {"page": 0}
    assert games_count(database_engine) == 1


async def test_a_spoken_move_uses_the_real_router_and_response_composer(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        first = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        moved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="пешка е два е четыре",
                    state=first["user_state_update"],
                    session_state=first.get("session_state"),
                ),
            )
        ).json()

    assert moved["user_state_update"]["revision"] > first["user_state_update"]["revision"]
    assert "Ваш ход: пешка e2 e4" in moved["response"]["text"]
    assert "Мой ход" in moved["response"]["text"]
    assert moved["session_state"]["last_heard"] == "пешка е два е четыре"


async def test_a_split_move_survives_the_alice_state_round_trip(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        partial = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="пешка е два",
                    state=opened["user_state_update"],
                    session_state=opened.get("session_state"),
                ),
            )
        ).json()
        moved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="е четыре",
                    state=opened["user_state_update"],
                    session_state=partial["session_state"],
                ),
            )
        ).json()

    with session_scope(session_factory) as session:
        game = GameRepository(session).load(
            moved["user_state_update"]["game_id"],
            owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1"),
        )

    assert partial["session_state"]["clarification"] == {
        "heard": "пешка е два",
        "candidates": [],
        "scope": f"g:{opened['user_state_update']['game_id']}:1",
    }
    assert moved["user_state_update"]["revision"] > opened["user_state_update"]["revision"]
    assert game.moves[0] == "e2e4"


async def test_destructive_confirmation_survives_alice_session_state(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        first = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        asked = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="сдаюсь",
                    state=first["user_state_update"],
                    session_state=first.get("session_state"),
                ),
            )
        ).json()
        confirmed = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="да",
                    state=first["user_state_update"],
                    session_state=asked["session_state"],
                ),
            )
        ).json()

    assert asked["session_state"]["pending_action"]["kind"] == "resign"
    assert "действительно" in asked["response"]["text"]
    assert "Партия окончена" in confirmed["response"]["text"]


async def test_a_confirmed_exit_closes_the_skill_across_alice_requests(
    session_factory: sessionmaker[Session],
) -> None:
    """The question is asked in one request and answered in the next."""
    async with build_client(session_factory) as client:
        first = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        asked = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="я хочу выйти",
                    state=first["user_state_update"],
                    session_state=first.get("session_state"),
                ),
            )
        ).json()
        left = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="да",
                    state=first["user_state_update"],
                    session_state=asked["session_state"],
                ),
            )
        ).json()

    assert asked["session_state"]["pending_action"]["kind"] == "exit_confirm"
    assert asked["response"]["end_session"] is False
    assert "Выйти из навыка" in asked["response"]["text"]
    assert left["response"]["end_session"] is True
    assert "До свидания" in left["response"]["text"]


async def test_slow_repeat_survives_alice_session_state(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        first = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        repeated = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="повтори медленно",
                    state=first["user_state_update"],
                    session_state=first["session_state"],
                ),
            )
        ).json()

    assert first["session_state"]["last_reply"]
    assert repeated["response"]["text"].startswith("Повторяю:")
    assert repeated["response"]["tts"].startswith("Повторяю медленно.")


async def test_long_practice_puzzle_repeat_survives_alice_session_state(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import random

    from yura_chess.domain.puzzle import catalogue
    from yura_chess.presentation.move_speech import SQUARE_PATTERN

    dense = next(puzzle for puzzle in catalogue() if puzzle.id == "00Rue")
    monkeypatch.setattr(random.Random, "choice", lambda self, seq: dense if dense in seq else seq[0])

    async with build_client(session_factory) as client:
        started = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        opened = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="дай мне пожалуйста следующую задачу на вилку чтобы еще немного потренироваться",
                    state=started["user_state_update"],
                    session_state=started["session_state"],
                ),
            )
        ).json()
        assert opened["session_state"].get("last_reply")
        assert len(json.dumps(opened["session_state"], ensure_ascii=False).encode("utf-8")) <= STATE_LIMIT_BYTES

        user_state = opened.get("user_state_update") or started["user_state_update"]
        repeated = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="повтори",
                    state=user_state,
                    session_state=opened["session_state"],
                ),
            )
        ).json()
        slow = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    4,
                    command="повтори медленно",
                    state=user_state,
                    session_state=repeated["session_state"],
                ),
            )
        ).json()
        fallback = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    5,
                    command="повтори",
                    state=user_state,
                    session_state={k: v for k, v in opened["session_state"].items() if k != "last_reply"},
                ),
            )
        ).json()

    assert "У " in repeated["response"]["text"]
    assert not SQUARE_PATTERN.search(repeated["response"]["tts"])
    assert slow["response"]["tts"].startswith("Повторяю медленно.")
    assert not SQUARE_PATTERN.search(slow["response"]["tts"])
    assert "У " in fallback["response"]["text"]
    assert "Пока нечего повторять" not in fallback["response"]["text"]


async def test_side_by_side_game_position_and_hidden_screen_keep_last_reply_within_state_limit(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        started = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        user_state = started["user_state_update"]
        hidden = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="скрой доску",
                    state=user_state,
                    session_state=started["session_state"],
                ),
            )
        ).json()
        screen = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="плохо вижу доску",
                    state=user_state,
                    session_state=hidden["session_state"],
                ),
            )
        ).json()
        second = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    4,
                    command="дальше",
                    state=user_state,
                    session_state=screen["session_state"],
                ),
            )
        ).json()
        whole = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    5,
                    command="расположение всех фигур",
                    state=user_state,
                    session_state=second["session_state"],
                ),
            )
        ).json()
        repeated = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    6,
                    command="повтори",
                    state=user_state,
                    session_state=whole["session_state"],
                ),
            )
        ).json()

    for body in (screen, second, whole):
        assert body["session_state"].get("last_reply")
        assert len(json.dumps(body["session_state"], ensure_ascii=False).encode("utf-8")) <= STATE_LIMIT_BYTES
    assert screen["session_state"]["position_page"] == 1
    assert screen["response"]["text"].startswith("Доска на экране сейчас скрыта.")
    assert "У белых:" in screen["response"]["text"]
    assert second["session_state"]["position_page"] == 2
    assert second["response"]["text"].startswith("У черных:")
    assert whole["session_state"]["position_page"] == 2
    assert "У белых:" in whole["response"]["text"] and "У черных:" in whole["response"]["text"]
    assert repeated["response"]["text"] == whole["response"]["text"]
    assert repeated["response"]["tts"] == whole["response"]["tts"]


async def test_the_help_menu_and_the_full_catalogue_survive_alice_session_state(
    session_factory: sessionmaker[Session],
    database_engine: Engine,
) -> None:
    async with build_client(session_factory) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        menu = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="справка",
                    state=opened["user_state_update"],
                    session_state=opened.get("session_state"),
                ),
            )
        ).json()
        catalogue = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="дальше",
                    state=opened["user_state_update"],
                    session_state=menu["session_state"],
                ),
            )
        ).json()
        second_page = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    4,
                    command="дальше",
                    state=opened["user_state_update"],
                    session_state=catalogue["session_state"],
                ),
            )
        ).json()

    # The open menu is state with no topic yet, which is what makes «дальше» read
    # the whole catalogue instead of the board.
    assert menu["session_state"]["help"] == {"page": 0}
    assert "Разделы справки" in menu["response"]["text"]
    assert catalogue["session_state"]["help"] == {"topic": "all", "page": 0}
    assert second_page["session_state"]["help"] == {"topic": "all", "page": 1}
    # Reading help changes nothing about the game: no durable state update at all.
    assert "user_state_update" not in second_page
    assert second_page["session_state"]["revision"] == opened["user_state_update"]["revision"]
    assert games_count(database_engine) == 1


async def test_a_help_topic_is_paged_and_then_cleared_by_the_next_command(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        topic = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="справка про партию",
                    state=opened["user_state_update"],
                    session_state=opened.get("session_state"),
                ),
            )
        ).json()
        paged = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="дальше",
                    state=opened["user_state_update"],
                    session_state=topic["session_state"],
                ),
            )
        ).json()
        closed = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    4,
                    command="выйти из справки",
                    state=opened["user_state_update"],
                    session_state=paged["session_state"],
                ),
            )
        ).json()
        after = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    5,
                    command="дальше",
                    state=opened["user_state_update"],
                    session_state=closed["session_state"],
                ),
            )
        ).json()

    assert topic["session_state"]["help"] == {"topic": "game", "page": 0}
    assert paged["session_state"]["help"] == {"topic": "game", "page": 1}
    assert "help" not in closed["session_state"]
    # With help closed «дальше» is board pagination again, not help navigation.
    assert "help" not in after["session_state"]
    assert "Раздел" not in after["response"]["text"]


async def test_a_corrupted_help_state_is_ignored_and_an_out_of_range_page_is_clamped(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        session_state = dict(opened.get("session_state") or {})
        session_state["help"] = {"topic": "no-such-topic", "page": 999}
        answered = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="дальше",
                    state=opened["user_state_update"],
                    session_state=session_state,
                ),
            )
        ).json()

        session_state["help"] = {"topic": "game", "page": 999}
        clamped = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="дальше",
                    state=opened["user_state_update"],
                    session_state=session_state,
                ),
            )
        ).json()

    assert answered.get("session_state", {}).get("help") is None
    assert "Раздел" not in answered["response"]["text"]
    # A page past the end of a real topic is pulled back to the last one.
    assert clamped["session_state"]["help"] == {"topic": "game", "page": 2}


async def test_a_help_answer_stays_inside_the_platform_limits_without_a_screen(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        catalogue = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="все команды",
                    state=opened["user_state_update"],
                    session_state=opened.get("session_state"),
                ),
            )
        ).json()

    body = catalogue["response"]
    assert len(body["text"]) <= TEXT_LIMIT
    assert len(body.get("tts") or "") <= TTS_LIMIT
    assert len(json.dumps(catalogue["session_state"], ensure_ascii=False).encode("utf-8")) <= STATE_LIMIT_BYTES
    # Nothing the player needs may live only on a screen.
    assert body.get("card") is None
    assert "Раздел «правила»" in body["text"]
    assert "Цель игры — поставить мат королю соперника" in body["text"]


@pytest.mark.parametrize(
    "directive",
    ['<speaker audio="dialogs-upload/1234-abcd/5678-efgh.opus">', PAUSE_MARKUP.strip()],
)
def test_clipping_the_pronunciation_never_leaves_half_a_directive_behind(directive: str) -> None:
    """Alice reads a broken tag or pause aloud, so an over-long answer drops it whole."""
    overflowing = "а" * (TTS_LIMIT - len(directive) // 2) + directive + " Мой ход."

    clipped = _clip_tts(overflowing)

    assert len(clipped) <= TTS_LIMIT
    assert clipped == "а" * (TTS_LIMIT - len(directive) // 2) + "…"
    assert _clip_tts(directive + " Мой ход.") == directive + " Мой ход."


def test_review_prompt_is_preserved_at_alice_text_and_tts_limits() -> None:
    response = AliceResponse(
        response=ResponseBody(text="т" * TEXT_LIMIT, tts="с" * TTS_LIMIT),
        version="1.0",
    )

    prompted = _attach_review_prompt(response)

    assert len(prompted.response.text) <= TEXT_LIMIT
    assert len(prompted.response.tts or "") <= TTS_LIMIT
    assert prompted.response.text.endswith(REVIEW_PROMPT_TEXT)
    assert (prompted.response.tts or "").endswith(REVIEW_PROMPT.spoken())


async def test_a_foreign_game_id_reveals_nothing_and_never_touches_that_game(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        owned = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        foreign = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    session_id="session-b",
                    user_id=USER_B,
                    state=owned["user_state_update"],
                ),
            )
        ).json()

    assert foreign["user_state_update"]["game_id"] != owned["user_state_update"]["game_id"]
    # The intruder gets a fresh game of their own, and A's game is untouched.
    assert foreign["user_state_update"]["revision"] == owned["user_state_update"]["revision"]


async def test_a_corrupted_state_falls_back_to_a_new_game(session_factory: sessionmaker[Session]) -> None:
    async with build_client(session_factory) as client:
        response = await client.post(
            "/alice/webhook",
            json=alice_request(1, state={"game_id": "not-a-real-game", "revision": 99}),
        )

    assert response.status_code == 200
    assert response.json()["user_state_update"]["game_id"] != "not-a-real-game"


async def test_an_exact_redelivery_replays_the_stored_answer(
    session_factory: sessionmaker[Session],
    database_engine: Engine,
) -> None:
    engine = FakeEngine()
    async with build_client(session_factory) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
    payload = alice_request(
        2,
        command="пешка е два е четыре",
        state=opened["user_state_update"],
        session_state=opened.get("session_state"),
    )
    async with build_client(session_factory, engine) as client:
        first = (await client.post("/alice/webhook", json=payload)).json()
        second = (await client.post("/alice/webhook", json=payload)).json()

    assert first == second
    assert games_count(database_engine) == 1
    assert engine.searches == 1


async def test_a_reused_replay_key_with_another_command_is_rejected_without_changing_the_game(
    session_factory: sessionmaker[Session],
    database_engine: Engine,
) -> None:
    engine = FakeEngine()
    async with build_client(session_factory, engine) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        original = alice_request(
            2,
            command="пешка е два е четыре",
            state=opened["user_state_update"],
            session_state=opened.get("session_state"),
        )
        await client.post("/alice/webhook", json=original)
        conflict_payload = alice_request(
            2,
            command="сдаюсь",
            state=opened["user_state_update"],
            session_state=opened.get("session_state"),
        )
        conflict = await client.post("/alice/webhook", json=conflict_payload)

    assert conflict.status_code == 200
    assert conflict.json()["response"]["text"] == "Не расслышал. Повторите, пожалуйста."
    assert conflict.json().get("user_state_update") is None
    assert games_count(database_engine) == 1
    assert engine.searches == 1


async def test_a_conversation_only_answer_replays_after_the_board_changes(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        query = alice_request(
            2,
            command="что на эф три",
            state=opened["user_state_update"],
            session_state=opened.get("session_state"),
        )
        first = (await client.post("/alice/webhook", json=query)).json()
        moved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="пешка е два е четыре",
                    state=opened["user_state_update"],
                    session_state=first.get("session_state"),
                ),
            )
        ).json()
        replayed = (await client.post("/alice/webhook", json=query)).json()

    assert moved["user_state_update"]["revision"] > opened["user_state_update"]["revision"]
    assert replayed == first


async def test_a_timed_out_move_retries_before_the_router_can_reinterpret_it(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
    move = alice_request(
        2,
        command="пешка е два е четыре",
        state=opened["user_state_update"],
        session_state=opened.get("session_state"),
    )

    async with build_client(session_factory, FakeEngine(delay=1.0), deadline=0.05) as client:
        timed_out = (await client.post("/alice/webhook", json=move)).json()
    fast_engine = FakeEngine()
    async with build_client(session_factory, fast_engine) as client:
        resumed = (await client.post("/alice/webhook", json=move)).json()

    assert timed_out.get("user_state_update") is None
    assert "Ваш ход: пешка e2 e4" in resumed["response"]["text"]
    assert resumed["user_state_update"]["revision"] == 3
    assert fast_engine.searches == 1


async def test_parallel_requests_for_one_game_leave_it_consistent(
    session_factory: sessionmaker[Session],
    database_engine: Engine,
) -> None:
    async with build_client(session_factory) as client:
        state = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()["user_state_update"]
        responses = await asyncio.gather(
            client.post("/alice/webhook", json=alice_request(2, state=state)),
            client.post("/alice/webhook", json=alice_request(3, state=state)),
        )

    assert [response.status_code for response in responses] == [200, 200]
    ids = {response.json()["user_state_update"]["game_id"] for response in responses}
    assert ids == {state["game_id"]}
    assert games_count(database_engine) == 1


async def test_independent_users_get_independent_games(
    session_factory: sessionmaker[Session],
    database_engine: Engine,
) -> None:
    async with build_client(session_factory) as client:
        a = (await client.post("/alice/webhook", json=alice_request(1, new=True, user_id=USER_A))).json()
        b = (
            await client.post(
                "/alice/webhook",
                json=alice_request(1, session_id="session-b", new=True, user_id=USER_B),
            )
        ).json()

    assert a["user_state_update"]["game_id"] != b["user_state_update"]["game_id"]
    assert games_count(database_engine) == 2


async def test_an_unidentified_request_gets_no_game_and_no_state(
    session_factory: sessionmaker[Session],
    database_engine: Engine,
) -> None:
    payload = alice_request(1, new=True, user_id=None)
    del payload["session"]["application"]

    async with build_client(session_factory) as client:
        response = await client.post("/alice/webhook", json=payload)

    assert response.status_code == 200
    assert response.json().get("user_state_update") is None
    assert games_count(database_engine) == 0


async def test_an_invalid_protocol_payload_is_rejected(session_factory: sessionmaker[Session]) -> None:
    async with build_client(session_factory) as client:
        response = await client.post("/alice/webhook", json={"version": "1.0"})

    assert response.status_code == 422


async def test_a_slow_turn_answers_within_the_deadline(session_factory: sessionmaker[Session]) -> None:
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, None)
    with session_scope(session_factory) as session:
        repository = GameRepository(session)
        state = repository.create_game(owner, PlayerColor.WHITE)
        # After the player's move the engine owes a reply, so the search runs.
        state = repository.append_moves(state.id, owner, state.revision, ("e2e4",))
        game_id = state.id

    engine = FakeEngine(delay=1.0)
    async with build_client(session_factory, engine, deadline=0.2) as client:
        response = await client.post(
            "/alice/webhook",
            json=alice_request(1, state={"game_id": game_id, "revision": state.revision}),
        )

    assert response.status_code == 200
    # No state is promised for an answer the skill could not finish.
    assert response.json().get("user_state_update") is None


def test_screen_support_is_read_from_the_interfaces() -> None:
    assert AliceRequest.model_validate(alice_request(1, screen=True)).has_screen is True
    assert AliceRequest.model_validate(alice_request(1)).has_screen is False


def test_the_owner_key_is_pseudonymous_and_scoped() -> None:
    salt = SecretStr("salt")
    key = owner_key(salt, USER_A, "device-1")

    assert len(key) == 64
    assert USER_A not in key
    # The account wins over the device, and the two namespaces never collide.
    assert key != owner_key(salt, None, "device-1")
    assert key != owner_key(SecretStr("other"), USER_A, None)
    assert owner_key(salt, None, USER_A) != key

    with pytest.raises(UnidentifiedRequestError):
        owner_key(salt, None, None)


def test_deployed_smoke_identifiers_are_separated_from_real_traffic() -> None:
    assert traffic_source("deployed-user-123", "deployed-456") == "test"
    assert traffic_source("deployed-moderator-123", "return-456") == "test"
    assert traffic_source(USER_A, "monitor-session", "ping") == "test"
    assert traffic_source(USER_A, "ordinary-yandex-session") == "real"


def test_a_player_cannot_mark_their_own_traffic_as_synthetic() -> None:
    """Alice picks these session ids and a player speaks these words; test games get purged."""
    assert traffic_source(USER_A, "first-visit") == "real"
    assert traffic_source(USER_A, "return-456") == "real"
    assert traffic_source(USER_A, "ordinary-session", "тест") == "real"
    assert traffic_source(USER_A, "ordinary-session", "test") == "real"


async def test_monitor_ping_does_not_create_a_game(session_factory: sessionmaker[Session]) -> None:
    async with build_client(session_factory) as client:
        response = await client.post("/alice/webhook", json=alice_request(1, command="ping", new=True))

    assert response.status_code == 200
    assert response.json()["response"]["text"] == "pong"
    with session_scope(session_factory) as session:
        assert GameRepository(session).find_latest(owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, None)) is None


async def test_exit_command_ends_the_alice_session(session_factory: sessionmaker[Session]) -> None:
    async with build_client(session_factory) as client:
        response = await client.post("/alice/webhook", json=alice_request(1, command="выключи навык"))

    assert response.status_code == 200
    assert response.json()["response"]["end_session"] is True


async def test_a_help_card_is_optional_and_the_voice_answer_is_unchanged(
    session_factory: sessionmaker[Session],
) -> None:
    """Screen and no-screen answers say the same thing; only the card differs."""
    async with build_client(session_factory) as client:
        spoken = (await client.post("/alice/webhook", json=alice_request(1, command="справка"))).json()
        shown = (
            await client.post(
                "/alice/webhook",
                json=alice_request(1, session_id="session-2", command="справка", screen=True),
            )
        ).json()

    assert spoken["response"].get("card") is None
    assert shown["response"]["text"] == spoken["response"]["text"]
    card = shown["response"]["card"]
    assert card["type"] == "ItemsList"
    assert card["header"]["text"] == "Справка"
    assert 1 <= len(card["items"]) <= CARD_ITEMS_LIMIT
    titles = [title for item in card["items"] for title in re.findall(r"«([^»]+)»", item["description"])]
    spoken_text = spoken["response"]["text"].casefold()
    assert titles
    assert all(title.casefold() in spoken_text for title in titles)


def test_the_stuck_count_survives_the_session_state_and_a_tampered_one_is_dropped() -> None:
    sent = _session_state_update(ConversationState(game_id="game-1", revision=2, stuck_turns=1))
    restored = _conversation_state(
        AliceRequest.model_validate(alice_request(2, session_state=sent.model_dump(exclude_none=True)))
    )
    tampered = [
        _conversation_state(
            AliceRequest.model_validate(alice_request(3, session_state={"game_id": "game-1", "stuck_turns": value}))
        ).stuck_turns
        for value in (99, -1, True, "1")
    ]

    assert restored.stuck_turns == 1
    assert tampered == [0, 0, 0, 0]


def test_the_review_page_flag_survives_the_alice_session_state() -> None:
    """«дальше» keeps turning the review's pages after a round trip through Alice."""
    sent = _session_state_update(ConversationState(game_id="game-1", revision=2, reviewing=True))
    payload = alice_request(2, session_state=sent.model_dump(exclude_none=True))

    restored = _conversation_state(AliceRequest.model_validate(payload))

    assert sent.reviewing is True
    assert restored.reviewing is True
    assert _conversation_state(AliceRequest.model_validate(alice_request(3))).reviewing is False


@pytest.mark.parametrize(
    "pending",
    [
        PendingAction(CommandKind.NEW_GAME, "новая игра"),
        PendingAction(CommandKind.RESIGN, "сдаюсь"),
        PendingAction(CommandKind.CONTINUE, "продолжить"),
        PendingAction(CommandKind.REMATCH, "реванш", rematch=RematchRequest(RematchColor.SWAP, harder=True)),
        PendingAction(CommandKind.REVIEW, "сыграть заново", review=ReviewRequest(ReviewQuestion.REPLAY_POSITION)),
        PendingAction(CommandKind.PUZZLE, ""),
        PendingAction(CommandKind.EXIT_CONFIRM, "я хочу выйти"),
        PendingAction(
            CommandKind.TRAINING,
            "хорошие ходы",
            training=TrainingRequest(TrainingQuestion.CANDIDATES),
        ),
        PendingAction(
            CommandKind.TRAINING,
            "что будет если конь эф три",
            training=TrainingRequest(TrainingQuestion.PREVIEW, move_text="конь эф три"),
        ),
    ],
)
def test_a_confirmation_comes_back_as_the_very_action_it_was_asked_about(pending: PendingAction) -> None:
    """«да» must confirm the question the player heard, not a different one."""
    sent = _session_state_update(ConversationState(pending_action=pending))
    payload = alice_request(2, session_state=sent.model_dump(exclude_none=True))

    restored = _conversation_state(AliceRequest.model_validate(payload))

    assert restored.pending_action == pending


def test_an_unknown_pending_kind_is_dropped_rather_than_read_as_another_action() -> None:
    payload = alice_request(2, session_state={"pending_action": {"kind": "не команда", "utterance": "да"}})

    assert _conversation_state(AliceRequest.model_validate(payload)).pending_action is None


def test_live_confirmations_are_signed_for_the_exact_next_message() -> None:
    salt = SecretStr(TEST_IDENTITY_SALT)
    pending = PendingAction(CommandKind.RESIGN, "сдаюсь")
    prompt = AliceRequest.model_validate(alice_request(1))
    sent = _session_state_update(ConversationState(pending_action=pending), prompt, salt)
    state = sent.model_dump(exclude_none=True)

    confirmed = AliceRequest.model_validate(alice_request(2, session_state=state))
    assert _conversation_state(confirmed, salt).pending_action == pending

    state["pending_action"]["utterance"] = "новая игра"
    tampered = AliceRequest.model_validate(alice_request(2, session_state=state))
    assert _conversation_state(tampered, salt).pending_action is None

    stale = AliceRequest.model_validate(alice_request(3, session_state=sent.model_dump(exclude_none=True)))
    assert _conversation_state(stale, salt).pending_action is None


def test_a_confirmation_signed_without_the_trainer_field_still_verifies() -> None:
    """A pending action issued by a build that had no training field must survive this one."""
    salt = SecretStr(TEST_IDENTITY_SALT)
    pending = PendingAction(CommandKind.RESIGN, "сдаюсь")
    legacy_body = json.dumps(
        {
            "kind": "resign",
            "utterance": "сдаюсь",
            "rematch": None,
            "review": None,
            "session_id": "session-1",
            "expected_message_id": 2,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    legacy_signature = hmac.new(
        TEST_IDENTITY_SALT.encode("utf-8"),
        legacy_body.encode("utf-8"),
        sha256,
    ).hexdigest()
    state = {
        "pending_action": {
            "kind": "resign",
            "utterance": "сдаюсь",
            "expected_message_id": 2,
            "signature": legacy_signature,
        }
    }

    confirmed = AliceRequest.model_validate(alice_request(2, session_state=state))

    assert _conversation_state(confirmed, salt).pending_action == pending


def test_a_signed_trainer_question_cannot_be_swapped_for_another_one() -> None:
    salt = SecretStr(TEST_IDENTITY_SALT)
    pending = PendingAction(
        CommandKind.TRAINING,
        "хорошие ходы",
        training=TrainingRequest(TrainingQuestion.CANDIDATES),
    )
    prompt = AliceRequest.model_validate(alice_request(1))
    sent = _session_state_update(ConversationState(pending_action=pending), prompt, salt)
    state = sent.model_dump(exclude_none=True)

    confirmed = AliceRequest.model_validate(alice_request(2, session_state=state))
    assert _conversation_state(confirmed, salt).pending_action == pending

    state["pending_action"]["training"]["question"] = TrainingQuestion.HINT.value
    tampered = AliceRequest.model_validate(alice_request(2, session_state=state))
    assert _conversation_state(tampered, salt).pending_action is None


def test_no_durable_identifier_other_than_the_game_reaches_the_client() -> None:
    """The review and the puzzle attempt stay server-side; only the game is claimed."""
    sent = _session_state_update(ConversationState(game_id="game-1", revision=2, reviewing=True, position_page=1))

    assert set(sent.model_dump(exclude_none=True)) <= {
        "game_id",
        "revision",
        "last_heard",
        "last_reply",
        "clarification",
        "pending_action",
        "position_page",
        "help",
        "reviewing",
        "stuck_turns",
    }


def test_the_session_state_is_kept_inside_the_platform_limit() -> None:
    """A worst-case dialog drops what can be repeated, never the game it is about."""
    state = ConversationState(
        game_id="1" * 36,
        revision=99,
        last_heard="я" * 255,
        last_reply="я" * 512,
        clarification=PendingClarification("я" * 255, tuple(f"кандидат-{index}" for index in range(16))),
        pending_action=PendingAction(CommandKind.NEW_GAME, "я" * 255),
        position_page=3,
        help=HelpState(topic=HelpTopic.ALL, page=2),
        reviewing=True,
    )

    trimmed = _session_state_update(state)

    assert len(trimmed.model_dump_json(exclude_none=True).encode("utf-8")) <= STATE_LIMIT_BYTES
    assert trimmed.game_id == state.game_id
    assert trimmed.revision == state.revision
    assert trimmed.reviewing is True
    # What was dropped is exactly what the next request can be told again.
    assert trimmed.last_reply is None


def test_multibyte_last_heard_can_never_overflow_session_state() -> None:
    state = ConversationState(
        game_id="1" * 36,
        revision=99,
        last_heard="😀" * 255,
        last_reply="я" * 512,
        clarification=PendingClarification("я" * 255, ("к" * 100,) * 16),
        pending_action=PendingAction(CommandKind.NEW_GAME, "я" * 255),
        position_page=3,
        help=HelpState(topic=HelpTopic.ALL, page=2),
        reviewing=True,
    )

    trimmed = _session_state_update(state)

    assert len(trimmed.model_dump_json(exclude_none=True).encode("utf-8")) <= STATE_LIMIT_BYTES
    assert trimmed.game_id == state.game_id


def test_clarification_candidates_are_bounded_before_round_trip() -> None:
    sent = _session_state_update(ConversationState(clarification=PendingClarification("ход", ("к" * 100,))))
    payload = alice_request(2, session_state=sent.model_dump(exclude_none=True))

    restored = _conversation_state(AliceRequest.model_validate(payload))

    assert restored.clarification is not None
    assert restored.clarification.candidates == ("к" * 64,)


async def test_a_replay_cache_write_failure_does_not_discard_the_answer(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_store(*args: object, **kwargs: object) -> None:
        raise RuntimeError("cache unavailable")

    monkeypatch.setattr(ConversationService, "store_response_with_prompts", fail_store)
    async with build_client(session_factory) as client:
        response = await client.post("/alice/webhook", json=alice_request(1, command="новая игра"))

    assert response.status_code == 200
    assert "Новая партия" in response.json()["response"]["text"]


async def test_a_level_change_survives_a_lost_response_cache_write(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The outer cache is allowed to fail; the retry must still answer the change, not repeat it."""

    async def fail_store(*args: object, **kwargs: object) -> None:
        raise RuntimeError("cache unavailable")

    async with build_client(session_factory) as client:
        started = (await client.post("/alice/webhook", json=alice_request(1, command="новая игра уровень семь"))).json()
        monkeypatch.setattr(ConversationService, "store_response_with_prompts", fail_store)
        first = (
            await client.post(
                "/alice/webhook",
                json=alice_request(2, command="уровень двенадцать", state=started["user_state_update"]),
            )
        ).json()
        monkeypatch.undo()
        retry = (
            await client.post(
                "/alice/webhook",
                json=alice_request(2, command="уровень двенадцать", state=started["user_state_update"]),
            )
        ).json()

    assert first["response"]["text"] == "Установил уровень 12. Партия продолжается. Ваш ход."
    assert retry["response"]["text"] == first["response"]["text"]
    assert retry["session_state"] == first["session_state"]


async def test_a_revision_race_returns_a_spoken_retry_instead_of_http_500(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def conflict(*args: object, **kwargs: object):  # noqa: ANN202
        raise RevisionConflictError("lost race")

    monkeypatch.setattr(ConversationService, "handle", conflict)
    async with build_client(session_factory) as client:
        response = await client.post("/alice/webhook", json=alice_request(1, command="продолжаем"))

    assert response.status_code == 200
    assert "Повторите" in response.json()["response"]["text"]


async def test_practice_solve_nudges_daily_once_and_repeat_slow_works_without_a_game(
    session_factory: sessionmaker[Session],
) -> None:
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    with session_scope(session_factory) as session:
        PuzzleRepository(session).start_attempt(owner, "001cr")

    async with build_client(session_factory) as client:
        solved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(1, command="слон д семь е восемь", screen=True),
            )
        ).json()
        repeated = (
            await client.post(
                "/alice/webhook",
                json=alice_request(2, command="повтори ответ", session_state=solved["session_state"], screen=True),
            )
        ).json()
        # Reveal on a second practice puzzle never nudges.
        opened2 = (
            await client.post(
                "/alice/webhook",
                json=alice_request(3, command="дай задачу", session_state=repeated["session_state"], screen=True),
            )
        ).json()
        revealed = (
            await client.post(
                "/alice/webhook",
                json=alice_request(4, command="не знаю", session_state=opened2["session_state"], screen=True),
            )
        ).json()
        confirmed = (
            await client.post(
                "/alice/webhook",
                json=alice_request(5, command="да", session_state=revealed["session_state"], screen=True),
            )
        ).json()

    assert (
        "Для тренировки скажите «следующая задача», а для мата в один ход — «задача дня»." in solved["response"]["text"]
    )
    assert solved["response"]["buttons"] == [{"title": DAILY_BUTTON_TITLE, "hide": True}]
    assert "задача дня" in repeated["response"]["text"]
    assert "buttons" not in repeated["response"]
    assert "Показать решение задачи?" in revealed["response"]["text"]
    assert "задача дня" not in revealed["response"]["text"]
    assert "buttons" not in revealed["response"]
    assert confirmed["response"]["text"].startswith("Решение:")
    assert "задача дня" not in confirmed["response"]["text"]
    assert "buttons" not in confirmed["response"]
    with session_scope(session_factory) as session:
        marked = session.scalars(
            select(UsageRequestRow).where(UsageRequestRow.daily_prompt_kind == "practice_solved")
        ).all()
        assert len(marked) == 1


async def test_clean_daily_solve_offers_training_bridge_only_when_review_does_not_win(
    session_factory: sessionmaker[Session],
) -> None:
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    async with build_client(session_factory) as client:
        opened = (
            await client.post("/alice/webhook", json=alice_request(1, command="задача дня", new=True, screen=True))
        ).json()
        open_puzzle = await PuzzleService(session_factory).find_open(owner)
        assert open_puzzle is not None
        expected = open_puzzle.expected
        move_cmd = f"{expected[:2]} {expected[2:4]}"
        solved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(2, command=move_cmd, session_state=opened["session_state"], screen=True),
            )
        ).json()

    assert "Для тренировки скажите «следующая задача»." in solved["response"]["text"]
    assert "buttons" not in solved["response"]
    with session_scope(session_factory) as session:
        marked = session.scalars(select(UsageRequestRow).where(UsageRequestRow.daily_prompt_kind.is_not(None))).all()
        assert marked == []


async def test_daily_solve_suppresses_training_bridge_when_review_prompt_wins(
    session_factory: sessionmaker[Session],
) -> None:
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    with session_scope(session_factory) as session:
        session.add(PuzzleProfileRow(owner_key=owner, clean_streak=3))
        session.flush()
    async with build_client(session_factory) as client:
        opened = (
            await client.post("/alice/webhook", json=alice_request(1, command="задача дня", new=True, screen=True))
        ).json()
        open_puzzle = await PuzzleService(session_factory).find_open(owner)
        assert open_puzzle is not None
        expected = open_puzzle.expected
        solved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command=f"{expected[:2]} {expected[2:4]}",
                    session_state=opened["session_state"],
                    screen=True,
                ),
            )
        ).json()

    assert REVIEW_PROMPT_TEXT in solved["response"]["text"]
    assert "Для тренировки скажите «следующая задача»." not in solved["response"]["text"]
    assert solved["response"]["buttons"][0]["title"] == REVIEW_BUTTON_TITLE


async def test_returning_idle_without_game_starts_playable_game_with_streak_copy(
    session_factory: sessionmaker[Session],
) -> None:
    from datetime import timedelta

    from yura_chess.application.puzzle_service import _daily_key, _moscow_day
    from yura_chess.domain.puzzle import PuzzleAttemptStatus

    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    yesterday_key = _daily_key(_moscow_day() - timedelta(days=1))
    with session_scope(session_factory) as session:
        repo = PuzzleRepository(session)
        attempt = repo.start_attempt(owner, yesterday_key, daily=True)
        repo.finish_attempt(
            owner,
            yesterday_key,
            attempt.revision,
            status=PuzzleAttemptStatus.SOLVED,
            profile=repo.load_profile(owner, for_update=True),
            daily_streak=3,
        )

    async with build_client(session_factory) as client:
        returned = (
            await client.post(
                "/alice/webhook", json=alice_request(1, session_id="return-no-game", new=True, screen=True)
            )
        ).json()
        moved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    session_id="return-no-game",
                    command="пешка е два е четыре",
                    state=returned["user_state_update"],
                    session_state=returned["session_state"],
                ),
            )
        ).json()

    assert "Назовите ход полностью" not in returned["response"]["text"]
    assert "Ходите или скажите «задача дня», чтобы продолжить серию." in returned["response"]["text"]
    assert returned["response"]["buttons"] == [{"title": DAILY_BUTTON_TITLE, "hide": True}]
    assert "Ваш ход: пешка e2 e4" in moved["response"]["text"]


@pytest.mark.parametrize("daily_status", ["solved", "failed"])
async def test_returning_greeting_substitutes_practice_command_when_daily_already_used_today(
    daily_status: str,
    session_factory: sessionmaker[Session],
) -> None:
    from yura_chess.application.puzzle_service import _daily_key, _moscow_day
    from yura_chess.domain.puzzle import PuzzleAttemptStatus

    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    today_key = _daily_key(_moscow_day())
    with session_scope(session_factory) as session:
        repo = PuzzleRepository(session)
        attempt = repo.start_attempt(owner, today_key, daily=True)
        repo.finish_attempt(
            owner,
            today_key,
            attempt.revision,
            status=PuzzleAttemptStatus(daily_status),
            profile=repo.load_profile(owner, for_update=True),
            daily_streak=1 if daily_status == "solved" else 0,
        )

    async with build_client(session_factory) as client:
        returned = (
            await client.post(
                "/alice/webhook", json=alice_request(1, session_id="return-after-daily", new=True, screen=True)
            )
        ).json()

    assert "Ходите или скажите «решить задачу»." in returned["response"]["text"]
    assert "задача дня" not in returned["response"]["text"]
    assert "следующая задача" not in returned["response"]["text"]
    assert "buttons" not in returned["response"]


@pytest.mark.parametrize(
    ("hints", "expected_clause"),
    [
        (0, "Ходите или скажите «задача дня», чтобы продолжить серию."),
        (1, "Ходите или скажите «задача дня»."),
    ],
)
async def test_abandoned_daily_uses_live_streak_not_stale_yesterday_streak(
    hints: int,
    expected_clause: str,
    session_factory: sessionmaker[Session],
) -> None:
    from datetime import timedelta

    from yura_chess.application.puzzle_service import _daily_key, _moscow_day
    from yura_chess.domain.puzzle import PuzzleAttemptStatus

    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    today = _moscow_day()
    yesterday_key = _daily_key(today - timedelta(days=1))
    today_key = _daily_key(today)
    with session_scope(session_factory) as session:
        repo = PuzzleRepository(session)
        prev = repo.start_attempt(owner, yesterday_key, daily=True)
        repo.finish_attempt(
            owner,
            yesterday_key,
            prev.revision,
            status=PuzzleAttemptStatus.SOLVED,
            profile=repo.load_profile(owner, for_update=True),
            daily_streak=3,
        )
        cur = repo.start_attempt(owner, today_key, daily=True)
        if hints:
            cur = repo.advance(owner, today_key, cur.revision, node=0, mistakes=0, hints=hints)
        repo.finish_attempt(
            owner,
            today_key,
            cur.revision,
            status=PuzzleAttemptStatus.ABANDONED,
            profile=repo.load_profile(owner, for_update=True),
            daily_streak=0,
        )

    async with build_client(session_factory) as client:
        returned = (
            await client.post(
                "/alice/webhook",
                json=alice_request(1, session_id=f"return-abandoned-{hints}", new=True, screen=True),
            )
        ).json()

    assert expected_clause in returned["response"]["text"]
    assert returned["response"]["buttons"] == [{"title": DAILY_BUTTON_TITLE, "hide": True}]


async def test_returning_idle_with_finished_game_preserves_review_without_creating_throwaway_game(
    session_factory: sessionmaker[Session],
    database_engine: Engine,
) -> None:
    async with build_client(session_factory) as client:
        opened = (await client.post("/alice/webhook", json=alice_request(1, new=True))).json()
        moved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="пешка е два е четыре",
                    state=opened["user_state_update"],
                    session_state=opened["session_state"],
                ),
            )
        ).json()
        asked = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="сдаюсь",
                    state=moved["user_state_update"],
                    session_state=moved["session_state"],
                ),
            )
        ).json()
        await client.post(
            "/alice/webhook",
            json=alice_request(
                4,
                command="да",
                state=moved["user_state_update"],
                session_state=asked["session_state"],
            ),
        )
        # Clear daily nudge cap to verify returning_idle independently.
        owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
        with session_scope(session_factory) as session:
            session.get(UsageUserRow, owner).daily_nudge_day = None
        returned = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    1,
                    session_id="session-return",
                    new=True,
                    state=moved["user_state_update"],
                    screen=True,
                ),
            )
        ).json()
        reviewed = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    session_id="session-return",
                    command="покажи pgn",
                    state=moved["user_state_update"],
                    session_state=returned["session_state"],
                ),
            )
        ).json()

    assert games_count(database_engine) == 1
    assert "С возвращением в «Шахматы с Юрой»!" in returned["response"]["text"]
    assert "Здравствуйте" not in returned["response"]["text"]
    assert "разбери партию" in returned["response"]["text"]
    assert "задача дня" in returned["response"]["text"]
    assert returned["response"]["buttons"] == [{"title": DAILY_BUTTON_TITLE, "hide": True}]
    assert "1. e4" in reviewed["response"]["text"]


async def test_imperative_solve_clarifies_inside_open_puzzle_without_replacing_or_revealing(
    session_factory: sessionmaker[Session],
) -> None:
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    async with build_client(session_factory) as client:
        # Outside a puzzle, «реши задачу» opens a practice puzzle.
        started = (await client.post("/alice/webhook", json=alice_request(1, command="реши задачу", new=True))).json()
        first_open = await PuzzleService(session_factory).find_open(owner)
        assert first_open is not None

        # Inside a practice puzzle, «реши задачу» and «реши задачу дня» clarify with executable commands.
        clarify_practice = (
            await client.post(
                "/alice/webhook",
                json=alice_request(2, command="реши задачу", session_state=started["session_state"]),
            )
        ).json()
        clarify_daily = (
            await client.post(
                "/alice/webhook",
                json=alice_request(3, command="реши задачу дня", session_state=clarify_practice["session_state"]),
            )
        ).json()
        still_open = await PuzzleService(session_factory).find_open(owner)
        assert still_open is not None and still_open.attempt.puzzle_id == first_open.attempt.puzzle_id

        # Switch to daily puzzle and verify «реши задачу дня» does not trigger daily_retry or reveal.
        daily_started = (
            await client.post(
                "/alice/webhook",
                json=alice_request(4, command="задача дня", session_state=clarify_daily["session_state"]),
            )
        ).json()
        clarify_in_daily = (
            await client.post(
                "/alice/webhook",
                json=alice_request(5, command="реши задачу дня", session_state=daily_started["session_state"]),
            )
        ).json()

    assert "«подскажи»" in clarify_practice["response"]["text"]
    assert "«следующая задача»" in clarify_practice["response"]["text"]
    assert "Вы хотите" not in clarify_practice["response"]["text"]
    assert "«подскажи»" in clarify_daily["response"]["text"]
    assert "«задача дня»" in clarify_daily["response"]["text"]
    assert "Мы уже решаем задачу дня" in clarify_in_daily["response"]["text"]
    assert "«повтори задачу»" in clarify_in_daily["response"]["text"]
    assert "Решение:" not in clarify_in_daily["response"]["text"]


async def test_store_alice_response_never_overwrites_existing_winning_payload(
    session_factory: sessionmaker[Session],
) -> None:
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    ctx = RequestContext(
        skill_id="skill",
        session_id="race-session",
        message_id="1",
        fingerprint="a" * 64,
        is_new_session=False,
        traffic_source="real",
    )
    service = GameService(session_factory, FakeEngine())
    winner = await service.store_alice_response_with_prompts(owner, ctx, '{"winner":true}', None)
    rival = await service.store_alice_response_with_prompts(
        owner,
        ctx,
        '{"winner":false}',
        None,
        daily_nudge_payload='{"nudged":true}',
        daily_nudge_placement="game_over",
        today_msk=date(2026, 12, 25),
        today_daily_id="20261225:abc",
    )
    assert winner == '{"winner":true}'
    assert rival == '{"winner":true}'


@pytest.mark.parametrize("daily", [False, True])
async def test_replayed_puzzle_reply_preserves_variant_when_alice_cache_is_empty(
    daily: bool,
    session_factory: sessionmaker[Session],
) -> None:
    """Retry after PuzzleReply persisted but before Alice response cached must keep variant and claim once."""
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    async with build_client(session_factory) as client:
        if daily:
            opened = (
                await client.post("/alice/webhook", json=alice_request(1, command="задача дня", new=True, screen=True))
            ).json()
            current = await PuzzleService(session_factory).find_open(owner)
            assert current is not None
            move_cmd = f"{current.expected[:2]} {current.expected[2:4]}"
            session_state = opened["session_state"]
        else:
            with session_scope(session_factory) as session:
                PuzzleRepository(session).start_attempt(owner, "001cr")
            move_cmd = "слон д семь е восемь"
            session_state = None

        solve_payload = alice_request(2, command=move_cmd, session_state=session_state, screen=True)
        first = (await client.post("/alice/webhook", json=solve_payload)).json()
        # Simulate first delivery committing PuzzleReply + usage_requests, then losing Alice cache write.
        with session_scope(session_factory) as session:
            session.execute(text("UPDATE request_replays SET alice_response_payload = NULL"))
            session.execute(text("UPDATE usage_users SET daily_nudge_day = NULL, daily_nudge_ignored_streak = 0"))
            session.execute(text("UPDATE usage_requests SET daily_prompt_kind = NULL"))

        recovered = (await client.post("/alice/webhook", json=solve_payload)).json()
        cached_repeat = (await client.post("/alice/webhook", json=solve_payload)).json()

    assert recovered == first
    assert cached_repeat == recovered
    if daily:
        assert "Для тренировки скажите «следующая задача»." in recovered["response"]["text"]
        assert "buttons" not in recovered["response"]
    else:
        assert (
            "Для тренировки скажите «следующая задача», а для мата в один ход — «задача дня»."
            in (recovered["response"]["text"])
        )
        assert recovered["response"]["buttons"] == [{"title": DAILY_BUTTON_TITLE, "hide": True}]
        with session_scope(session_factory) as session:
            marked = session.scalars(
                select(UsageRequestRow).where(UsageRequestRow.daily_prompt_kind == "practice_solved")
            ).all()
            assert len(marked) == 1


async def test_delayed_db_does_not_block_event_loop_webhook_deadlines_or_engine_acquire(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled DB call on a worker thread must not stall loop timers or rival requests."""
    entered = Event()
    release = Event()
    original_get_replay = GameRepository.get_request_replay

    def slow_for_stalled_session(
        self: GameRepository,
        skill_id: str,
        session_id: str,
        message_id: str,
        fingerprint: str,
        owner: str,
    ):  # noqa: ANN202
        if session_id == "stalled-db-session":
            entered.set()
            release.wait(timeout=2.0)
        return original_get_replay(self, skill_id, session_id, message_id, fingerprint, owner)

    monkeypatch.setattr(GameRepository, "get_request_replay", slow_for_stalled_session)

    # Stockfish pool with 1 busy worker and a tight acquire timeout, run concurrently with the stalled DB call.
    worker_busy = Event()
    worker_release = Event()

    class BusyProcess:
        def best_move(self, board: chess.Board, search_time: float, *, level: int | None = None) -> str:
            worker_busy.set()
            worker_release.wait(timeout=2.0)
            return next(iter(board.legal_moves)).uci()

        def close(self) -> None:
            return None

    pool_settings = Settings(  # type: ignore[call-arg]
        environment="test",
        database_url=UNREACHABLE_DATABASE_URL,
        identity_salt=TEST_IDENTITY_SALT,
        engine_pool_size=1,
        engine_acquire_timeout_seconds=0.05,
        engine_move_deadline_seconds=0.5,
    )
    pool = StockfishPool(pool_settings, process_factory=lambda: BusyProcess())  # type: ignore[arg-type,return-value]
    await pool.start()

    max_tick_gap = 0.0
    stop_heartbeat = asyncio.Event()
    holder: asyncio.Task[str] | None = None

    async def heartbeat() -> None:
        nonlocal max_tick_gap
        last = monotonic()
        while not stop_heartbeat.is_set():
            await asyncio.sleep(0.01)
            now = monotonic()
            max_tick_gap = max(max_tick_gap, now - last)
            last = now

    try:
        async with build_client(session_factory, deadline=0.12) as client:
            beat = asyncio.create_task(heartbeat())
            stalled_started = monotonic()
            stalled_task = asyncio.create_task(
                client.post(
                    "/alice/webhook",
                    json=alice_request(1, session_id="stalled-db-session", user_id=USER_A, command="новая игра"),
                )
            )
            assert await asyncio.to_thread(entered.wait, 1.0)

            # While request A is blocked inside a worker thread DB call:
            # 1) A rival fast webhook completes immediately.
            fast_started = monotonic()
            fast_reply = await client.post(
                "/alice/webhook",
                json=alice_request(1, session_id="fast-session", user_id=USER_B, command="ping"),
            )
            fast_elapsed = monotonic() - fast_started

            # 2) Stockfish acquire timeout fires on time instead of starving behind the DB thread.
            holder = asyncio.create_task(pool.best_move(chess.Board(), search_time=0.5))
            assert await asyncio.to_thread(worker_busy.wait, 1.0)
            acquire_started = monotonic()
            with pytest.raises(EngineUnavailableError):
                await pool.best_move(chess.Board(), search_time=0.5)
            acquire_elapsed = monotonic() - acquire_started

            # 3) Request A's webhook deadline fires on time while the worker thread is still blocked.
            stalled_reply = await stalled_task
            stalled_elapsed = monotonic() - stalled_started

            stop_heartbeat.set()
            await beat
    finally:
        release.set()
        worker_release.set()
        if holder is not None:
            await asyncio.gather(holder, return_exceptions=True)
        await pool.stop()
        # Allow any released background threadpool call to settle cleanly before fixture teardown.
        await asyncio.to_thread(time.sleep, 0.05)

    assert fast_reply.status_code == 200
    assert fast_reply.json()["response"]["text"] == "pong"
    assert fast_elapsed < 0.1
    assert acquire_elapsed < 0.25
    assert stalled_reply.status_code == 200
    assert "чуть больше времени" in stalled_reply.json()["response"]["text"]
    assert stalled_elapsed < 0.35
    assert max_tick_gap < 0.15


class _RecordingBoardImages(BoardImageService):
    """Records every board card position hash rendered during a webhook turn."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        settings = Settings(  # type: ignore[call-arg]
            environment="test",
            database_url=UNREACHABLE_DATABASE_URL,
            identity_salt=TEST_IDENTITY_SALT,
        )
        self.rendered_hashes: list[str] = []
        super().__init__(session_factory, settings, uploader=lambda _png: "img-test")

    async def image_id_for(self, pos_hash: str, render, budget_seconds: float) -> str | None:  # noqa: ANN001
        self.rendered_hashes.append(pos_hash)
        return f"img-{len(self.rendered_hashes)}"


@pytest.mark.parametrize(
    "card_kind", ["board_move", "board_position", "pgn_short", "pgn_long", "puzzle_practice", "puzzle_daily"]
)
async def test_screen_cards_carry_no_information_absent_from_speech(
    card_kind: str,
    session_factory: sessionmaker[Session],
) -> None:
    """Product invariant 6: every card type reflects only what speech already conveys.

    Screen-only `ResponseButton` links/chips (e.g. review URL button, daily quick button)
    are explicitly exempted as screen affordances; their spoken instruction remains in speech.
    """
    owner_screen = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    images = _RecordingBoardImages(session_factory)
    async with build_client(session_factory, engine=FakeEngine(), board_images=images) as client:
        if card_kind in {"board_move", "board_position"}:
            started_screen = (
                await client.post(
                    "/alice/webhook", json=alice_request(1, session_id="s-scr", user_id=USER_A, new=True, screen=True)
                )
            ).json()
            started_voice = (
                await client.post(
                    "/alice/webhook", json=alice_request(1, session_id="s-voi", user_id=USER_B, new=True, screen=False)
                )
            ).json()
            images.rendered_hashes.clear()
            moved_screen = (
                await client.post(
                    "/alice/webhook",
                    json=alice_request(
                        2,
                        session_id="s-scr",
                        user_id=USER_A,
                        command="пешка е два е четыре",
                        state=started_screen["user_state_update"],
                        session_state=started_screen["session_state"],
                        screen=True,
                    ),
                )
            ).json()
            moved_voice = (
                await client.post(
                    "/alice/webhook",
                    json=alice_request(
                        2,
                        session_id="s-voi",
                        user_id=USER_B,
                        command="пешка е два е четыре",
                        state=started_voice["user_state_update"],
                        session_state=started_voice["session_state"],
                        screen=False,
                    ),
                )
            ).json()
            if card_kind == "board_move":
                shown, spoken = moved_screen, moved_voice
            else:
                images.rendered_hashes.clear()
                shown = (
                    await client.post(
                        "/alice/webhook",
                        json=alice_request(
                            3,
                            session_id="s-scr",
                            user_id=USER_A,
                            command="какая позиция",
                            state=moved_screen["user_state_update"],
                            session_state=moved_screen["session_state"],
                            screen=True,
                        ),
                    )
                ).json()
                spoken = (
                    await client.post(
                        "/alice/webhook",
                        json=alice_request(
                            3,
                            session_id="s-voi",
                            user_id=USER_B,
                            command="какая позиция",
                            state=moved_voice["user_state_update"],
                            session_state=moved_voice["session_state"],
                            screen=False,
                        ),
                    )
                ).json()
            assert shown["response"]["text"] == spoken["response"]["text"]
            assert spoken["response"].get("card") is None
            card = shown["response"]["card"]
            assert card["type"] == "BigImage"
            assert card["title"] == "Ваш ход"
            with session_scope(session_factory) as session:
                state = GameRepository(session).load(moved_screen["user_state_update"]["game_id"], owner_screen)
            expected_board = state.board()
            expected_hash = position_hash(expected_board, PlayerColor.WHITE, state.moves[-1])
            assert images.rendered_hashes == [expected_hash]
            # The spoken reply names the exact moves (or position) the card displays.
            if card_kind == "board_move":
                assert "e2 e4" in spoken["response"]["text"]
                assert f"{state.moves[-1][:2]} {state.moves[-1][2:4]}" in spoken["response"]["text"]
            else:
                assert "У белых:" in spoken["response"]["text"]
                assert "ладьи a1, h1" in spoken["response"]["text"]
            return

        if card_kind in {"pgn_short", "pgn_long"}:
            moves = ("e2e4", "e7e5") if card_kind == "pgn_short" else ("g1f3", "g8f6", "f3g1", "f6g8") * 40
            for uid in (USER_A, USER_B):
                owner = owner_key(SecretStr(TEST_IDENTITY_SALT), uid, "device-1")
                with session_scope(session_factory) as session:
                    repo = GameRepository(session)
                    g = repo.create_game(owner, PlayerColor.WHITE)
                    repo.append_moves(g.id, owner, g.revision, moves, status=GameStatus.RESIGNED)
            shown = (
                await client.post(
                    "/alice/webhook",
                    json=alice_request(1, session_id="pgn-scr", user_id=USER_A, command="pgn", screen=True),
                )
            ).json()
            spoken = (
                await client.post(
                    "/alice/webhook",
                    json=alice_request(1, session_id="pgn-voi", user_id=USER_B, command="pgn", screen=False),
                )
            ).json()
            assert shown["response"]["text"] == spoken["response"]["text"]
            assert spoken["response"].get("card") is None
            card = shown["response"]["card"]
            assert card["type"] == "ItemsList"
            assert card["header"]["text"] == "PGN"
            card_tokens = " ".join(item["description"] for item in card["items"]).split()
            speech_tokens = spoken["response"]["text"].split()
            assert card_tokens
            # Every token shown on the screen card appears in order in the spoken/text reply.
            it = iter(speech_tokens)
            assert all(token in it for token in card_tokens)
            return

        # Puzzle cards: both practice and daily puzzles.
        command = "задача дня" if card_kind == "puzzle_daily" else "дай задачу"
        if card_kind == "puzzle_practice":
            for uid in (USER_A, USER_B):
                owner = owner_key(SecretStr(TEST_IDENTITY_SALT), uid, "device-1")
                with session_scope(session_factory) as session:
                    PuzzleRepository(session).start_attempt(owner, "001cr")
            command = "повтори задачу"
        shown = (
            await client.post(
                "/alice/webhook",
                json=alice_request(1, session_id="puz-scr", user_id=USER_A, command=command, screen=True),
            )
        ).json()
        spoken = (
            await client.post(
                "/alice/webhook",
                json=alice_request(1, session_id="puz-voi", user_id=USER_B, command=command, screen=False),
            )
        ).json()
        assert shown["response"]["text"] == spoken["response"]["text"]
        assert spoken["response"].get("card") is None
        card = shown["response"]["card"]
        assert card["type"] == "BigImage"
        assert card["title"] == "Задача"
        open_puz = await PuzzleService(session_factory).find_open(owner_screen)
        assert open_puz is not None
        board = open_puz.board()
        solver = PlayerColor.WHITE if board.turn is chess.WHITE else PlayerColor.BLACK
        expected_hash = position_hash(board, solver, open_puz.last_move)
        assert images.rendered_hashes == [expected_hash]
        side_word = "ход белых" if solver is PlayerColor.WHITE else "ход черных"
        assert side_word in spoken["response"]["text"].casefold()
        assert "задача" in spoken["response"]["text"].casefold()


async def test_screen_only_buttons_are_explicitly_exempt_and_have_spoken_equivalents(
    session_factory: sessionmaker[Session],
) -> None:
    """Screen-only buttons (review URL, daily shortcut) are omitted without a screen while speech keeps the action."""
    for uid in (USER_A, USER_B):
        owner = owner_key(SecretStr(TEST_IDENTITY_SALT), uid, "device-1")
        with session_scope(session_factory) as session:
            PuzzleRepository(session).start_attempt(owner, "001cr")

    async with build_client(session_factory) as client:
        shown = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    1, session_id="btn-scr", user_id=USER_A, command="слон д семь е восемь", screen=True
                ),
            )
        ).json()
        spoken = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    1, session_id="btn-voi", user_id=USER_B, command="слон д семь е восемь", screen=False
                ),
            )
        ).json()

    assert shown["response"]["text"] == spoken["response"]["text"]
    assert shown["response"]["buttons"] == [{"title": DAILY_BUTTON_TITLE, "hide": True}]
    assert "buttons" not in spoken["response"]
    assert "задача дня" in spoken["response"]["text"].casefold()


async def test_concurrent_undo_rejects_stale_move_resolution_instead_of_applying_ambiguously(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocking #1: 1.d4 d5 2.Nf3 Nf6 3.Nc3 e6 + concurrent undo must not silently play f3d2."""
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    with session_scope(session_factory) as session:
        repo = GameRepository(session)
        game = repo.create_game(owner, PlayerColor.WHITE)
        game = repo.append_moves(
            game.id,
            owner,
            game.revision,
            ("d2d4", "d7d5", "g1f3", "g8f6", "b1c3", "e7e6"),
        )
    game_id = game.id
    original_play_move = GameService.play_move
    undid = False

    async def undo_before_play_move(
        self: GameService,
        owner_k: str,
        gid: str,
        move_uci: str,
        req: RequestContext,
        *,
        expected_revision: int | None = None,
    ):  # noqa: ANN202
        nonlocal undid
        if not undid:
            undid = True
            # Simulate a concurrent undo taking back 3.Nc3 e6 after «конь на д два» was resolved as f3d2.
            with session_scope(session_factory) as session:
                repo = GameRepository(session)
                current = repo.load(gid, owner_k)
                repo.truncate_moves(gid, owner_k, current.revision, 4)
        return await original_play_move(self, owner_k, gid, move_uci, req, expected_revision=expected_revision)

    monkeypatch.setattr(GameService, "play_move", undo_before_play_move)

    async with build_client(session_factory) as client:
        # At 1.d4 d5 2.Nf3 Nf6 3.Nc3 e6, «конь на д два» resolves uniquely to f3d2;
        # after the concurrent undo restores Nb1, both Nb1 and Nf3 can reach d2.
        raced = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    2,
                    command="конь на д два",
                    state={"game_id": game_id, "revision": game.revision},
                ),
            )
        ).json()
        # Repeating the same command now resolves against the post-undo board and asks for clarification.
        clarified = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="конь на д два",
                    state={"game_id": game_id, "revision": game.revision + 1},
                ),
            )
        ).json()

    assert undid is True
    assert "Позиция уже изменилась" in raced["response"]["text"]
    assert "Уточните:" in clarified["response"]["text"]
    with session_scope(session_factory) as session:
        stored = GameRepository(session).load(game_id, owner)
    assert stored.moves == ("d2d4", "d7d5", "g1f3", "g8f6")


async def test_retried_training_branch_confirmation_creates_only_one_branch_game(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocking #2: losing the Alice cache write after branch creation must not spawn a duplicate game on retry."""
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    with session_scope(session_factory) as session:
        repo = GameRepository(session)
        finished = repo.create_game(owner, PlayerColor.WHITE)
        finished = repo.append_moves(
            finished.id,
            owner,
            finished.revision,
            ("e2e4", "e7e5", "d2d4", "e5d4"),
            status=GameStatus.RESIGNED,
        )

    class BlunderEngine(FakeEngine):
        async def analyse(
            self,
            board: chess.Board,
            search_time: float | None = None,
            candidates: int | None = None,
        ):  # noqa: ANN202
            from yura_chess.domain.analysis import MoveCandidate, PositionAnalysis, Score

            mover = PlayerColor.WHITE if board.turn == chess.WHITE else PlayerColor.BLACK
            if board.turn == chess.WHITE and board.fullmove_number == 2:
                # White is ahead (+250 cp) before ply 2 (d2d4).
                score = Score(centipawns=250)
            elif board.turn == chess.BLACK and board.fullmove_number == 2 and board.piece_at(chess.D4) is not None:
                # Black is ahead (+300 cp, i.e. -300 cp for White) after ply 2 -> turning point!
                score = Score(centipawns=300)
            else:
                score = Score(centipawns=0)
            best = next(iter(board.legal_moves)).uci()
            return PositionAnalysis(
                fen=board.fen(),
                side_to_move=mover,
                depth=8,
                candidates=(MoveCandidate(move=best, score=score),),
            )

    async def fail_cache_write(*args: object, **kwargs: object) -> str:
        raise RuntimeError("simulated timeout before alice cache write")

    async with build_client(session_factory, engine=BlunderEngine()) as client:
        asked = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    1,
                    command="сыграть эту позицию заново",
                    state={"game_id": finished.id, "revision": finished.revision},
                ),
            )
        ).json()
        assert asked["session_state"]["pending_action"]["kind"] == "review"

        confirm_payload = alice_request(
            2,
            command="да",
            state={"game_id": finished.id, "revision": finished.revision},
            session_state=asked["session_state"],
        )
        monkeypatch.setattr(ConversationService, "store_response_with_prompts", fail_cache_write)
        first = (await client.post("/alice/webhook", json=confirm_payload)).json()
        monkeypatch.undo()
        retried = (await client.post("/alice/webhook", json=confirm_payload)).json()

    assert first["user_state_update"]["game_id"] != finished.id
    assert retried["user_state_update"]["game_id"] == first["user_state_update"]["game_id"]
    assert retried["response"]["text"] == first["response"]["text"]
    with session_scope(session_factory) as session:
        total_games = session.execute(text("SELECT COUNT(*) FROM games")).scalar_one()
    assert total_games == 2


async def test_saturated_db_threadpool_does_not_starve_or_damage_stockfish_workers(
    session_factory: sessionmaker[Session],
) -> None:
    """Significant #5: saturating the DB capacity limiter must leave Stockfish responsive and healthy."""
    limiter = database_thread_limiter(session_factory)
    entered = 0
    entered_lock = asyncio.Event()
    release = Event()

    def stalled_db_call(_session: Session) -> str:
        nonlocal entered
        entered += 1
        release.wait(timeout=3.0)
        return "ok"

    class HealthyProcess:
        def best_move(self, board: chess.Board, search_time: float, *, level: int | None = None) -> str:
            return next(iter(board.legal_moves)).uci()

        def close(self) -> None:
            return None

    pool_settings = Settings(  # type: ignore[call-arg]
        environment="test",
        database_url=UNREACHABLE_DATABASE_URL,
        identity_salt=TEST_IDENTITY_SALT,
        engine_pool_size=2,
        engine_acquire_timeout_seconds=0.2,
        engine_move_deadline_seconds=0.5,
    )
    pool = StockfishPool(pool_settings, process_factory=lambda: HealthyProcess())  # type: ignore[arg-type,return-value]
    await pool.start()

    # Queue more stalled DB transactions than the DB limiter has tokens.
    stalled_tasks = [
        asyncio.create_task(run_transaction(session_factory, stalled_db_call)) for _ in range(limiter.total_tokens + 5)
    ]
    try:
        deadline = monotonic() + 2.0
        while limiter.borrowed_tokens < limiter.total_tokens and monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert limiter.borrowed_tokens == limiter.total_tokens
        assert anyio.to_thread.current_default_thread_limiter().borrowed_tokens == 0

        # Stockfish must answer promptly on the isolated default pool and keep all workers ready.
        started = monotonic()
        move = await pool.best_move(chess.Board(), search_time=0.05)
        elapsed = monotonic() - started

        assert chess.Move.from_uci(move) in chess.Board().legal_moves
        assert elapsed < 0.25
        assert pool.ready_workers == pool.size
        entered_lock.set()
    finally:
        release.set()
        await asyncio.gather(*stalled_tasks)
        await pool.stop()

    # BoardImageService DB lookups must also run on the isolated DB limiter, not the default Stockfish pool.
    lookup_entered = Event()
    lookup_release = Event()
    settings = Settings(  # type: ignore[call-arg]
        environment="test",
        database_url=UNREACHABLE_DATABASE_URL,
        identity_salt=TEST_IDENTITY_SALT,
    )
    images = BoardImageService(session_factory, settings, uploader=lambda _png: "img-isolated")
    original_lookup = images._lookup

    def slow_lookup(pos_hash: str, now):  # noqa: ANN001, ANN202
        lookup_entered.set()
        lookup_release.wait(timeout=2.0)
        return original_lookup(pos_hash, now)

    images._lookup = slow_lookup  # type: ignore[method-assign]
    image_task = asyncio.create_task(images.image_id_for("f" * 64, lambda: b"png", budget_seconds=3.0))
    try:
        assert await asyncio.to_thread(lookup_entered.wait, 1.0)
        assert limiter.borrowed_tokens >= 1
        assert anyio.to_thread.current_default_thread_limiter().borrowed_tokens == 0
    finally:
        lookup_release.set()
        await image_task


@pytest.mark.parametrize("drop_alice_cache", [False, True])
async def test_stale_move_rejection_is_idempotent_across_identical_redeliveries(
    drop_alice_cache: bool,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocking #1: 1.e4 e5 2.Nf3 Nc6 + undo + two identical message_ids must reject both and never commit."""
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    with session_scope(session_factory) as session:
        repo = GameRepository(session)
        game = repo.create_game(owner, PlayerColor.WHITE)
        game = repo.append_moves(game.id, owner, game.revision, ("e2e4", "e7e5", "g1f3", "b8c6"))
    game_id = game.id
    original_play_move = GameService.play_move
    undid = False

    async def undo_before_play_move(
        self: GameService,
        owner_k: str,
        gid: str,
        move_uci: str,
        req: RequestContext,
        *,
        expected_revision: int | None = None,
    ):  # noqa: ANN202
        nonlocal undid
        if not undid:
            undid = True
            with session_scope(session_factory) as session:
                repo = GameRepository(session)
                current = repo.load(gid, owner_k)
                repo.truncate_moves(gid, owner_k, current.revision, 2)
        return await original_play_move(self, owner_k, gid, move_uci, req, expected_revision=expected_revision)

    monkeypatch.setattr(GameService, "play_move", undo_before_play_move)
    payload = alice_request(
        2,
        command="слон б пять",
        state={"game_id": game_id, "revision": game.revision},
    )

    async with build_client(session_factory) as client:
        first = (await client.post("/alice/webhook", json=payload)).json()
        if drop_alice_cache:
            with session_scope(session_factory) as session:
                session.execute(text("UPDATE request_replays SET alice_response_payload = NULL"))
        redelivered = (await client.post("/alice/webhook", json=payload)).json()

    assert "Позиция уже изменилась" in first["response"]["text"]
    assert "Позиция уже изменилась" in redelivered["response"]["text"]
    with session_scope(session_factory) as session:
        stored = GameRepository(session).load(game_id, owner)
    assert stored.moves == ("e2e4", "e7e5")


async def test_late_branch_replay_returns_immutable_opening_snapshot_and_card(
    session_factory: sessionmaker[Session],
) -> None:
    """Significant #2: late retry of branch confirmation replays original opening FEN & card, not later moves."""
    owner = owner_key(SecretStr(TEST_IDENTITY_SALT), USER_A, "device-1")
    with session_scope(session_factory) as session:
        repo = GameRepository(session)
        finished = repo.create_game(owner, PlayerColor.WHITE)
        finished = repo.append_moves(
            finished.id,
            owner,
            finished.revision,
            ("e2e4", "e7e5", "d2d4", "e5d4"),
            status=GameStatus.RESIGNED,
        )

    class BlunderEngine(FakeEngine):
        async def analyse(
            self,
            board: chess.Board,
            search_time: float | None = None,
            candidates: int | None = None,
        ):  # noqa: ANN202
            from yura_chess.domain.analysis import MoveCandidate, PositionAnalysis, Score

            mover = PlayerColor.WHITE if board.turn == chess.WHITE else PlayerColor.BLACK
            if board.turn == chess.WHITE and board.fullmove_number == 2:
                score = Score(centipawns=250)
            elif board.turn == chess.BLACK and board.fullmove_number == 2 and board.piece_at(chess.D4) is not None:
                score = Score(centipawns=300)
            else:
                score = Score(centipawns=0)
            best = next(iter(board.legal_moves)).uci()
            return PositionAnalysis(
                fen=board.fen(),
                side_to_move=mover,
                depth=8,
                candidates=(MoveCandidate(move=best, score=score),),
            )

    images = _RecordingBoardImages(session_factory)
    async with build_client(session_factory, engine=BlunderEngine(), board_images=images) as client:
        asked = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    1,
                    command="сыграть эту позицию заново",
                    state={"game_id": finished.id, "revision": finished.revision},
                    screen=True,
                ),
            )
        ).json()
        confirm_payload = alice_request(
            2,
            command="да",
            state={"game_id": finished.id, "revision": finished.revision},
            session_state=asked["session_state"],
            screen=True,
        )
        images.rendered_hashes.clear()
        opened = (await client.post("/alice/webhook", json=confirm_payload)).json()
        opening_hash = images.rendered_hashes[-1]
        branch_id = opened["user_state_update"]["game_id"]

        # Mutate the branch game with a real move before the late retry arrives.
        moved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3,
                    command="пешка д два д три",
                    state=opened["user_state_update"],
                    session_state=opened["session_state"],
                    screen=True,
                ),
            )
        ).json()
        mutated_hash = images.rendered_hashes[-1]
        assert mutated_hash != opening_hash
        assert moved["user_state_update"]["revision"] > opened["user_state_update"]["revision"]

        # Drop Alice response cache so redelivery goes through ConversationService._load_initial_context.
        with session_scope(session_factory) as session:
            session.execute(text("UPDATE request_replays SET alice_response_payload = NULL WHERE message_id = '2'"))
        images.rendered_hashes.clear()
        replayed = (await client.post("/alice/webhook", json=confirm_payload)).json()

    assert replayed["response"]["text"] == opened["response"]["text"]
    assert replayed["user_state_update"] == opened["user_state_update"]
    assert replayed["user_state_update"]["game_id"] == branch_id
    assert replayed["user_state_update"]["revision"] == 1
    assert images.rendered_hashes == [opening_hash]


class _StubBoardImages:
    def __init__(self) -> None:
        self.calls = 0

    async def image_id_for(self, position_hash: str, render: object, timeout: float) -> str:
        self.calls += 1
        return f"img-{self.calls}"


async def test_hide_and_show_board_suppresses_and_restores_webhook_card(
    session_factory: sessionmaker[Session],
) -> None:
    images = _StubBoardImages()
    async with build_client(session_factory) as client:
        client._transport.app.state.board_images = images  # type: ignore[attr-defined]
        started = (
            await client.post(
                "/alice/webhook", json=alice_request(1, command="новая игра белыми", new=True, screen=True)
            )
        ).json()
        assert "card" in started["response"]
        assert images.calls == 1

        hidden = (
            await client.post(
                "/alice/webhook",
                json=alice_request(2, command="скрой доску", session_state=started["session_state"], screen=True),
            )
        ).json()
        assert "card" not in hidden["response"]
        assert images.calls == 1

        moved = (
            await client.post(
                "/alice/webhook",
                json=alice_request(
                    3, command="пешка е два е четыре", session_state=hidden["session_state"], screen=True
                ),
            )
        ).json()
        assert "card" not in moved["response"]
        assert images.calls == 1

        # Text cards (help ItemsList) still render while the board picture is hidden.
        helped = (
            await client.post(
                "/alice/webhook",
                json=alice_request(4, command="помощь", session_state=moved["session_state"], screen=True),
            )
        ).json()
        assert helped["response"]["card"]["type"] == "ItemsList"
        assert images.calls == 1

        restored = (
            await client.post(
                "/alice/webhook",
                json=alice_request(5, command="верни доску", session_state=helped["session_state"], screen=True),
            )
        ).json()
        assert "card" in restored["response"]
        assert images.calls == 2


async def test_malformed_session_clarification_candidates_are_dropped_safely(
    session_factory: sessionmaker[Session],
) -> None:
    async with build_client(session_factory) as client:
        started = (await client.post("/alice/webhook", json=alice_request(1, command="", new=True))).json()
        tampered = dict(started["session_state"])
        tampered["clarification"] = {"heard": "f 3", "candidates": ["xx", "g1f3"]}
        replied = await client.post("/alice/webhook", json=alice_request(2, command="да", session_state=tampered))

    assert replied.status_code == 200
    body = replied.json()
    assert "clarification" not in body["session_state"]
