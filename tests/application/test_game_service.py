"""Lifecycle tests against a real MariaDB with fake engine workers."""

from __future__ import annotations

import ast
import asyncio
from dataclasses import replace
from pathlib import Path

import chess
import pytest
from sqlalchemy.orm import Session, sessionmaker

from yura_chess.application.game_service import GameService, LevelChangeStatus, RequestContext
from yura_chess.domain.game import EngineSettings, GameStatus, PlayerColor
from yura_chess.domain.results import GameEnd, TurnStatus
from yura_chess.engine.stockfish import EngineSearchTimeoutError, EngineUnavailableError
from yura_chess.storage.database import session_scope
from yura_chess.storage.game_repository import (
    GameNotFoundError,
    GameRepository,
    ReplayFingerprintConflictError,
)
from yura_chess.storage.models import UsageRequestRow
from yura_chess.storage.usage_repository import request_key

pytestmark = pytest.mark.anyio

SKILL = "skill"
OWNER = "a" * 64
OTHER_OWNER = "b" * 64

# 1. f3 e5 2. g4 Qh4# — the shortest mate, used from either side.
FOOLS_MATE = ("f2f3", "e7e5", "g2g4", "d8h4")
KNIGHT_SHUFFLE = ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8")


class FakeEngine:
    """Replays a scripted move list, then falls back to the first legal move."""

    def __init__(self, moves: tuple[str, ...] = (), error: Exception | None = None) -> None:
        self.script = list(moves)
        self.error = error
        self.searches: list[str] = []

    async def best_move(
        self,
        board: chess.Board,
        search_time: float | None = None,
        skill_level: int | None = None,
    ) -> str:
        if self.error is not None:
            raise self.error
        self.searches.append(board.fen())
        return self.script.pop(0) if self.script else next(iter(board.legal_moves)).uci()


class LevelRecordingEngine(FakeEngine):
    """Remembers the skill level every search was asked to play at."""

    def __init__(self) -> None:
        super().__init__()
        self.levels: list[int | None] = []

    async def best_move(
        self,
        board: chess.Board,
        search_time: float | None = None,
        skill_level: int | None = None,
    ) -> str:
        self.levels.append(skill_level)
        return await super().best_move(board, search_time, skill_level)


class BlockingObserver:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def observe_player_move(self, owner_key: str, state, ply: int, move_uci: str) -> None:  # noqa: ANN001
        self.started.set()
        await self.release.wait()


def request(message_id: str, session_id: str = "session", fingerprint: str | None = None) -> RequestContext:
    body = fingerprint or message_id
    return RequestContext(SKILL, session_id, message_id, body.ljust(64, "0")[:64])


def service(session_factory: sessionmaker[Session], engine: FakeEngine) -> GameService:
    return GameService(session_factory, engine)


def load(session_factory: sessionmaker[Session], game_id: str, owner: str = OWNER):  # type: ignore[no-untyped-def]
    with session_scope(session_factory) as session:
        return GameRepository(session).load(game_id, owner)


def seed_game(
    session_factory: sessionmaker[Session],
    owner: str = OWNER,
    player_color: PlayerColor = PlayerColor.WHITE,
    moves: tuple[str, ...] = (),
) -> str:
    """Create a game straight through the repository, bypassing the request path."""
    with session_scope(session_factory) as session:
        repository = GameRepository(session)
        state = repository.create_game(owner, player_color)
        if moves:
            repository.append_moves(state.id, owner, state.revision, moves)
        return state.id


async def test_start_as_white_leaves_the_first_move_to_the_player(
    session_factory: sessionmaker[Session],
) -> None:
    engine = FakeEngine()
    result = await service(session_factory, engine).start_game(OWNER, request("m1"))

    assert result.status is TurnStatus.OK
    assert result.moves == ()
    assert result.game_status is GameStatus.ACTIVE
    assert engine.searches == []


async def test_start_as_black_lets_the_engine_open(session_factory: sessionmaker[Session]) -> None:
    engine = FakeEngine(("e2e4",))
    result = await service(session_factory, engine).start_game(OWNER, request("m1"), PlayerColor.BLACK)

    assert result.status is TurnStatus.OK
    assert result.engine_move == "e2e4"
    assert load(session_factory, result.game_id).moves == ("e2e4",)


async def test_player_move_gets_an_engine_reply(session_factory: sessionmaker[Session]) -> None:
    engine = FakeEngine(("e7e5",))
    subject = service(session_factory, engine)
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id

    result = await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    assert (result.player_move, result.engine_move) == ("e2e4", "e7e5")
    state = load(session_factory, game_id)
    assert state.moves == ("e2e4", "e7e5")
    assert state.pending_engine_turn is None


async def test_only_accepted_player_moves_mark_the_original_sessions(
    session_factory: sessionmaker[Session],
) -> None:
    unavailable = service(session_factory, FakeEngine(error=EngineUnavailableError("busy")))
    game_id = (await unavailable.start_game(OWNER, request("open", "first"))).game_id
    first = await unavailable.play_move(OWNER, game_id, "e2e4", request("move", "first"))
    first_move_at = load(session_factory, game_id).last_player_move_at
    assert first.status is TurnStatus.ENGINE_UNAVAILABLE

    available = service(session_factory, FakeEngine(("e7e5", "b8c6")))
    settlement = await available.play_move(OWNER, game_id, "d2d4", request("settle", "return"))
    assert settlement.settles_owed_reply
    rejected = await available.play_move(OWNER, game_id, "e4e6", request("illegal", "return"))
    assert rejected.status is TurnStatus.ILLEGAL_MOVE
    accepted = await available.play_move(OWNER, game_id, "g1f3", request("move", "return"))
    assert accepted.status is TurnStatus.OK
    return_move_at = load(session_factory, game_id).last_player_move_at
    assert (await available.play_move(OWNER, game_id, "g1f3", request("move", "return"))).replayed
    await available.undo_turn(OWNER, game_id, request("undo", "return"))
    assert load(session_factory, game_id).moves == ("e2e4", "e7e5")

    with session_scope(session_factory) as session:
        expected = {
            ("first", "open"): None,
            ("first", "move"): first_move_at,
            ("return", "settle"): None,
            ("return", "illegal"): None,
            ("return", "move"): return_move_at,
            ("return", "undo"): None,
        }
        assert first_move_at is not None and return_move_at is not None
        for (session_id, message_id), move_at in expected.items():
            event = session.get(UsageRequestRow, request_key(SKILL, session_id, message_id))
            assert event is not None and event.player_move_at == move_at


async def test_illegal_move_leaves_the_history_untouched(session_factory: sessionmaker[Session]) -> None:
    engine = FakeEngine()
    subject = service(session_factory, engine)
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id

    result = await subject.play_move(OWNER, game_id, "e2e5", request("m2"))

    assert result.status is TurnStatus.ILLEGAL_MOVE
    assert load(session_factory, game_id).moves == ()
    assert engine.searches == []


async def test_unparsable_move_is_rejected_as_illegal(session_factory: sessionmaker[Session]) -> None:
    subject = service(session_factory, FakeEngine())
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id

    result = await subject.play_move(OWNER, game_id, "ладья", request("m2"))

    assert result.status is TurnStatus.ILLEGAL_MOVE


async def test_checkmate_by_the_player_ends_the_game_without_an_engine_reply(
    session_factory: sessionmaker[Session],
) -> None:
    engine = FakeEngine(FOOLS_MATE[0::2])  # the engine plays White's two losing moves
    subject = service(session_factory, engine)
    game_id = (await subject.start_game(OWNER, request("m1"), PlayerColor.BLACK)).game_id
    await subject.play_move(OWNER, game_id, "e7e5", request("m2"))

    result = await subject.play_move(OWNER, game_id, "d8h4", request("m3"))

    assert result.status is TurnStatus.GAME_OVER
    assert result.outcome is not None
    assert result.outcome.end is GameEnd.CHECKMATE
    assert result.outcome.winner is PlayerColor.BLACK
    assert result.engine_move is None
    state = load(session_factory, game_id)
    assert state.status is GameStatus.FINISHED
    assert state.moves == FOOLS_MATE
    assert state.pending_engine_turn is None


async def test_checkmate_by_the_engine_ends_the_game(session_factory: sessionmaker[Session]) -> None:
    engine = FakeEngine(FOOLS_MATE[1::2])
    subject = service(session_factory, engine)
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    await subject.play_move(OWNER, game_id, "f2f3", request("m2"))

    result = await subject.play_move(OWNER, game_id, "g2g4", request("m3"))

    assert result.status is TurnStatus.GAME_OVER
    assert result.outcome is not None
    assert result.outcome.winner is PlayerColor.BLACK
    assert load(session_factory, game_id).status is GameStatus.FINISHED


async def test_engine_failure_keeps_a_resumable_pending_turn(session_factory: sessionmaker[Session]) -> None:
    engine = FakeEngine(error=EngineUnavailableError("pool saturated"))
    subject = service(session_factory, engine)
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id

    result = await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    assert result.status is TurnStatus.ENGINE_UNAVAILABLE
    assert result.player_move == "e2e4"
    state = load(session_factory, game_id)
    assert state.moves == ("e2e4",)
    assert state.pending_engine_turn is not None
    assert state.pending_engine_turn.player_move_uci == "e2e4"


async def test_an_illegal_engine_move_never_reaches_the_canonical_history(
    session_factory: sessionmaker[Session],
) -> None:
    """Pushing it would corrupt the move list and leave the game unloadable."""
    engine = FakeEngine(moves=("d1h5",))  # a white move, offered while the engine is to move as black
    subject = service(session_factory, engine)
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id

    result = await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    assert result.status is TurnStatus.ENGINE_UNAVAILABLE
    state = load(session_factory, game_id)
    assert state.moves == ("e2e4",)
    assert state.pending_engine_turn is not None


async def test_optional_observation_never_delays_the_engine_reply(
    session_factory: sessionmaker[Session],
) -> None:
    engine = FakeEngine(("e7e5",))
    observer = BlockingObserver()
    subject = GameService(session_factory, engine, observer=observer)
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id

    result = await asyncio.wait_for(subject.play_move(OWNER, game_id, "e2e4", request("m2")), timeout=0.5)
    await asyncio.wait_for(observer.started.wait(), timeout=0.5)

    assert result.engine_move == "e7e5"
    observer.release.set()


async def test_retry_of_a_timed_out_request_resumes_without_replaying_the_move(
    session_factory: sessionmaker[Session],
) -> None:
    """The crash-between-A-and-B case: A committed, B never ran."""
    subject = service(session_factory, FakeEngine(error=EngineSearchTimeoutError("no move within 3.0 s")))
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    retry_engine = FakeEngine(("e7e5",))
    result = await service(session_factory, retry_engine).play_move(OWNER, game_id, "e2e4", request("m2"))

    assert result.status is TurnStatus.OK
    assert result.engine_move == "e7e5"
    state = load(session_factory, game_id)
    assert state.moves == ("e2e4", "e7e5")
    assert state.pending_engine_turn is None


async def test_a_new_request_during_a_pending_turn_resumes_instead_of_moving_again(
    session_factory: sessionmaker[Session],
) -> None:
    subject = service(session_factory, FakeEngine(error=EngineUnavailableError("pool saturated")))
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    # The player repeats the move under a new message id after the silence.
    result = await service(session_factory, FakeEngine(("e7e5",))).play_move(OWNER, game_id, "e2e4", request("m3"))

    assert result.player_move == "e2e4"
    assert load(session_factory, game_id).moves == ("e2e4", "e7e5")


async def test_a_turn_settled_mid_search_is_not_applied_twice(session_factory: sessionmaker[Session]) -> None:
    """Transaction B must give way once another writer has bumped the revision."""

    class RacingEngine(FakeEngine):
        """Settles the pending turn from another session while the search runs."""

        def __init__(self, session_factory: sessionmaker[Session], rival_move: str) -> None:
            super().__init__((rival_move,))
            self._session_factory = session_factory
            self._rival_move = rival_move
            self.game_id: str | None = None

        async def best_move(
            self,
            board: chess.Board,
            search_time: float | None = None,
            skill_level: int | None = None,
        ) -> str:
            assert self.game_id is not None
            with session_scope(self._session_factory) as session:
                repository = GameRepository(session)
                state = repository.load(self.game_id, OWNER)
                pending = state.pending_engine_turn
                assert pending is not None
                repository.finish_engine_turn(self.game_id, OWNER, state.revision, pending.token, self._rival_move)
            return await super().best_move(board, search_time, skill_level)

    engine = RacingEngine(session_factory, "e7e5")
    subject = service(session_factory, engine)
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    engine.game_id = game_id

    result = await subject.play_move(OWNER, game_id, "e2e4", request("m2"))
    replay = await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    assert result.status is TurnStatus.OK
    assert replay.replayed is True
    assert load(session_factory, game_id).moves == ("e2e4", "e7e5")


async def test_a_revision_change_that_leaves_the_debt_reports_continue(
    session_factory: sessionmaker[Session],
) -> None:
    class ModeChangingEngine(FakeEngine):
        def __init__(self) -> None:
            super().__init__(("e7e5",))
            self.game_id: str | None = None

        async def best_move(
            self,
            board: chess.Board,
            search_time: float | None = None,
            skill_level: int | None = None,
        ) -> str:
            assert self.game_id is not None
            with session_scope(session_factory) as session:
                repository = GameRepository(session)
                state = repository.load(self.game_id, OWNER)
                repository.set_mode(self.game_id, OWNER, state.revision, state.mode)
            return await super().best_move(board, search_time, skill_level)

    engine = ModeChangingEngine()
    subject = service(session_factory, engine)
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    engine.game_id = game_id

    result = await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    assert result.status is TurnStatus.ENGINE_UNAVAILABLE
    assert load(session_factory, game_id).pending_engine_turn is not None


async def test_exact_replay_returns_the_stored_response(session_factory: sessionmaker[Session]) -> None:
    engine = FakeEngine(("e7e5",))
    subject = service(session_factory, engine)
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    first = await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    second = await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    assert second.replayed is True
    assert (second.moves, second.engine_move) == (first.moves, first.engine_move)
    assert len(engine.searches) == 1
    assert load(session_factory, game_id).moves == ("e2e4", "e7e5")


async def test_another_owner_cannot_play_the_game(session_factory: sessionmaker[Session]) -> None:
    subject = service(session_factory, FakeEngine())
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id

    with pytest.raises(GameNotFoundError):
        await subject.play_move(OTHER_OWNER, game_id, "e2e4", request("m2"))

    assert load(session_factory, game_id).moves == ()


async def test_replay_key_reused_with_another_fingerprint_is_rejected(
    session_factory: sessionmaker[Session],
) -> None:
    subject = service(session_factory, FakeEngine())
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    with pytest.raises(ReplayFingerprintConflictError):
        await subject.play_move(OWNER, game_id, "d2d4", request("m2", fingerprint="other"))

    assert load(session_factory, game_id).moves[:1] == ("e2e4",)


async def test_resignation_finishes_the_game_for_the_engine(session_factory: sessionmaker[Session]) -> None:
    subject = service(session_factory, FakeEngine())
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id

    result = await subject.resign(OWNER, game_id, request("m2"))

    assert result.status is TurnStatus.GAME_OVER
    assert result.outcome is not None
    assert (result.outcome.end, result.outcome.winner) == (GameEnd.RESIGNATION, PlayerColor.BLACK)
    assert load(session_factory, game_id).status is GameStatus.RESIGNED


async def test_resignation_drops_a_pending_engine_turn(session_factory: sessionmaker[Session]) -> None:
    subject = service(session_factory, FakeEngine(error=EngineUnavailableError("pool saturated")))
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    await subject.resign(OWNER, game_id, request("m3"))

    state = load(session_factory, game_id)
    assert state.status is GameStatus.RESIGNED
    assert state.pending_engine_turn is None


async def test_threefold_repetition_is_a_draw_only_on_demand(session_factory: sessionmaker[Session]) -> None:
    game_id = seed_game(session_factory, moves=KNIGHT_SHUFFLE)
    subject = service(session_factory, FakeEngine())

    result = await subject.claim_draw(OWNER, game_id, request("m1"))

    assert result.status is TurnStatus.GAME_OVER
    assert result.outcome is not None
    assert result.outcome.end is GameEnd.THREEFOLD_REPETITION
    assert load(session_factory, game_id).status is GameStatus.FINISHED


async def test_claiming_a_draw_drops_a_pending_engine_turn(session_factory: sessionmaker[Session]) -> None:
    game_id = seed_game(session_factory, moves=KNIGHT_SHUFFLE)
    with session_scope(session_factory) as session:
        repository = GameRepository(session)
        state = repository.load(game_id, OWNER)
        repository.begin_engine_turn(game_id, OWNER, state.revision, "g1f3", "pending")

    result = await service(session_factory, FakeEngine()).claim_draw(OWNER, game_id, request("m1"))

    state = load(session_factory, game_id)
    assert result.status is TurnStatus.GAME_OVER
    assert state.status is GameStatus.FINISHED
    assert state.pending_engine_turn is None


async def test_a_draw_that_cannot_be_claimed_leaves_the_game_running(
    session_factory: sessionmaker[Session],
) -> None:
    game_id = seed_game(session_factory, moves=("e2e4", "e7e5"))
    subject = service(session_factory, FakeEngine())

    result = await subject.claim_draw(OWNER, game_id, request("m1"))

    assert result.status is TurnStatus.DRAW_NOT_CLAIMABLE
    assert load(session_factory, game_id).status is GameStatus.ACTIVE


async def test_undo_takes_back_the_player_move_and_the_engine_reply(
    session_factory: sessionmaker[Session],
) -> None:
    game_id = seed_game(session_factory, moves=("e2e4", "e7e5", "g1f3", "b8c6"))
    subject = service(session_factory, FakeEngine())

    result = await subject.undo_turn(OWNER, game_id, request("m1"))

    assert result.status is TurnStatus.OK
    assert load(session_factory, game_id).moves == ("e2e4", "e7e5")


async def test_undo_for_a_black_player_keeps_the_engine_opening(session_factory: sessionmaker[Session]) -> None:
    game_id = seed_game(session_factory, player_color=PlayerColor.BLACK, moves=("e2e4", "e7e5", "g1f3"))
    subject = service(session_factory, FakeEngine())

    await subject.undo_turn(OWNER, game_id, request("m1"))

    assert load(session_factory, game_id).moves == ("e2e4",)


async def test_undo_can_take_back_multiple_complete_turns(session_factory: sessionmaker[Session]) -> None:
    game_id = seed_game(
        session_factory,
        moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"),
    )

    result = await service(session_factory, FakeEngine()).undo_turn(OWNER, game_id, request("m1"), full_moves=2)

    assert result.status is TurnStatus.OK
    assert result.detail == "2"
    assert load(session_factory, game_id).moves == ("e2e4", "e7e5")


async def test_multi_undo_caps_at_available_history_and_preserves_black_opening(
    session_factory: sessionmaker[Session],
) -> None:
    game_id = seed_game(
        session_factory,
        player_color=PlayerColor.BLACK,
        moves=("e2e4", "e7e5", "g1f3", "b8c6"),
    )

    result = await service(session_factory, FakeEngine()).undo_turn(OWNER, game_id, request("m1"), full_moves=20)

    assert result.detail == "2"
    assert load(session_factory, game_id).moves == ("e2e4",)


async def test_undo_is_rejected_while_an_engine_turn_is_pending(session_factory: sessionmaker[Session]) -> None:
    subject = service(session_factory, FakeEngine(error=EngineUnavailableError("pool saturated")))
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    result = await subject.undo_turn(OWNER, game_id, request("m3"))

    assert result.status is TurnStatus.UNDO_REJECTED
    assert load(session_factory, game_id).moves == ("e2e4",)


async def test_undo_with_nothing_of_the_player_to_take_back(session_factory: sessionmaker[Session]) -> None:
    game_id = seed_game(session_factory, player_color=PlayerColor.BLACK, moves=("e2e4",))
    subject = service(session_factory, FakeEngine())

    result = await subject.undo_turn(OWNER, game_id, request("m1"))

    assert result.status is TurnStatus.UNDO_REJECTED
    assert load(session_factory, game_id).moves == ("e2e4",)


async def test_continue_resumes_an_owed_engine_move(session_factory: sessionmaker[Session]) -> None:
    subject = service(session_factory, FakeEngine(error=EngineUnavailableError("pool saturated")))
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    await subject.play_move(OWNER, game_id, "e2e4", request("m2"))

    result = await service(session_factory, FakeEngine(("e7e5",))).continue_game(OWNER, game_id, request("m3"))

    assert result.engine_move == "e7e5"
    assert load(session_factory, game_id).moves == ("e2e4", "e7e5")


async def test_continue_only_reports_a_settled_position(session_factory: sessionmaker[Session]) -> None:
    engine = FakeEngine()
    subject = service(session_factory, engine)
    game_id = seed_game(session_factory, moves=("e2e4", "e7e5"))

    result = await subject.continue_game(OWNER, game_id, request("m1"))

    assert result.status is TurnStatus.OK
    assert engine.searches == []


async def test_games_of_two_players_advance_independently(session_factory: sessionmaker[Session]) -> None:
    mine = service(session_factory, FakeEngine(("e7e5",)))
    theirs = service(session_factory, FakeEngine(("c7c5",)))
    my_game = (await mine.start_game(OWNER, request("m1", session_id="s1"))).game_id
    their_game = (await theirs.start_game(OTHER_OWNER, request("m1", session_id="s2"))).game_id

    await asyncio.gather(
        mine.play_move(OWNER, my_game, "e2e4", request("m2", session_id="s1")),
        theirs.play_move(OTHER_OWNER, their_game, "d2d4", request("m2", session_id="s2")),
    )

    assert load(session_factory, my_game, OWNER).moves == ("e2e4", "e7e5")
    assert load(session_factory, their_game, OTHER_OWNER).moves == ("d2d4", "c7c5")


async def test_a_level_change_keeps_the_position_and_bumps_the_revision(
    session_factory: sessionmaker[Session],
) -> None:
    engine = FakeEngine(("e7e5",))
    subject = service(session_factory, engine)
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    await subject.play_move(OWNER, game_id, "e2e4", request("m2"))
    before = load(session_factory, game_id)

    change = await subject.set_level(OWNER, game_id, 12, request("m3"))

    after = load(session_factory, game_id)
    assert change.status is LevelChangeStatus.APPLIED
    assert (change.level, change.revision) == (12, after.revision)
    assert after.engine.skill_level == 12
    assert after.revision > before.revision
    assert (after.moves, after.mode, after.hint_stage) == (before.moves, before.mode, before.hint_stage)


async def test_the_same_level_is_reported_rather_than_written_again(
    session_factory: sessionmaker[Session],
) -> None:
    subject = service(session_factory, FakeEngine())
    game_id = (await subject.start_game(OWNER, request("m1"), engine=EngineSettings(skill_level=7))).game_id
    before = load(session_factory, game_id)

    change = await subject.set_level(OWNER, game_id, 7, request("m2"))

    assert change.status is LevelChangeStatus.UNCHANGED
    assert load(session_factory, game_id).revision == before.revision


async def test_a_level_change_waits_for_the_engine_opening_it_would_abandon(
    session_factory: sessionmaker[Session],
) -> None:
    subject = service(session_factory, FakeEngine(error=EngineUnavailableError("down")))
    started = await subject.start_game(OWNER, request("m1"), PlayerColor.BLACK)
    before = load(session_factory, started.game_id)
    assert before.pending_engine_turn is None

    change = await subject.set_level(OWNER, started.game_id, 12, request("m2"))

    assert change.status is LevelChangeStatus.ENGINE_TO_MOVE
    assert load(session_factory, started.game_id).engine.skill_level == before.engine.skill_level


async def test_a_level_change_after_the_game_is_over_applies_to_the_next_game(
    session_factory: sessionmaker[Session],
) -> None:
    subject = service(session_factory, FakeEngine())
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    await subject.resign(OWNER, game_id, request("m2"))

    change = await subject.set_level(OWNER, game_id, 12, request("m3"))

    assert change.status is LevelChangeStatus.NEXT_GAME
    assert load(session_factory, game_id).engine.skill_level != 12
    next_game = await subject.start_game(OWNER, request("m4"))
    assert load(session_factory, next_game.game_id).engine.skill_level == 12


async def test_a_redelivered_level_change_returns_the_first_answer(
    session_factory: sessionmaker[Session],
) -> None:
    subject = service(session_factory, FakeEngine())
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id
    first = await subject.set_level(OWNER, game_id, 12, request("m2"))
    latest = await subject.set_level(OWNER, game_id, 9, request("m3"))

    again = await subject.set_level(OWNER, game_id, 12, request("m2"))

    assert again == first
    assert await subject.replayed_level_change(OWNER, request("m2")) == first
    assert load(session_factory, game_id).revision == latest.revision
    next_game = await subject.start_game(OWNER, request("m4"))
    assert load(session_factory, next_game.game_id).engine.skill_level == 9


async def test_a_level_change_belongs_to_the_owner_who_made_it(session_factory: sessionmaker[Session]) -> None:
    subject = service(session_factory, FakeEngine())
    game_id = (await subject.start_game(OWNER, request("m1"))).game_id

    with pytest.raises(GameNotFoundError):
        await subject.set_level(OTHER_OWNER, game_id, 12, request("m2"))


async def test_the_next_engine_move_is_searched_at_the_new_level(
    session_factory: sessionmaker[Session],
) -> None:
    engine = LevelRecordingEngine()
    subject = service(session_factory, engine)
    game_id = (await subject.start_game(OWNER, request("m1"), engine=EngineSettings(skill_level=3))).game_id

    await subject.set_level(OWNER, game_id, 18, request("m2"))
    await subject.play_move(OWNER, game_id, "e2e4", request("m3"))

    assert engine.levels == [18]


def test_application_layer_never_uses_synchronous_session_scope_directly() -> None:
    """Architectural guard: application services must offload DB I/O via `run_transaction`."""
    application_dir = Path(__file__).resolve().parents[2] / "src" / "yura_chess" / "application"
    forbidden = {"session_scope", "run_transaction_with_deadlock_retry"}
    violations: list[str] = []
    for path in sorted(application_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in forbidden:
                        violations.append(f"{path.name}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.Name) and node.id in forbidden:
                violations.append(f"{path.name}:{node.lineno} references {node.id}")
    assert violations == []


async def test_redelivered_start_continue_resign_claim_draw_and_undo_are_idempotent(
    session_factory: sessionmaker[Session],
) -> None:
    """Every replay-guarded entry point returns its exact stored result without double-mutating."""
    subject = service(session_factory, FakeEngine(("e7e5", "d7d5")))

    # 1. start_game redelivery opens exactly one game.
    req_start = request("redeliver-start")
    first_start = await subject.start_game(OWNER, req_start)
    second_start = await subject.start_game(OWNER, req_start)
    assert second_start == replace(first_start, replayed=True)
    game_id = first_start.game_id

    # 2. continue_game redelivery returns identical state.
    req_cont = request("redeliver-continue")
    first_cont = await subject.continue_game(OWNER, game_id, req_cont)
    second_cont = await subject.continue_game(OWNER, game_id, req_cont)
    assert second_cont == replace(first_cont, replayed=True)

    # 3. undo_turn redelivery takes back 1 full move, never 2.
    await subject.play_move(OWNER, game_id, "e2e4", request("redeliver-m1"))
    await subject.play_move(OWNER, game_id, "d2d4", request("redeliver-m2"))
    req_undo = request("redeliver-undo")
    first_undo = await subject.undo_turn(OWNER, game_id, req_undo)
    second_undo = await subject.undo_turn(OWNER, game_id, req_undo)
    assert first_undo.status is TurnStatus.OK
    assert second_undo == replace(first_undo, replayed=True)
    assert len(load(session_factory, game_id).moves) == 2

    # 4. resign redelivery returns identical GAME_OVER.
    req_resign = request("redeliver-resign")
    first_resign = await subject.resign(OWNER, game_id, req_resign)
    second_resign = await subject.resign(OWNER, game_id, req_resign)
    assert first_resign.status is TurnStatus.GAME_OVER
    assert second_resign == replace(first_resign, replayed=True)

    # 5. claim_draw redelivery on a threefold position returns identical GAME_OVER.
    draw_game = (await subject.start_game(OWNER, request("redeliver-draw-start"))).game_id
    with session_scope(session_factory) as session:
        GameRepository(session).append_moves(draw_game, OWNER, 1, KNIGHT_SHUFFLE)
    req_draw = request("redeliver-claim-draw")
    first_draw = await subject.claim_draw(OWNER, draw_game, req_draw)
    second_draw = await subject.claim_draw(OWNER, draw_game, req_draw)
    assert first_draw.status is TurnStatus.GAME_OVER
    assert first_draw.outcome is not None and first_draw.outcome.end is GameEnd.THREEFOLD_REPETITION
    assert second_draw == replace(first_draw, replayed=True)


async def test_concurrent_transaction_b_settlements_return_identical_winning_result(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Significant #3: racing Transaction B workers for one request must agree on the winner's answer."""
    from threading import Barrier

    subject = service(session_factory, FakeEngine(("e7e5", "d7d5")))
    started = await subject.start_game(OWNER, request("txb-start"))
    game_id = started.game_id
    move_req = request("txb-move")

    # Commit Transaction A once (player move e2e4 + pending engine turn), leaving replay unfinalized.
    with session_scope(session_factory) as session:
        repo = GameRepository(session)
        state = repo.load(game_id, OWNER)
        repo.record_request(
            move_req.skill_id,
            move_req.session_id,
            move_req.message_id,
            move_req.fingerprint,
            OWNER,
            game_id,
        )
        pending_state = repo.begin_engine_turn(game_id, OWNER, state.revision, "e2e4", "pending-token-1")

    barrier = Barrier(2, timeout=3.0)
    original_record = GameRepository.record_request

    def synchronized_record(self: GameRepository, *args: object, **kwargs: object):  # noqa: ANN202
        if kwargs.get("for_update"):
            barrier.wait()
        return original_record(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(GameRepository, "record_request", synchronized_record)

    first, second = await asyncio.gather(
        subject._play_engine_move(OWNER, pending_state, "pending-token-1", "e2e4", move_req),
        subject._play_engine_move(OWNER, pending_state, "pending-token-1", "e2e4", move_req),
    )

    assert first.status is TurnStatus.OK and second.status is TurnStatus.OK
    assert first.engine_move == second.engine_move
    assert first.moves == second.moves
    assert first.revision == second.revision
    assert {first.replayed, second.replayed} == {False, True}
    assert load(session_factory, game_id).moves == first.moves


async def test_concurrent_duplicate_transaction_a_resumes_winner_on_fresh_snapshot(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Significant #3: duplicate Transaction A losing the insert race must resume on a fresh snapshot."""
    from threading import Barrier

    subject = service(session_factory, FakeEngine(("e7e5", "d7d5")))
    started = await subject.start_game(OWNER, request("txa-start"))
    game_id = started.game_id
    move_req = request("txa-dup-move")

    # Synchronize both workers AFTER their initial SELECT in _find_replay (both now hold
    # REPEATABLE READ snapshots predating the winner's INSERT into request_replays & games).
    barrier = Barrier(2, timeout=3.0)
    original_find_replay = GameRepository._find_replay
    hits = 0

    def synchronized_find(
        self: GameRepository, skill_id: str, session_id: str, message_id: str, for_update: bool = False
    ):  # noqa: ANN202
        nonlocal hits
        result = original_find_replay(self, skill_id, session_id, message_id, for_update=for_update)
        if not for_update and message_id == move_req.message_id and result is None and hits < 2:
            hits += 1
            barrier.wait()
        return result

    monkeypatch.setattr(GameRepository, "_find_replay", synchronized_find)

    first, second = await asyncio.gather(
        subject.play_move(OWNER, game_id, "e2e4", move_req, expected_revision=1),
        subject.play_move(OWNER, game_id, "e2e4", move_req, expected_revision=1),
    )

    assert first.status is TurnStatus.OK and second.status is TurnStatus.OK
    assert first.moves == second.moves
    assert len(first.moves) == 2 and first.moves[0] == "e2e4"
    assert first.revision == second.revision
    assert load(session_factory, game_id).moves == first.moves
