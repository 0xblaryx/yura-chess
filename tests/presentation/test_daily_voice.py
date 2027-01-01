from __future__ import annotations

import re
from collections import Counter
from datetime import date, timedelta

import chess
import pytest
from sqlalchemy.orm import sessionmaker

from yura_chess.adapters.alice.models import TEXT_LIMIT, TTS_LIMIT
from yura_chess.application import puzzle_service
from yura_chess.domain.preferences import PauseStyle
from yura_chess.domain.puzzle import PuzzleAttempt, PuzzleAttemptStatus, catalogue, daily_catalogue
from yura_chess.presentation.move_speech import (
    PAUSE_MARKUP,
    PIECE_NAMES,
    PIECE_NAMES_PLURAL,
    SoundEvent,
    SoundLibrary,
    Speech,
    add_move_sounds,
    add_pauses,
)
from yura_chess.voice.normalizer import normalize

_SINGULAR_BY_NAME = {name: piece for piece, name in PIECE_NAMES.items()}
_PLURAL_BY_NAME = {name: piece for piece, name in PIECE_NAMES_PLURAL.items()}


def _assert_side_by_side_spoken(speech: Speech, board: chess.Board, puzzle_id: str) -> None:
    spoken = speech.spoken()
    assert len(speech.text) <= TEXT_LIMIT and len(spoken) <= TTS_LIMIT, puzzle_id
    assert spoken.startswith("<speaker ") and PAUSE_MARKUP in spoken, puzzle_id
    assert "горизонталь" not in speech.text, puzzle_id
    side = "белых" if board.turn == chess.WHITE else "черных"
    assert f"Ход {side}." in spoken or f"ход {side}." in spoken, puzzle_id
    # Side-to-move is read first so the solver hears their own pieces first.
    first_side = f"У {side}:"
    second_side = "У черных:" if board.turn == chess.WHITE else "У белых:"
    assert spoken.index(first_side) < spoken.index(second_side), puzzle_id
    expected = Counter(
        ("белых" if piece.color else "черных", piece.piece_type, chess.square_name(sq))
        for sq, piece in board.piece_map().items()
    )
    heard = Counter()
    for colour, listing in re.findall(r"У (белых|черных): ([^.]+)\.", spoken):
        for group in listing.split("; "):
            piece_word, squares_text = group.split(" ", 1)
            squares = squares_text.split(", ")
            lookup = _SINGULAR_BY_NAME if len(squares) == 1 else _PLURAL_BY_NAME
            assert piece_word in lookup, (puzzle_id, group)
            piece_type = lookup[piece_word]
            for square in squares:
                assert re.fullmatch(r"[а-яё]+ [а-яё]+", square), puzzle_id
                (token,) = normalize(square).signature
                heard[colour, piece_type, token.value] += 1
    assert heard == expected, puzzle_id


def test_each_daily_position_is_fully_spoken_with_sound_and_extended_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    service = puzzle_service.PuzzleService(sessionmaker())
    sounds = SoundLibrary("alice-sounds-game-boot-1.opus", "", "", "", "")
    day = date(2027, 1, 1)
    monkeypatch.setattr(puzzle_service, "_moscow_day", lambda: day)
    heard_ids = set()
    for _ in range(1000):
        puzzle = puzzle_service._daily_puzzle(day)
        attempt = PuzzleAttempt(
            owner_key="p" * 64,
            puzzle_id=puzzle_service._daily_key(day),
            node=0,
            mistakes=0,
            hints=0,
            streak=0,
            status=PuzzleAttemptStatus.ACTIVE,
            revision=1,
        )
        opening = service.present(puzzle_service.OpenPuzzle(puzzle, attempt))
        paused = add_pauses(opening.speech, PauseStyle.EXTENDED)
        speech = add_move_sounds(paused, SoundEvent.START, None, None, True, sounds)
        board = chess.Board(puzzle.fen)
        board.push_uci(puzzle.moves[0])
        _assert_side_by_side_spoken(speech, board, puzzle.id)
        heard_ids.add(puzzle.id)
        day += timedelta(days=1)
    assert heard_ids == {puzzle.id for puzzle in daily_catalogue()}


def test_each_practice_position_is_fully_spoken_with_sound_and_extended_pauses() -> None:
    service = puzzle_service.PuzzleService(sessionmaker())
    sounds = SoundLibrary("alice-sounds-game-boot-1.opus", "", "", "", "")
    for puzzle in catalogue():
        board = chess.Board(puzzle.fen)
        for node in range(1, len(puzzle.moves), 2):
            board.push_uci(puzzle.moves[node - 1])
            attempt = PuzzleAttempt(
                owner_key="p" * 64,
                puzzle_id=puzzle.id,
                node=0 if node == 1 else node,
                mistakes=0,
                hints=0,
                streak=0,
                status=PuzzleAttemptStatus.ACTIVE,
                revision=1,
            )
            lead = "Тренировка. " if node == 1 else "Повторяю. "
            opening = service.present(puzzle_service.OpenPuzzle(puzzle, attempt), lead=lead)
            paused = add_pauses(opening.speech, PauseStyle.EXTENDED)
            speech = add_move_sounds(paused, SoundEvent.START, None, None, True, sounds)
            _assert_side_by_side_spoken(speech, board, puzzle.id)
            if node < len(puzzle.moves) - 1:
                board.push_uci(puzzle.moves[node])
