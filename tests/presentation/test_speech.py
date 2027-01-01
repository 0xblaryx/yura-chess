"""Everything the skill says must be complete without a screen.

The pronunciation is checked against the normaliser: whatever the skill spells
out has to parse back into the same square, otherwise the player cannot repeat
what they just heard.
"""

from __future__ import annotations

import chess
import pytest

from yura_chess.adapters.alice.models import TTS_LIMIT
from yura_chess.domain.game import GameStatus, PlayerColor
from yura_chess.domain.preferences import NotationStyle, PauseStyle
from yura_chess.domain.results import GameEnd, GameOutcome, TurnResult, TurnStatus
from yura_chess.presentation.move_speech import (
    ENGINE_MOVE_PREFIX,
    PAUSE_MARKUP,
    PLAYER_MOVE_PREFIX,
    SoundEvent,
    SoundLibrary,
    Speech,
    add_move_sounds,
    add_pauses,
    add_sound,
    describe_move,
    describe_played_move,
    spell_slowly,
    spell_square,
)
from yura_chess.presentation.position_speech import (
    POSITION_DONE,
    POSITION_IDLE,
    POSITION_NEXT_SIDE,
    PositionQuery,
    answer_position_query,
    read_board,
)
from yura_chess.presentation.response_composer import HARDER_REMATCH_COMMAND, NEXT_STEP_PROMPT, compose_turn
from yura_chess.voice.normalizer import normalize
from yura_chess.voice.types import TokenKind

PROMOTION_FEN = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
EN_PASSANT_FEN = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"
CASTLING_FEN = "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1"
CAPTURE_FEN = "4k3/8/8/8/8/8/8/R2q1K2 w - - 0 1"
MATE_IN_ONE_FEN = "6k1/5ppp/8/8/8/8/8/R6K w - - 0 1"
DENSE_FEN = "r1bq1rk1/pp2ppbp/2np1np1/2p5/2P1P3/2NP1NP1/PP2BP1P/R1BQ1RK1 w - - 0 9"


def _result(status: TurnStatus, **kwargs: object) -> TurnResult:
    defaults: dict[str, object] = {
        "game_id": "g1",
        "revision": 1,
        "fen": chess.STARTING_FEN,
        "moves": (),
        "player_color": PlayerColor.WHITE,
        "game_status": GameStatus.ACTIVE,
    }
    return TurnResult(status=status, **{**defaults, **kwargs})  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["a1", "e4", "g7", "h8", "c3", "f2", "b5", "d6"])
def test_spelled_squares_parse_back_into_the_same_square(name: str) -> None:
    signature = normalize(spell_square(name)).signature

    assert len(signature) == 1
    assert signature[0].kind is TokenKind.SQUARE
    assert signature[0].value == name


def test_display_text_keeps_algebraic_squares_and_tts_spells_them() -> None:
    speech = describe_move(chess.Board(), chess.Move.from_uci("e2e4"))

    assert speech.text == "пешка e2 e4."
    assert speech.tts == "пешка е два е четыре."


def test_no_separate_tts_when_pronunciation_matches_the_text() -> None:
    speech = Speech.of("Партия окончена.")

    assert speech.tts is None
    assert speech.spoken() == "Партия окончена."


def test_one_sound_is_added_to_tts_without_changing_visible_or_spoken_words() -> None:
    library = SoundLibrary("start.opus", "move.opus", "check.opus", "mate.opus", "dialogs-upload/skill/audio.opus")
    speech = add_sound(Speech.of("Задача решена."), SoundEvent.SUCCESS, True, library)

    assert speech.text == "Задача решена."
    assert speech.tts == '<speaker audio="dialogs-upload/skill/audio.opus"> Задача решена.'


def test_each_half_of_a_turn_is_sounded_on_the_words_that_name_its_move() -> None:
    library = SoundLibrary(
        "alice-sounds-start.opus",
        "alice-sounds-move.opus",
        "alice-sounds-check.opus",
        "alice-sounds-mate.opus",
        "alice-sounds-win.opus",
    )
    both = Speech.of(f"{PLAYER_MOVE_PREFIX}e2 e4. {ENGINE_MOVE_PREFIX}пешка e7 e5.")

    sounded = add_move_sounds(both, None, SoundEvent.MOVE, SoundEvent.CHECK, True, library)

    assert sounded.text == both.text
    assert sounded.tts == (
        '<speaker audio="alice-sounds-move.opus"> Ваш ход: е два е четыре. '
        '<speaker audio="alice-sounds-check.opus"> Мой ход. пешка е семь е пять.'
    )


def test_a_move_the_answer_does_not_name_is_never_sounded() -> None:
    """A settled or raced engine reply carries a move whose words it never says."""
    library = SoundLibrary(
        "alice-sounds-start.opus",
        "alice-sounds-move.opus",
        "alice-sounds-check.opus",
        "alice-sounds-mate.opus",
        "alice-sounds-win.opus",
    )
    silent = Speech.of("Ваш ход.")

    assert add_move_sounds(silent, None, SoundEvent.CHECK, None, True, library) == silent
    # An answer-level cue belongs to no ply and is not withheld with them.
    assert add_move_sounds(silent, SoundEvent.START, SoundEvent.CHECK, None, True, library).tts == (
        '<speaker audio="alice-sounds-start.opus"> Ваш ход.'
    )


def test_disabled_or_untrusted_sound_markup_is_not_added() -> None:
    library = SoundLibrary('bad"> injected', "move", "check", "mate", "success")
    speech = Speech.of("Новая партия.")

    assert add_sound(speech, SoundEvent.START, False, library) == speech
    assert add_sound(speech, SoundEvent.START, True, library) == speech


def test_capture_check_castling_and_promotion_are_named_unambiguously() -> None:
    capture = describe_move(chess.Board(CAPTURE_FEN), chess.Move.from_uci("a1d1"))
    castling = describe_move(chess.Board(CASTLING_FEN), chess.Move.from_uci("e1c1"))
    promotion = describe_move(chess.Board(PROMOTION_FEN), chess.Move.from_uci("a7a8q"))
    en_passant = describe_move(chess.Board(EN_PASSANT_FEN), chess.Move.from_uci("e5d6"))
    mate = describe_move(chess.Board(MATE_IN_ONE_FEN), chess.Move.from_uci("a1a8"))

    assert capture.text == "ладья a1 берет ферзя на d1."
    assert castling.text == "Длинная рокировка."
    assert "и превращается в ферзя" in promotion.text
    assert "на проходе" in en_passant.text
    assert mate.text.endswith("Мат.")


def test_move_described_from_the_resulting_position_names_the_piece() -> None:
    board = chess.Board()
    board.push_uci("g1f3")

    assert describe_played_move(board, chess.Move.from_uci("g1f3")).text == "конь g1 f3."


def test_square_contents_can_be_asked_for() -> None:
    answer = answer_position_query("что на е пять", chess.Board(EN_PASSANT_FEN))
    empty = answer_position_query("какая фигура на а один", chess.Board(EN_PASSANT_FEN))

    assert answer.query is PositionQuery.SQUARE
    assert answer.speech.text == "На e5 — пешка белых."
    assert empty.speech.text == "Поле a1 пустое."


def test_piece_kind_locations_can_be_asked_for_one_side() -> None:
    answer = answer_position_query("где стоят белые ладьи", chess.Board(CASTLING_FEN))

    assert answer.query is PositionQuery.PIECE_KIND
    assert answer.speech.text == "Белые ладьи: a1, h1."


def test_piece_kind_reports_both_sides_when_no_colour_is_named() -> None:
    answer = answer_position_query("где ладьи", chess.Board(CASTLING_FEN))

    assert "белые ладьи: a1, h1".capitalize() in answer.speech.text
    assert "ладьи черных нет" in answer.speech.text


def test_all_pieces_of_one_side_can_be_asked_for() -> None:
    answer = answer_position_query("какие фигуры у черных", chess.Board(CASTLING_FEN))

    assert answer.query is PositionQuery.SIDE
    assert answer.speech.text == "У черных: король e8."


def test_whole_position_is_read_side_by_side_with_continuation_and_terminal_end() -> None:
    board = chess.Board()
    first = answer_position_query("какая позиция", board, player=chess.WHITE)
    second = answer_position_query("дальше", board, page=first.page, player=chess.WHITE)
    third = answer_position_query("дальше", board, page=second.page, player=chess.WHITE)
    legacy = answer_position_query("дальше", board, page=3, player=chess.WHITE)

    assert first.query is PositionQuery.WHOLE_BOARD
    assert first.page == POSITION_NEXT_SIDE and first.has_next
    assert first.speech.text.startswith("У белых:")
    assert "Скажите «дальше», чтобы услышать фигуры черных." in first.speech.text
    assert second.page == POSITION_DONE and not second.has_next
    assert second.speech.text.startswith("У черных:")
    assert "дальше" not in second.speech.text
    assert third.page == POSITION_DONE and not third.has_next
    assert "уже прочитана" in third.speech.text
    assert legacy == third
    assert read_board(board, POSITION_IDLE, first_side=chess.WHITE).speech == first.speech


def test_player_side_is_read_first_even_when_opponent_is_to_move() -> None:
    board = chess.Board()  # White to move, player is Black.
    first = answer_position_query("какая позиция", board, player=chess.BLACK)
    second = answer_position_query("дальше", board, page=first.page, player=chess.BLACK)

    assert first.speech.text.startswith("У черных:")
    assert "фигуры белых" in first.speech.text
    assert second.speech.text.startswith("У белых:")


def test_sparse_and_dense_piece_threshold_boundary_and_unequal_sides() -> None:
    # Exactly 12 pieces: single turn, both sides, terminal cursor.
    twelve = chess.Board("4k3/ppp5/8/8/8/8/PPPPPP2/R3K3 w - - 0 1")
    assert twelve.occupied.bit_count() == 12
    sparse = read_board(twelve, first_side=chess.WHITE)
    assert not sparse.has_next
    assert sparse.page == POSITION_DONE
    assert "У белых:" in sparse.speech.text and "У черных:" in sparse.speech.text
    assert "дальше" not in sparse.speech.text
    after_sparse = answer_position_query("дальше", twelve, page=sparse.page, player=chess.WHITE)
    assert "уже прочитана" in after_sparse.speech.text

    # Exactly 13 pieces across both sides: two turns.
    thirteen = chess.Board("4k3/pppp4/8/8/8/8/PPPPPP2/R3K3 w - - 0 1")
    assert thirteen.occupied.bit_count() == 13
    dense = read_board(thirteen, first_side=chess.WHITE)
    assert dense.has_next
    assert dense.page == POSITION_NEXT_SIDE
    assert dense.speech.text.startswith("У белых:")
    assert "У черных:" not in dense.speech.text

    # 13 pieces on one side only: no empty second page.
    one_side = chess.Board("8/8/8/8/8/8/PPPPPPPP/RNBQK3 w - - 0 1")
    assert one_side.occupied.bit_count() == 13
    single = read_board(one_side, first_side=chess.BLACK)
    assert not single.has_next
    assert single.page == POSITION_DONE
    assert single.speech.text.startswith("У белых:")
    assert "фигур нет" not in single.speech.text


def test_standalone_next_from_idle_reads_first_side_instead_of_skipping_it() -> None:
    board = chess.Board()
    started = answer_position_query("дальше", board, page=POSITION_IDLE, player=chess.WHITE)

    assert started.page == POSITION_NEXT_SIDE and started.has_next
    assert started.speech.text.startswith("У белых:")


@pytest.mark.parametrize(
    "utterance",
    ["прочитай всю позицию", "прочитай позицию целиком", "всю доску", "прочитай доску полностью"],
)
def test_an_explicit_whole_board_request_is_read_without_a_continuation(utterance: str) -> None:
    board = chess.Board(DENSE_FEN)
    answer = answer_position_query(utterance, board, player=chess.WHITE)

    assert answer.query is PositionQuery.WHOLE_BOARD
    assert answer.page == POSITION_DONE
    assert not answer.has_next
    assert "дальше" not in answer.speech.text
    assert "У белых:" in answer.speech.text and "У черных:" in answer.speech.text
    assert len(answer.speech.spoken()) < TTS_LIMIT


def test_a_fresh_board_request_restarts_from_the_top() -> None:
    board = chess.Board(DENSE_FEN)
    paged = answer_position_query("дальше", board, page=POSITION_NEXT_SIDE, player=chess.WHITE)
    again = answer_position_query("какая позиция", board, page=paged.page, player=chess.WHITE)

    assert paged.page == POSITION_DONE
    assert again.page == POSITION_NEXT_SIDE
    assert again.speech.text.startswith("У белых:")


@pytest.mark.parametrize("utterance", ["еще раз позицию", "повтори позицию"])
def test_asking_for_the_position_again_rereads_it_instead_of_continuing(utterance: str) -> None:
    board = chess.Board(DENSE_FEN)
    answer = answer_position_query(utterance, board, page=POSITION_NEXT_SIDE, player=chess.WHITE)

    assert answer.page == POSITION_NEXT_SIDE
    assert answer.speech.text.startswith("У белых:")


def test_a_board_without_pieces_says_so_instead_of_reading_ranks() -> None:
    answer = read_board(chess.Board(None))

    assert answer.query is PositionQuery.WHOLE_BOARD
    assert not answer.has_next
    assert answer.page == POSITION_IDLE
    assert answer.speech.text == "На доске нет фигур."


def test_a_possessive_names_the_side_when_the_asker_colour_is_known() -> None:
    board = chess.Board(CASTLING_FEN)
    mine = answer_position_query("где моя ладья", board, player=chess.WHITE)
    yours = answer_position_query("где твоя ладья", board, player=chess.BLACK)
    opponent_king = answer_position_query("где король соперника", board, player=chess.WHITE)
    my_opponent_king = answer_position_query("где король моего соперника", board, player=chess.WHITE)
    my_opponent_king_black = answer_position_query("где король моего соперника", board, player=chess.BLACK)
    relayed_king = answer_position_query("спроси у юры где мой король", board, player=chess.WHITE)
    unknown = answer_position_query("где моя ладья", board)

    assert mine.query is PositionQuery.PIECE_KIND
    assert mine.speech.text == "Белые ладьи: a1, h1."
    assert yours.speech.text == "Белые ладьи: a1, h1."
    assert opponent_king.query is PositionQuery.PIECE_KIND
    assert opponent_king.speech.text == "Черные короли: e8."
    assert my_opponent_king.speech.text == "Черные короли: e8."
    assert my_opponent_king_black.speech.text == "Белые короли: e1."
    assert relayed_king.speech.text == "Белые короли: e1."
    assert unknown.speech.text == "Белые ладьи: a1, h1; ладьи черных нет."


@pytest.mark.parametrize(
    ("utterance", "player", "expected_prefix"),
    [
        ("где мои фигуры", chess.WHITE, "У белых:"),
        ("какие у меня фигуры", chess.BLACK, "У черных:"),
        ("мои фигуры", chess.BLACK, "У черных:"),
        ("где твои фигуры", chess.WHITE, "У черных:"),
        ("где на доске твои фигуры", chess.WHITE, "У черных:"),
        ("какие фигуры у тебя на доске", chess.WHITE, "У черных:"),
        ("какие у тебя фигуры", chess.WHITE, "У черных:"),
        ("где фигуры соперника", chess.WHITE, "У черных:"),
        ("фигуры соперника", chess.BLACK, "У белых:"),
        ("прочитай соперника", chess.WHITE, "У черных:"),
        ("ваши фигуры", chess.WHITE, "У черных:"),
    ],
)
def test_owned_and_opponent_side_queries_read_the_requested_side(
    utterance: str, player: chess.Color, expected_prefix: str
) -> None:
    board = chess.Board()
    answer = answer_position_query(utterance, board, player=player)

    assert answer.query is PositionQuery.SIDE
    assert answer.page == POSITION_IDLE
    assert answer.speech.text.startswith(expected_prefix)
    assert "дальше" not in answer.speech.text


@pytest.mark.parametrize("utterance", ["какая моя позиция", "какая у меня позиция", "покажи мне позицию"])
def test_a_possessive_without_a_named_piece_still_reads_the_board(utterance: str) -> None:
    answer = answer_position_query(utterance, chess.Board(), player=chess.WHITE)

    assert answer.query is PositionQuery.WHOLE_BOARD
    assert answer.page == POSITION_NEXT_SIDE
    assert answer.has_next


def test_slow_repeat_spells_the_coordinate_and_leaves_the_board_untouched() -> None:
    board = chess.Board()
    before = board.fen()
    answer = answer_position_query("повтори медленно е четыре", board)

    assert answer.query is PositionQuery.SLOW_SQUARE
    assert answer.speech.text == "Поле e4: вертикаль e, горизонталь 4."
    assert answer.speech.tts == spell_slowly("e4").tts
    assert "Вертикаль — е" in answer.speech.spoken()
    assert board.fen() == before


@pytest.mark.parametrize(
    "utterance",
    [
        "как ты пошла",
        "как ты пошёл",
        "как ты походила",
        "напомни свой ход",
        "напомни, как ты пошла",
        "напомни ход",
    ],
)
def test_asking_how_the_opponent_moved_reads_the_move_and_not_the_board(utterance: str) -> None:
    board = chess.Board()
    board.push_uci("e2e4")

    answer = answer_position_query(utterance, board)

    assert answer.query is PositionQuery.LAST_MOVE
    assert answer.speech.text == "Последний ход: пешка e2 e4."


@pytest.mark.parametrize(
    "utterance",
    [
        "а как вы сходили",
        "как вы как вы сходили",
        "как сходили черные",
        "а какой был прошлый ход",
        "алиса повтори предыдущий ход",
        "какой твой ход был последний",
        "назови предыдущий ход",
        "ну ка повтори ход",
        "повтори ход последний",
        "повторите ход",
        "повтори пожалуйста ход",
        "повтори ход пожалуйста",
        "повтори твой ход",
        "можешь повторить свой ход",
        "повтори ход еще раз",
        "повтори ход который ты сделала",
        "повтори ход который был твой",
        "свой ход повтори",
        "повтори ход свой",
        "повторить свой ход",
        "еще раз назови ход",
        "какой ход",
        "а какой ход",
        "то какой ход",
        "какой ход ты сделал",
        "ты какой ход последний сделала",
        "а какой ход последний ты сделал",
        "какой ход ты только что говорил",
    ],
)
def test_captured_last_move_requests_read_canonical_history(utterance: str) -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    before = board.fen()

    answer = answer_position_query(utterance, board)

    assert answer.query in {PositionQuery.LAST_MOVE, PositionQuery.HISTORY}
    assert "e7 e5" in answer.speech.text
    assert board.fen() == before


def test_plural_move_repeat_request_asks_for_scope() -> None:
    answer = answer_position_query("повтори ходы", chess.Board())

    assert answer.query is PositionQuery.MOVE_SCOPE
    assert answer.speech.text == "Уточните: повторить последний ход или продиктовать всю партию?"


def test_mate_statement_checks_the_position_without_changing_it() -> None:
    mate = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    checked = chess.Board("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1")
    stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    positions = {
        "шах и мат": (mate, "Да, на доске мат."),
        "есть ли шах и мат": (checked, "Мата нет. Сейчас шах."),
        "мат": (checked, "Мата нет. Сейчас шах."),
        "на доске мат": (stalemate, "Мата нет. На доске пат."),
        "я спрашиваю на доске мат": (chess.Board(), "Сейчас мата нет."),
    }

    for utterance, (board, expected) in positions.items():
        before = board.fen()
        answer = answer_position_query(utterance, board)
        assert answer.query is PositionQuery.MATE
        assert answer.speech.text == expected
        assert board.fen() == before

    assert answer_position_query("есть ли шах и мат", mate).speech.text == "Да, на доске мат."
    assert answer_position_query("есть ли шах и мат", stalemate).speech.text == "Мата нет. На доске пат."
    assert answer_position_query("есть ли шах и мат", chess.Board()).speech.text == "Сейчас мата нет."


def test_last_move_turn_and_check_can_be_asked_by_voice() -> None:
    board = chess.Board()
    no_move = answer_position_query("какой последний ход", board)
    board.push_uci("e2e4")
    last_move = answer_position_query("какой был последний ход", board)
    code_repeat = answer_position_query("повтори код", board)
    turn = answer_position_query("чей ход", board)
    turn_now = answer_position_query("чей сейчас ход", board)
    no_check = answer_position_query("есть ли шах сейчас", board)
    checked = chess.Board("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1")
    check = answer_position_query("кто под шахом", checked)
    mate = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")

    assert no_move.query is PositionQuery.LAST_MOVE
    assert no_move.speech.text == "Ходов еще не было."
    assert last_move.speech.text == "Последний ход: пешка e2 e4."
    assert code_repeat.speech.text == "Последний ход: пешка e2 e4."
    assert turn.speech.text == "Сейчас ход черных."
    assert turn_now.speech.text == "Сейчас ход черных."
    assert no_check.speech.text == "Сейчас шаха нет."
    assert check.speech.text == "Шах черному королю."
    for remark in ("шах", "тебе шах", "у тебя шах", "мне шах", "вам шах"):
        assert answer_position_query(remark, board).speech.text == "Сейчас шаха нет.", remark
        assert answer_position_query(remark, checked).speech.text == "Шах черному королю.", remark
        assert answer_position_query(remark, mate).speech.text == "Шах и мат черному королю.", remark


@pytest.mark.parametrize(
    "utterance",
    [
        "какой твой ход",
        "какой был твой ход",
        "алиса какой был твой ход",
        "ну юра какой твой последний ход",
        "какой ваш ход",
        "алиса как ты сходила",
        "как ты сходил",
        "еще раз какой твой ход",
        "какой ты ход сейчас сделала",
        "еще раз повтори свой код",
        "свой ход повтори",
        "какой твой код",
        "повтори свой код",
    ],
)
def test_opponent_move_query_answers_last_opponent_move_and_current_turn(utterance: str) -> None:
    board = chess.Board()
    for move in ("e2e4", "e7e5", "g1f3"):
        board.push_uci(move)

    answer = answer_position_query(utterance, board, player=chess.WHITE)

    assert answer.query is PositionQuery.LAST_MOVE
    assert answer.speech.text == "Последний ход Юры: пешка e7 e5. Сейчас ход черных."
    assert board.fen() == "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"


def test_first_person_move_query_reads_the_players_own_last_move() -> None:
    board = chess.Board()
    for move in ("e2e4", "e7e5"):
        board.push_uci(move)

    white = answer_position_query("как я сходил", board, player=chess.WHITE)
    black = answer_position_query("как я сходил", board, player=chess.BLACK)

    assert white.query is PositionQuery.HISTORY
    assert "пешка e2 e4" in white.speech.text
    assert black.query is PositionQuery.HISTORY
    assert "пешка e7 e5" in black.speech.text


def test_opponent_move_query_handles_no_opponent_move_without_clarifying() -> None:
    board = chess.Board()

    for utterance in ("какой твой ход", "какой был твой ход", "как ты сходила", "повтори свой код"):
        answer = answer_position_query(utterance, board, player=chess.WHITE)
        assert answer.query is PositionQuery.LAST_MOVE
        assert answer.speech.text == "Юра еще не ходил. Сейчас ход белых."


def test_opponent_move_query_uses_the_other_side_when_player_is_black() -> None:
    board = chess.Board()
    for move in ("e2e4", "e7e5"):
        board.push_uci(move)

    for utterance in ("какой у тебя ход", "какой был твой ход", "как ты сходила"):
        answer = answer_position_query(utterance, board, player=chess.BLACK)
        assert answer.speech.text == "Последний ход Юры: пешка e2 e4. Сейчас ход белых."


def test_opponent_move_query_does_not_announce_a_turn_after_the_game_finished() -> None:
    board = chess.Board()
    board.push_uci("e2e4")

    for utterance in ("какой твой ход", "какой был твой ход"):
        answer = answer_position_query(utterance, board, player=chess.WHITE, finished=True)
        assert answer.speech.text == "Юра еще не ходил. Партия завершена."


def test_opponent_move_query_reports_a_pending_engine_turn_without_claiming_it_is_ready() -> None:
    board = chess.Board()

    for utterance in ("какой твой ход", "какой был твой ход"):
        answer = answer_position_query(utterance, board, player=chess.WHITE, engine_pending=True)
        assert answer.speech.text == "Юра еще не ходил. Юра готовит ход. Скажите «продолжаем»."


def test_opponent_move_query_does_not_name_a_puzzle_side_yura() -> None:
    board = chess.Board()

    for utterance in ("какой твой ход", "какой был твой ход"):
        answer = answer_position_query(utterance, board, player=chess.WHITE, opponent_name=None)
        assert answer.speech.text == "Ходов еще не было. Сейчас ход белых."


def test_player_last_move_ownership_and_additional_recall_forms() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")

    for utterance in ("мой последний ход", "какой был мой последний ход"):
        own = answer_position_query(utterance, board, player=chess.WHITE)
        assert own.query is PositionQuery.HISTORY
        assert "e2 e4" in own.speech.text
        assert "e7 e5" not in own.speech.text

    for utterance in ("какой ход был", "какой сейчас был ход", "еще раз ход", "еще раз какой ход"):
        last = answer_position_query(utterance, board, player=chess.WHITE)
        assert last.query is PositionQuery.LAST_MOVE
        assert "e7 e5" in last.speech.text

    opponent = answer_position_query("какой ход был у тебя", board, player=chess.WHITE)
    assert "Последний ход Юры: пешка e7 e5." in opponent.speech.text

    # Fresh puzzle with only Black's setup move must not claim it as White's last move.
    puzzle_board = chess.Board("4k3/8/8/8/8/8/8/4K2R b - - 0 1")
    puzzle_board.push_uci("e8f8")
    fresh_own = answer_position_query("мой последний ход", puzzle_board, player=chess.WHITE, opponent_name=None)
    assert "e8 f8" not in fresh_own.speech.text


def test_previous_moves_can_be_selected_by_distance_and_colour() -> None:
    board = chess.Board()
    for move in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"):
        board.push_uci(move)

    fourth_black = answer_position_query("что сделали черные четыре хода назад", board)
    fourth_overall = answer_position_query("что было четыре хода назад", board)
    last_black = answer_position_query("какой был последний ход черных", board)

    assert fourth_black.query is PositionQuery.HISTORY
    assert "пешка e7 e5" in fourth_black.speech.text
    assert "слон f1 b5" in fourth_overall.speech.text
    assert "конь g8 f6" in last_black.speech.text


def test_moves_can_be_selected_by_their_number_from_the_start() -> None:
    board = chess.Board()
    for move in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"):
        board.push_uci(move)

    second_black = answer_position_query("какой был второй ход черных", board)
    first_overall = answer_position_query("какой был первый ход", board)
    third_white = answer_position_query("назови третий ход белых", board)
    digits = answer_position_query("какой был 2 ход черных", board)

    assert second_black.query is PositionQuery.NUMBERED_MOVE
    assert second_black.speech.text == "Второй ход черных: конь b8 c6."
    assert first_overall.speech.text == "Первый ход: пешка e2 e4."
    assert third_white.speech.text == "Третий ход белых: слон f1 b5."
    assert digits.speech.text == second_black.speech.text


def test_a_move_number_the_game_never_reached_is_answered_honestly() -> None:
    board = chess.Board()
    board.push_uci("e2e4")

    answer = answer_position_query("какой был десятый ход", board)

    assert answer.query is PositionQuery.NUMBERED_MOVE
    assert answer.speech.text == "Не могу найти такой ход: в партии был только один ход."


def test_counting_back_still_wins_over_the_move_number() -> None:
    board = chess.Board()
    for move in ("e2e4", "e7e5", "g1f3"):
        board.push_uci(move)

    answer = answer_position_query("что было два хода назад", board)

    assert answer.query is PositionQuery.HISTORY
    assert "пешка e7 e5" in answer.speech.text


def test_a_single_rank_can_be_read_on_its_own() -> None:
    board = chess.Board()
    board.push_uci("e2e4")

    who = answer_position_query("кто стоит на седьмой горизонтали", board)
    what = answer_position_query("какая позиция на четвертой горизонтали", board)
    empty = answer_position_query("что находится на пятой горизонтали", board)

    assert who.query is PositionQuery.RANK
    assert who.speech.text.startswith("Седьмая горизонталь: черные — пешка a7")
    assert what.speech.text == "Четвертая горизонталь: белые — пешка e4."
    assert empty.speech.text == "Пятая горизонталь пуста."


def test_history_query_reports_when_the_game_is_too_short() -> None:
    board = chess.Board()
    board.push_uci("e2e4")

    answer = answer_position_query("что сделали черные два хода назад", board)

    assert answer.query is PositionQuery.HISTORY
    assert answer.speech.text == "Ходов у черных еще не было."


def test_engine_move_answer_is_complete_without_any_screen_information() -> None:
    board = chess.Board()
    speech = compose_turn(_result(TurnStatus.OK, engine_move="e2e4"), board)

    assert speech.text == "Мой ход. пешка e2 e4."
    assert speech.tts == "Мой ход. пешка е два е четыре."


def test_engine_move_is_described_without_the_previous_position() -> None:
    board = chess.Board()
    board.push_uci("e2e4")
    speech = compose_turn(_result(TurnStatus.OK, engine_move="e2e4", fen=board.fen()))

    assert speech.text == "Мой ход. пешка e2 e4."


def test_pending_engine_reply_tells_the_player_the_move_is_kept() -> None:
    speech = compose_turn(_result(TurnStatus.ENGINE_UNAVAILABLE, player_move="e2e4"))

    assert "записан" in speech.text
    assert "продолжаем" in speech.text


def test_pending_engine_opening_does_not_claim_a_move_the_player_never_made() -> None:
    speech = compose_turn(_result(TurnStatus.ENGINE_UNAVAILABLE))

    assert "записан" not in speech.text
    assert "первым ходом" in speech.text
    assert "продолжаем" in speech.text


def test_checkmate_names_the_winner_from_the_player_side() -> None:
    speech = compose_turn(
        _result(
            TurnStatus.GAME_OVER,
            outcome=GameOutcome(GameEnd.CHECKMATE, PlayerColor.BLACK),
            game_status=GameStatus.FINISHED,
        )
    )

    assert speech.text == f"Мат. Черные выиграли. Вы проиграли. {NEXT_STEP_PROMPT}"


def test_a_won_game_offers_the_harder_rematch_by_its_command() -> None:
    speech = compose_turn(
        _result(
            TurnStatus.GAME_OVER,
            outcome=GameOutcome(GameEnd.CHECKMATE, PlayerColor.WHITE),
            game_status=GameStatus.FINISHED,
        ),
        harder_level=17,
    )

    assert speech.text == (
        "Мат. Белые выиграли. Вы выиграли. Можно сыграть реванш посложнее — на уровне 17. "
        f"Для этого скажите: «{HARDER_REMATCH_COMMAND}». Еще можно разобрать партию или решить задачу."
    )
    assert NEXT_STEP_PROMPT not in speech.text


def test_the_harder_offer_is_never_made_while_the_game_goes_on() -> None:
    speech = compose_turn(_result(TurnStatus.OK), harder_level=17)

    assert HARDER_REMATCH_COMMAND not in speech.text


def test_a_finished_game_ends_by_naming_what_to_do_next() -> None:
    speech = compose_turn(
        _result(
            TurnStatus.GAME_OVER,
            outcome=GameOutcome(GameEnd.RESIGNATION, PlayerColor.BLACK),
            game_status=GameStatus.RESIGNED,
        )
    )

    assert speech.text == f"Вы сдались. Партия окончена. {NEXT_STEP_PROMPT}"


def test_a_game_still_being_played_is_not_told_what_to_do_next() -> None:
    speech = compose_turn(_result(TurnStatus.OK))

    assert NEXT_STEP_PROMPT not in speech.text


def test_what_to_do_next_is_named_after_every_sound_of_the_answer() -> None:
    library = SoundLibrary(
        "alice-sounds-start.opus",
        "alice-sounds-move.opus",
        "alice-sounds-check.opus",
        "alice-sounds-mate.opus",
        "alice-sounds-win.opus",
    )
    board = chess.Board(MATE_IN_ONE_FEN)
    move = chess.Move.from_uci("a1a8")
    after = board.copy(stack=False)
    after.push(move)
    speech = compose_turn(
        _result(
            TurnStatus.GAME_OVER,
            engine_move=move.uci(),
            fen=after.fen(),
            player_color=PlayerColor.BLACK,
            game_status=GameStatus.FINISHED,
            outcome=GameOutcome(GameEnd.CHECKMATE, PlayerColor.WHITE),
        ),
        board,
    )

    sounded = add_move_sounds(speech, None, SoundEvent.MOVE, SoundEvent.CHECKMATE, True, library)

    assert sounded.spoken().count("<speaker") == 1
    assert sounded.spoken().endswith(NEXT_STEP_PROMPT)


def test_engine_check_is_not_announced_twice_by_commentary() -> None:
    board = chess.Board("k6r/8/8/8/8/8/8/4K3 b - - 0 1")
    move = chess.Move.from_uci("h8e8")
    after = board.copy(stack=False)
    after.push(move)

    speech = compose_turn(
        _result(TurnStatus.OK, engine_move=move.uci(), fen=after.fen(), player_color=PlayerColor.WHITE),
        board,
        commentary="Вам шах.",
    )

    assert speech.text.lower().count("шах") == 1


def test_engine_checkmate_is_not_announced_twice() -> None:
    board = chess.Board(MATE_IN_ONE_FEN)
    move = chess.Move.from_uci("a1a8")
    after = board.copy(stack=False)
    after.push(move)

    speech = compose_turn(
        _result(
            TurnStatus.GAME_OVER,
            engine_move=move.uci(),
            fen=after.fen(),
            player_color=PlayerColor.BLACK,
            game_status=GameStatus.FINISHED,
            outcome=GameOutcome(GameEnd.CHECKMATE, PlayerColor.WHITE),
        ),
        board,
    )

    assert speech.text.count("Мат.") == 1


@pytest.mark.parametrize(
    ("end", "expected"),
    [
        (GameEnd.STALEMATE, "Пат. Ничья."),
        (GameEnd.FIFTY_MOVES, "Правило пятидесяти ходов. Ничья."),
        (GameEnd.THREEFOLD_REPETITION, "Троекратное повторение позиции. Ничья."),
    ],
)
def test_draws_are_named_by_their_rule(end: GameEnd, expected: str) -> None:
    speech = compose_turn(_result(TurnStatus.GAME_OVER, outcome=GameOutcome(end), game_status=GameStatus.FINISHED))

    assert speech.text == f"{expected} {NEXT_STEP_PROMPT}"


@pytest.mark.parametrize(
    "status",
    [
        TurnStatus.NOT_PLAYER_TURN,
        TurnStatus.GAME_ALREADY_FINISHED,
        TurnStatus.DRAW_NOT_CLAIMABLE,
        TurnStatus.UNDO_REJECTED,
        TurnStatus.ILLEGAL_MOVE,
        TurnStatus.OK,
    ],
)
def test_every_status_produces_a_non_empty_spoken_answer(status: TurnStatus) -> None:
    speech = compose_turn(_result(status))

    assert speech.text
    assert speech.spoken()


def test_short_notation_names_only_where_the_piece_lands() -> None:
    quiet = describe_move(chess.Board(), chess.Move.from_uci("e2e4"), NotationStyle.SHORT)
    capture = describe_move(chess.Board(CAPTURE_FEN), chess.Move.from_uci("a1d1"), NotationStyle.SHORT)
    played = describe_played_move(_after("g1f3"), chess.Move.from_uci("g1f3"), NotationStyle.SHORT)

    assert quiet.text == "пешка e4."
    assert capture.text == "ладья берет ферзя на d1."
    assert played.text == "конь f3."


def test_short_notation_keeps_the_chess_meaning_of_special_moves() -> None:
    castling = describe_move(chess.Board(CASTLING_FEN), chess.Move.from_uci("e1c1"), NotationStyle.SHORT)
    promotion = describe_move(chess.Board(PROMOTION_FEN), chess.Move.from_uci("a7a8q"), NotationStyle.SHORT)
    mate = describe_move(chess.Board(MATE_IN_ONE_FEN), chess.Move.from_uci("a1a8"), NotationStyle.SHORT)

    assert castling.text == "Длинная рокировка."
    assert "и превращается в ферзя" in promotion.text
    assert mate.text.endswith("Мат.")


def test_extended_pauses_only_space_out_the_pronunciation() -> None:
    speech = Speech.of("Мой ход. пешка e2 e4. Шах.")

    paused = add_pauses(speech, PauseStyle.EXTENDED)

    assert paused.text == speech.text
    assert paused.spoken().count(PAUSE_MARKUP) == 2
    assert paused.spoken().replace(PAUSE_MARKUP, "") == speech.spoken()


def test_normal_pauses_add_nothing_and_remove_nothing() -> None:
    speech = Speech.of("Мой ход. пешка e2 e4.")

    assert add_pauses(speech, PauseStyle.NORMAL) == speech


def _after(uci: str) -> chess.Board:
    board = chess.Board()
    board.push_uci(uci)
    return board


@pytest.mark.parametrize(
    "utterance",
    [
        "кто стоит на седьмой горизонтали",
        "прочитай седьмую горизонталь",
        "что на горизонтали семь",
        "покажи горизонталь 7",
        "прочитай горизонталь номер семь",
    ],
)
def test_one_rank_is_read_however_its_number_is_named(utterance: str) -> None:
    answer = answer_position_query(utterance, chess.Board())

    assert answer.query is PositionQuery.RANK
    assert answer.speech.text.startswith("Седьмая горизонталь:")


@pytest.mark.parametrize(
    "utterance",
    ["какой был второй ход", "какой был ход номер два"],
)
def test_a_move_number_is_understood_however_it_is_worded(utterance: str) -> None:
    board = chess.Board()
    for uci in ("e2e4", "e7e5"):
        board.push_uci(uci)

    answer = answer_position_query(utterance, board)

    assert answer.query is PositionQuery.NUMBERED_MOVE
    assert answer.speech.text == "Второй ход: пешка e7 e5."


def test_a_move_number_past_ten_is_named_in_words() -> None:
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7", "f1e1"):
        board.push_uci(uci)

    answer = answer_position_query("какой был одиннадцатый ход", board)

    assert answer.query is PositionQuery.NUMBERED_MOVE
    assert answer.speech.text == "Одиннадцатый ход: ладья f1 e1."


@pytest.mark.parametrize("utterance", ["назови второй полный ход", "какой был полный ход номер два"])
def test_a_full_move_number_counts_both_halves(utterance: str) -> None:
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        board.push_uci(uci)

    answer = answer_position_query(utterance, board)

    assert answer.query is PositionQuery.NUMBERED_MOVE
    assert answer.speech.text == "Второй полный ход. Белые — конь g1 f3. Черные — конь b8 c6."


def test_a_full_move_still_unanswered_names_only_the_half_played() -> None:
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3"):
        board.push_uci(uci)

    assert answer_position_query("второй полный ход", board).speech.text == "Второй ход белых: конь g1 f3."


def test_a_full_move_beyond_the_game_is_counted_in_full_moves() -> None:
    board = chess.Board()
    for uci in ("e2e4", "e7e5"):
        board.push_uci(uci)

    answer = answer_position_query("какой был второй полный ход", board)

    assert answer.speech.text == "Не могу найти такой ход: в партии был только один полный ход."


def test_a_full_move_of_one_side_is_read_as_that_sides_move() -> None:
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        board.push_uci(uci)

    assert answer_position_query("второй полный ход черных", board).speech.text == "Второй ход черных: конь b8 c6."
