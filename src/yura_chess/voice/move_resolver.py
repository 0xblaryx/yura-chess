"""Match a spoken utterance against the legal moves of the current position.

The position is the dictionary: every legal move is expanded into the voice
forms a player may plausibly use for it, and the utterance is looked up among
them. Several moves sharing a form is a normal outcome — it is reported as
`ambiguous` with every candidate, never silently narrowed to the first one.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import chess

from yura_chess.voice.types import (
    MoveResolution,
    Normalized,
    RecognizedMove,
    ResolutionStatus,
    Signature,
    Token,
    TokenKind,
)

# Confidence tiers, monotonic in how completely the utterance pinned the move down.
_FULL_COORDINATES = 1.0
_PIECE_PARTIAL_SOURCE = 0.9
_PIECE_DESTINATION = 0.85
_DESTINATION_ONLY = 0.75
_NAMED_SOURCE_DESTINATION_RANK = 0.7
_UNKNOWN_WORD_PENALTY = 0.05
_MAX_UNKNOWN_PENALTY = 0.15


def promotion_choice(candidates: tuple[str, ...]) -> str | None:
    """The pawn move all `candidates` promote, when only the new piece is still open."""
    if len(candidates) < 2 or any(len(candidate) != 5 for candidate in candidates):
        return None
    move = candidates[0][:4]
    if any(candidate[:4] != move for candidate in candidates):
        return None
    return move


def resolve(normalized: Normalized, board: chess.Board) -> MoveResolution:
    """Resolve one utterance against `board`; never mutates the board."""
    recognized = recognize(normalized.signature)
    if not normalized.signature:
        return MoveResolution(ResolutionStatus.UNMATCHED, recognized=recognized)

    forms: defaultdict[Signature, list[str]] = defaultdict(list)
    tiers: dict[Signature, float] = {}
    for legal_move in board.legal_moves:
        for form, tier in _voice_forms(board, legal_move):
            uci = legal_move.uci()
            if uci not in forms[form]:
                forms[form].append(uci)
            tiers[form] = max(tiers.get(form, 0.0), tier)

    matches = forms.get(normalized.signature)
    matched_signature = normalized.signature
    if not matches:
        focused: dict[str, tuple[Signature, float]] = {}
        for signature in _focused_signatures(normalized.signature):
            for move_uci in forms.get(signature, ()):
                tier = tiers[signature]
                previous = focused.get(move_uci)
                if previous is None or tier > previous[1]:
                    focused[move_uci] = (signature, tier)
        named_pieces = {token.value for token in normalized.signature if token.kind is TokenKind.PIECE}
        piece_token_count = sum(1 for token in normalized.signature if token.kind is TokenKind.PIECE)
        named_captured = {token.value for token in normalized.signature if token.kind is TokenKind.CAPTURED_PIECE}
        named_promotions = {token.value for token in normalized.signature if token.kind is TokenKind.PROMOTION}
        wants_capture = any(token.kind is TokenKind.CAPTURE for token in normalized.signature)
        wants_en_passant = any(token.kind is TokenKind.EN_PASSANT for token in normalized.signature)
        if (
            len(named_pieces) > 1
            or (wants_capture and piece_token_count > 1)
            or len(named_captured) > 1
            or len(named_promotions) > 1
        ):
            # Contradictory explicit claims for one move never fall back to a shorter slice.
            focused = {}
        else:
            named_piece = next(iter(named_pieces), None)
            captured_piece = next(iter(named_captured), None)
            promotion_piece = next(iter(named_promotions), None)
            focused = {
                move_uci: value
                for move_uci, value in focused.items()
                if _satisfies_constraints(
                    board,
                    move_uci,
                    named_piece=named_piece,
                    wants_capture=wants_capture,
                    captured_piece=captured_piece,
                    promotion_piece=promotion_piece,
                    wants_en_passant=wants_en_passant,
                )
            }
        if not focused:
            return MoveResolution(ResolutionStatus.UNMATCHED, recognized=recognized)
        if len(focused) > 1:
            return MoveResolution(
                ResolutionStatus.AMBIGUOUS,
                candidates=tuple(focused),
                recognized=recognized,
            )
        move_uci, (matched_signature, _) = next(iter(focused.items()))
        matches = [move_uci]
        recognized = recognize(matched_signature)
    if len(matches) > 1:
        return MoveResolution(ResolutionStatus.AMBIGUOUS, candidates=tuple(matches), recognized=recognized)

    confidence = tiers[matched_signature] - min(
        _UNKNOWN_WORD_PENALTY * len(normalized.unknown_words),
        _MAX_UNKNOWN_PENALTY,
    )
    return MoveResolution(
        ResolutionStatus.RESOLVED,
        confidence=max(confidence, 0.0),
        move=matches[0],
        candidates=(matches[0],),
        recognized=recognized,
    )


def recognize(signature: Signature) -> RecognizedMove:
    """Read the move the speaker described, independently of its legality.

    The last square named is the destination and an earlier one the source: that
    is the order a move is spoken in, and it survives an illegal move.
    """
    squares = [token.value for token in signature if token.kind is TokenKind.SQUARE]
    files = [token.value for token in signature if token.kind is TokenKind.FILE]
    ranks = [token.value for token in signature if token.kind is TokenKind.RANK]
    pieces = [token.value for token in signature if token.kind is TokenKind.PIECE]
    captured_pieces = [token.value for token in signature if token.kind is TokenKind.CAPTURED_PIECE]
    promotions = [token.value for token in signature if token.kind is TokenKind.PROMOTION]
    if len(squares) > 2:
        squares = []
    reading = RecognizedMove(
        piece=pieces[0] if len(set(pieces)) == 1 else None,
        source=squares[0] if len(squares) > 1 else None,
        source_file=files[0] if files else None,
        source_rank=ranks[0] if ranks else None,
        destination=squares[-1] if squares else None,
        promotion=promotions[0] if promotions else None,
        capture=any(token.kind is TokenKind.CAPTURE for token in signature),
        captured_piece=captured_pieces[0] if len(set(captured_pieces)) == 1 else None,
        en_passant=any(token.kind is TokenKind.EN_PASSANT for token in signature),
        castle_short=any(token.kind is TokenKind.CASTLE_SHORT for token in signature),
        castle_long=any(token.kind is TokenKind.CASTLE_LONG for token in signature),
    )
    if _has_destination_rank(signature) and len(squares) == 1:
        # The rank ASR left where the destination belongs took the place of the
        # file it swallowed. The one square named is then the source, and where
        # the move ends is known by its rank alone — not by a destination.
        return replace(reading, source=reading.destination, destination=None)
    return reading


def _has_destination_rank(signature: Signature) -> bool:
    return any(token.kind is TokenKind.DESTINATION_RANK for token in signature)


def _has_trailing_distinct_rank(signature: Signature) -> bool:
    """A bare rank after the final square that differs from its rank is not an echo."""
    last_square_idx = -1
    for index, token in enumerate(signature):
        if token.kind is TokenKind.SQUARE:
            last_square_idx = index
    if last_square_idx < 0:
        return False
    last_rank = signature[last_square_idx].value[1]
    return any(token.kind is TokenKind.RANK and token.value != last_rank for token in signature[last_square_idx + 1 :])


def _moving_piece(board: chess.Board, move_uci: str) -> str | None:
    piece = board.piece_at(chess.parse_square(move_uci[:2]))
    return piece.symbol().upper() if piece is not None else None


def _captured_piece_letter(board: chess.Board, move: chess.Move) -> str | None:
    if board.is_en_passant(move):
        return "P"
    target = board.piece_at(move.to_square)
    return target.symbol().upper() if target is not None else None


def _matches_captured_piece(board: chess.Board, move: chess.Move, spec: str) -> bool:
    actual = _captured_piece_letter(board, move)
    if actual is None:
        return False
    if len(spec) == 2:
        enemy_color = "b" if board.turn == chess.WHITE else "w"
        if spec[0] != enemy_color:
            return False
        return actual == spec[1]
    return actual == spec


def _satisfies_constraints(
    board: chess.Board,
    move_uci: str,
    *,
    named_piece: str | None,
    wants_capture: bool,
    captured_piece: str | None,
    promotion_piece: str | None,
    wants_en_passant: bool,
) -> bool:
    move = chess.Move.from_uci(move_uci)
    if named_piece is not None and _moving_piece(board, move_uci) != named_piece:
        return False
    if wants_capture and not board.is_capture(move):
        return False
    if captured_piece is not None and not _matches_captured_piece(board, move, captured_piece):
        return False
    if promotion_piece is not None:
        actual_promo = chess.piece_symbol(move.promotion) if move.promotion is not None else None
        if actual_promo != promotion_piece:
            return False
    if wants_en_passant and not board.is_en_passant(move):
        return False
    return True


def _focused_signatures(signature: Signature) -> tuple[Signature, ...]:
    """Move-shaped slices inside conversational speech, ordered as spoken.

    Every matching slice is considered. If two different legal moves were
    actually named, `resolve` returns ambiguity instead of choosing the last one.
    """
    square_values = [token.value for token in signature if token.kind is TokenKind.SQUARE]
    if len(square_values) == 3 and square_values[0] != square_values[-1]:
        return ()

    # Once ASR has swallowed a destination file, a slice that stops anywhere
    # before the end would replay the source square as the destination, or drop
    # the capture the speaker claimed after the rank. A trailing rank distinct
    # from the final square's rank («пешка f 4 5») is likewise not an echo.
    whole_only = _has_destination_rank(signature) or _has_trailing_distinct_rank(signature)
    focused: list[Signature] = []
    for start in range(len(signature)):
        for end in range(start + 2, min(len(signature), start + 6) + 1):
            if whole_only and end != len(signature):
                continue
            candidate = signature[start:end]
            squares = sum(token.kind is TokenKind.SQUARE for token in candidate)
            pieces = sum(token.kind is TokenKind.PIECE for token in candidate)
            move_shaped = squares >= 2 if len(square_values) >= 2 else squares == 1 and pieces == 1
            if move_shaped:
                if candidate not in focused:
                    focused.append(candidate)
    return tuple(focused)


def _voice_forms(board: chess.Board, move: chess.Move) -> list[tuple[Signature, float]]:
    """Every signature that may denote `move`, with the confidence it earns."""
    if board.is_castling(move):
        kind = TokenKind.CASTLE_SHORT if board.is_kingside_castling(move) else TokenKind.CASTLE_LONG
        castle: list[tuple[Signature, float]] = [((Token(kind),), _FULL_COORDINATES)]
        # Castling is also legal to speak as a plain king move.
        return castle + _plain_forms(board, move)
    if board.is_en_passant(move):
        return [((Token(TokenKind.EN_PASSANT),), _PIECE_DESTINATION)] + _plain_forms(board, move)
    return _plain_forms(board, move)


def _plain_forms(board: chess.Board, move: chess.Move) -> list[tuple[Signature, float]]:
    piece = board.piece_at(move.from_square)
    if piece is None:  # pragma: no cover - a legal move always has a moving piece
        return []
    letter = piece.symbol().upper()
    source = chess.square_name(move.from_square)
    destination = chess.square_name(move.to_square)

    heads: list[tuple[tuple[Token, ...], float]] = [
        ((Token(TokenKind.PIECE, letter), Token(TokenKind.SQUARE, source)), _FULL_COORDINATES),
        ((Token(TokenKind.SQUARE, source),), _FULL_COORDINATES),
        ((Token(TokenKind.PIECE, letter), Token(TokenKind.FILE, source[0])), _PIECE_PARTIAL_SOURCE),
        ((Token(TokenKind.PIECE, letter), Token(TokenKind.RANK, source[1])), _PIECE_PARTIAL_SOURCE),
        ((Token(TokenKind.PIECE, letter),), _PIECE_DESTINATION),
        ((), _DESTINATION_ONLY),
    ]
    # Naming the capture (and optionally the captured piece) is optional, but
    # claiming a capture or wrong victim where none matches is never accepted.
    if board.is_capture(move):
        captured = _captured_piece_letter(board, move)
        enemy_color = "b" if board.turn == chess.WHITE else "w"
        middles: list[tuple[Token, ...]] = [(), (Token(TokenKind.CAPTURE),)]
        if captured is not None:
            middles.append((Token(TokenKind.CAPTURE), Token(TokenKind.CAPTURED_PIECE, captured)))
            middles.append((Token(TokenKind.CAPTURE), Token(TokenKind.CAPTURED_PIECE, f"{enemy_color}{captured}")))
    else:
        middles = [()]
    # The promotion piece is never assumed: the form without it is shared by all
    # four promotions of one pawn, so leaving it unsaid stays ambiguous.
    tails: list[tuple[Token, ...]] = [()]
    if move.promotion:
        tails.append((Token(TokenKind.PROMOTION, chess.piece_symbol(move.promotion) or ""),))
    if board.is_en_passant(move):
        tails = [*tails, *(tuple((*tail, Token(TokenKind.EN_PASSANT))) for tail in tails)]

    forms: list[tuple[Signature, float]] = []
    for head, tier in heads:
        for middle in middles:
            for tail in tails:
                forms.append(((*head, *middle, Token(TokenKind.SQUARE, destination), *tail), tier))
    # ASR drops the file of the destination and glues the two ranks, so the rank
    # alone has to land. Only a source named in full may stand in for the missing
    # file: after a bare piece the rank matches half the position at once.
    named_sources: tuple[tuple[Token, ...], ...] = (
        (Token(TokenKind.PIECE, letter), Token(TokenKind.SQUARE, source)),
        (Token(TokenKind.SQUARE, source),),
    )
    for head in named_sources:
        for middle in middles:
            for tail in tails:
                forms.append(
                    (
                        (*head, *middle, Token(TokenKind.DESTINATION_RANK, destination[1]), *tail),
                        _NAMED_SOURCE_DESTINATION_RANK,
                    )
                )
    return forms
