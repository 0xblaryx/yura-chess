"""Russian speech → a canonical token signature.

The maps below cover morphology and the standard Russian pronunciation of the
files, not invented synonyms: a wrong guess here silently changes which move the
skill plays. Anything unrecognised becomes an unknown word rather than an error,
because the resolver still has the legal moves of the position to match against.
"""

from __future__ import annotations

import re

from yura_chess.voice.types import Normalized, Signature, Token, TokenKind

MAX_UTTERANCE_LENGTH = 512
MAX_UNKNOWN_WORDS = 32

_PIECES: dict[str, str] = {
    "пешка": "P",
    "пешку": "P",
    "пешки": "P",
    "пешкой": "P",
    "пешке": "P",
    "конь": "N",
    "коня": "N",
    "коню": "N",
    "конем": "N",
    "конь-": "N",
    "кони": "N",
    "лошадь": "N",
    "лошади": "N",
    "лошадью": "N",
    "слон": "B",
    "слона": "B",
    "слону": "B",
    "слоном": "B",
    "слоны": "B",
    "ладья": "R",
    "ладью": "R",
    "ладьи": "R",
    "ладьей": "R",
    "ладье": "R",
    "ферзь": "Q",
    "ферзя": "Q",
    "ферзю": "Q",
    "ферзем": "Q",
    # Yandex ASR frequently transliterates «ферзь» as English «first».
    "first": "Q",
    "королева": "Q",
    "королеву": "Q",
    "королевой": "Q",
    "король": "K",
    "короля": "K",
    "королю": "K",
    "королем": "K",
}

# Yandex ASR writes the final /f/ of «конь эф» the way Russian spells that sound
# at the end of a word, gluing the piece and the file into «конев». Only a rank
# right after it makes the word a move; on its own it is a surname.
_GLUED_PIECE_FILES: dict[str, tuple[str, str]] = {"конев": ("N", "f"), "солнце": ("B", "c")}
_FILES_HEARD_AFTER_PIECE: dict[tuple[str, str], str] = {("K", "лев"): "f"}

_RANKS: dict[str, str] = {
    "1": "1",
    "один": "1",
    "одна": "1",
    "первая": "1",
    "2": "2",
    "два": "2",
    "две": "2",
    "вторая": "2",
    "3": "3",
    "три": "3",
    "третья": "3",
    "4": "4",
    "четыре": "4",
    "четвертая": "4",
    "5": "5",
    "пять": "5",
    "пятая": "5",
    "6": "6",
    "шесть": "6",
    "шестая": "6",
    "7": "7",
    "семь": "7",
    "седьмая": "7",
    "8": "8",
    "восемь": "8",
    "восьмая": "8",
}

# Words that can only be a file letter.
_FILES_STRICT: dict[str, str] = {
    "эй": "a",
    "бэ": "b",
    "бе": "b",
    "би": "b",
    "эс": "c",
    "це": "c",
    "цэ": "c",
    "си": "c",
    "дэ": "d",
    "де": "d",
    "ди": "d",
    "эф": "f",
    "гэ": "g",
    "жэ": "g",
    "джи": "g",
    "аш": "h",
    "ха": "h",
    "эйч": "h",
}

# Words that are a file letter only when a rank follows; otherwise they are the
# Russian prepositions and conjunctions that surround a spoken move.
_FILES_WEAK: dict[str, str] = {
    "а": "a",
    "б": "b",
    "с": "c",
    "ц": "c",
    "д": "d",
    "е": "e",
    "э": "e",
    "и": "e",
    "ф": "f",
    "г": "g",
    "ж": "g",
    "же": "g",
    "х": "h",
    # Yandex ASR returns coordinates in Latin as often as in Cyrillic.
    "a": "a",
    "b": "b",
    "c": "c",
    "d": "d",
    "e": "e",
    "f": "f",
    "g": "g",
    "h": "h",
}

# These spell ordinary Russian function words so often that treating them as a
# source-file hint without a following rank risks playing the wrong move.
_FUNCTION_WORD_FILES = frozenset({"а", "с", "е", "и"})

# A glued number right after one of these spells a count far more often than a
# square: «мне б 24» is not a move. Wider than the set above, because «конь б е
# пять» still names the b-file knight — only the glued form is doubtful.
_GLUE_AMBIGUOUS_FILES = _FUNCTION_WORD_FILES | {"б", "ж", "же"}

_CAPTURES = frozenset(
    {
        "бьет",
        "бей",
        "бьем",
        "бью",
        "бьют",
        "берет",
        "бери",
        "беру",
        "взять",
        "взял",
        "возьму",
        "забирает",
        "забираю",
        "забрать",
        "забрал",
        "забери",
        "ест",
        "съедает",
        "съедаю",
        "съесть",
        "съел",
        "съешь",
        "руби",
        "рубит",
        "рублю",
    }
)

# Unambiguously accusative piece nouns name the victim even when a capture verb
# opens the utterance («съешь пешку f7», «бью слона f7», «съесть ладью»);
# instrumental forms («съешь ферзем на b8», «слон c4» -> «съешь слоном на f7»)
# always name the moving piece, never the victim.
_ACCUSATIVE_VICTIM_PIECES = frozenset({"пешку", "коня", "слона", "ладью", "ферзя", "королеву", "короля"})
_INSTRUMENTAL_ATTACKER_PIECES = frozenset(
    {"пешкой", "конем", "слоном", "ладьей", "ферзем", "королевой", "королем", "лошадью"}
)

_PROMOTIONS = frozenset(
    {"превращение", "превращаю", "превращаем", "превратить", "преврати", "превращается", "становится", "ставлю"}
)

# Strict whole-utterance grammar for choosing the promotion piece while a
# promotion clarification is open: negations and questions never match.
_PROMOTION_ANSWER = re.compile(
    r"^(?:(?:алиса|алис|юра) )?(?:пожалуйста )?"
    r"(?:(?:преврат(?:и|ить|им)|превращ(?:аю|аем|ай)|став(?:ь|лю)) (?:пешку )?(?:в )?|пешку в |в )?"
    r"(ферзь|ферзя|first|королева|королеву|ладья|ладью|слон|слона|конь|коня)"
    r"(?: пожалуйста)?$"
)

# Anchored bare en-passant command: never matches rules questions or negations.
_BARE_EN_PASSANT = re.compile(
    r"^(?:(?:алиса|алис|юра) )?(?:пожалуйста )?"
    r"(?:(?:мой ход|я хожу|давай|сделай|делаю) )*"
    r"(?:взятие|беру|взять|возьму|бью) на проходе"
    r"(?: пожалуйста)?$"
)
_EN_PASSANT_ASKED_OR_REFUSED = re.compile(
    r"\b(?:что такое|что значит|это что|объясни\w*|расскажи\w*|"
    r"как|можно|могу|может|можем|почему|правил\w*|не|без|вместо|отмен\w*)\b"
)
# Explicitly negated capture or promotion action: derived directly from the
# capture and promotion vocabularies so negated commands never execute.
_CAPTURE_VERB_WORDS = "|".join(sorted(_CAPTURES | {"беру", "бью", "возьму"}, key=len, reverse=True))
_NEGATED_ACTION_WORDS = "|".join(
    sorted(
        _CAPTURES | _PROMOTIONS | {"беру", "бью", "возьму", "превращай", "превратим", "ставь"},
        key=len,
        reverse=True,
    )
)
_PROMO_VERB_WORDS = "|".join(sorted(_PROMOTIONS | {"превращай", "превратим", "ставь"}, key=len, reverse=True))
_NEGATED_MOVE_ACTION = re.compile(
    rf"\bне (?:{_NEGATED_ACTION_WORDS})\b|"
    rf"\b(?:{_CAPTURE_VERB_WORDS}) не\b|"
    rf"\b(?:{_PROMO_VERB_WORDS})(?: пешк[ауие])? не (?:в )?(?:ферз|королев|ладь|слон|кон)\w*\b|"
    r"\bне в (?:ферз|королев|ладь|слон|кон)\w*\b|"
    r"\bне на\b"
)
# Only explicit color/ownership/demonstrative modifiers may sit between a
# capture verb and the victim piece noun (e.g. «берет черную пешку»).
_WHITE_VICTIM_MODIFIERS = frozenset({"белую", "белого", "белый", "белая"})
_BLACK_VICTIM_MODIFIERS = frozenset({"черную", "черного", "черный", "черная"})
_NEUTRAL_VICTIM_MODIFIERS = frozenset(
    {
        "твою",
        "твоего",
        "твой",
        "твоя",
        "вашу",
        "вашего",
        "ваш",
        "ваша",
        "чужую",
        "чужого",
        "вражескую",
        "вражеского",
        "эту",
        "этого",
    }
)
_VICTIM_MODIFIERS = _WHITE_VICTIM_MODIFIERS | _BLACK_VICTIM_MODIFIERS | _NEUTRAL_VICTIM_MODIFIERS

# A promotion piece can be named without the word «превращение», but only in
# the nominative/accusative and only on the last rank. Instrumental forms such
# as «c5 d3 конем» describe the moving piece, not a promotion.
_IMPLICIT_PROMOTION_PIECES = frozenset({"ферзь", "ферзя", "first", "ладья", "ладью", "слон", "слона", "конь", "коня"})

# Filler that carries no move information; unlike unknown words it costs no confidence.
_FILLER = frozenset(
    {
        "на",
        "в",
        "во",
        "из",
        "со",
        "до",
        "к",
        "ко",
        "по",
        "ход",
        "ходи",
        "ходить",
        "ходом",
        "иди",
        "идет",
        "пойди",
        "походи",
        "давай",
        "сделай",
        "пожалуйста",
        "теперь",
        "мой",
        "моя",
        "мою",
        "моим",
        "свой",
        "мне",
        "я",
        "ты",
        "поле",
        "клетку",
    }
)

# Yandex ASR occasionally mishears «рокировка» as «лакировка».
_CASTLE = re.compile(r"рокир|лакир")
_CASTLE_NOTATION = re.compile(r"(?<!\w)(?:0|о|o)\s*(?:-|тире)?\s*(?:0|о|o)(?:\s*(?:-|тире)?\s*(?:0|о|o))?(?!\w)")
# Matched per word rather than across the utterance: the bare "больш" stem also
# opens "большое спасибо", and a stray match castles to the side nobody asked for.
# Only the feminine forms agree with "рокировка".
_CASTLE_LONG = re.compile(r"^(?:длинн|ферзев)|^больш(?:ая|ую|ой)$")
# Asking what castling is or how it works, never asking for it.
_CASTLE_ASKED_ABOUT = re.compile(
    r"\bчто такое\b|\bчто значит\b|\bэто что\b|\bобъясни\w*\b|\bрасскажи\w*\b|"
    r"\bв какую сторону\b|\bкак\b|\bможно ли\b|\bможет ли\b|\bмогу ли\b|\bпочему\b|\bзачем\b|\bкогда\b"
)
# Only right before the word (or a side adjective before it): «без короткой рокировки» refuses it,
# while «рокируй без лишних слов» does not.
_CASTLE_REFUSED_BY = re.compile(r"^(?:без|вместо|отмен)")
_CASTLE_SHORT = re.compile(r"^(?:коротк|мал|королевск)")
# «не» belongs to a castling command only when it narrows out the long side («рокировка не длинная»).
_CASTLE_SIDE = re.compile(r"^(?:длинн|коротк|больш|мал|ферзев|королевск)")
_CASTLE_CHOICE = frozenset({"или", "либо"})
_NOTATION_WORDS = frozenset({"0", "о", "o"})
# Letters and digits are separate runs, so ASR output glued as "е4" or "e4" still
# tokenises into a file and a rank instead of one unrecognised word.
_WORD = re.compile(r"[а-я]+|[a-z]+|[0-9]+")
# ASR swallows the destination file of a spoken move often enough that the two
# ranks arrive as one number: «ферзь дэ два цэ три» comes back as «ферзь д 23».
# Split only a pair of board ranks named right after a file, so that «уровень 12»
# and «мне 65 лет» stay the numbers they are.
_GLUED_RANKS = re.compile(r"^[1-8]{2}$")

VOCATIVES = frozenset({"алиса", "алис", "юра", "юрий", "юр"})
# Words that only ever open an address: «ну юра, твой ход».
_ADDRESS_FILLERS = frozenset({"ну", "а", "все", "ладно", "эй"})


def strip_vocative_once(words: tuple[str, ...]) -> str | None:
    """Return `words` with one leading/trailing address removed, or `None` if none was said.

    A filler is dropped only when a name follows it: «ну юра, твой ход» is
    addressed, «ну хватит» is not.
    """
    opening = 0
    while opening < len(words) and words[opening] in _ADDRESS_FILLERS:
        opening += 1
    named = opening < len(words) and words[opening] in VOCATIVES
    trimmed = words[opening + 1 :] if named else words
    if trimmed and trimmed[-1] in VOCATIVES:
        trimmed, named = trimmed[:-1], True
    return " ".join(trimmed) if named and trimmed else None


def has_instrumental_attacker(normalized: Normalized) -> bool:
    """Whether `normalized` explicitly names an attacking piece in instrumental case («слоном», «конем»)."""
    return any(word in _INSTRUMENTAL_ATTACKER_PIECES for word in normalized.words)


def strip_vocatives(text: str) -> str:
    """Strip repeated leading/trailing vocatives using the canonical address grammar."""
    stripped = text
    for _ in range(len(VOCATIVES)):
        shorter = strip_vocative_once(tuple(stripped.split()))
        if shorter is None:
            break
        stripped = shorter
    return stripped


def normalize(text: str) -> Normalized:
    """Reduce an utterance to lowercase words and a move signature."""
    raw_lowered = text[:MAX_UTTERANCE_LENGTH].lower().replace("ё", "е")
    lowered = raw_lowered.replace("-", " ")
    words = tuple(_WORD.findall(lowered))
    signature, unknown = _tokenize(words, raw_lowered)
    return Normalized(text=" ".join(words), words=words, signature=signature, unknown_words=unknown)


def parse_promotion_answer(text: str) -> str | None:
    """Return the promotion piece letter (q/r/b/n) for an explicit promotion answer, else None."""
    cleaned = " ".join(_WORD.findall(text[:MAX_UTTERANCE_LENGTH].lower().replace("ё", "е").replace("-", " ")))
    match = _PROMOTION_ANSWER.fullmatch(cleaned)
    if match is None:
        return None
    letter = _PIECES.get(match.group(1))
    return letter.lower() if letter in {"Q", "R", "B", "N"} else None


def _notation_meant(match: str, words: tuple[str, ...]) -> bool:
    """«0-0» is notation anywhere; unseparated, only filler may surround it, so «счет 0 0» stays a score."""
    if "-" in match or "тире" in match:
        return True
    return all(set(word) <= _NOTATION_WORDS or word in _FILLER for word in words)


def _castle_commanded(words: tuple[str, ...], lowered: str, castle_word: int) -> bool:
    """Whether the utterance asks to castle, rather than refusing, questioning or naming the move."""
    if _CASTLE_ASKED_ABOUT.search(lowered):
        return False
    if any(word in _CASTLE_CHOICE for word in words):
        return False
    if castle_word > 0 and _CASTLE_REFUSED_BY.match(words[castle_word - 1]):
        return False
    if (
        castle_word > 1
        and _CASTLE_SIDE.match(words[castle_word - 1])
        and _CASTLE_REFUSED_BY.match(words[castle_word - 2])
    ):
        return False
    has_long = any(
        _CASTLE_LONG.match(word) and (index == 0 or words[index - 1] != "не") for index, word in enumerate(words)
    )
    has_short = any(
        _CASTLE_SHORT.match(word) and (index == 0 or words[index - 1] != "не") for index, word in enumerate(words)
    )
    if has_long and has_short:
        return False
    return all(
        _CASTLE_LONG.match(words[index + 1] if index + 1 < len(words) else "")
        for index, word in enumerate(words)
        if word == "не"
    )


def _tokenize(words: tuple[str, ...], lowered: str) -> tuple[Signature, tuple[str, ...]]:
    words, recovered = _split_glued_ranks(words)
    castle_word = max((index for index, word in enumerate(words) if _CASTLE.search(word)), default=-1)
    notation = _CASTLE_NOTATION.search(lowered)
    if (
        notation is not None
        and _notation_meant(notation.group(), words)
        and _castle_commanded(words, lowered, castle_word)
    ):
        marker_count = sum(character in "0оo" for character in notation.group())
        kind = TokenKind.CASTLE_LONG if marker_count >= 3 else TokenKind.CASTLE_SHORT
        return (Token(kind),), ()

    suffix = words[castle_word + 1 :]
    later_square = any(
        word in _FILES_STRICT | _FILES_WEAK and index + 1 < len(suffix) and suffix[index + 1] in _RANKS
        for index, word in enumerate(suffix)
    )
    if castle_word >= 0 and not later_square and _castle_commanded(words, lowered, castle_word):
        long_side = any(
            _CASTLE_LONG.match(word) and (index == 0 or words[index - 1] != "не") for index, word in enumerate(words)
        )
        kind = TokenKind.CASTLE_LONG if long_side else TokenKind.CASTLE_SHORT
        return (Token(kind),), ()

    joined = " ".join(words)
    if _NEGATED_MOVE_ACTION.search(joined):
        return (), tuple(words[:MAX_UNKNOWN_WORDS])
    if _BARE_EN_PASSANT.fullmatch(joined):
        return (Token(TokenKind.EN_PASSANT),), ()
    if re.search(r"\bна проходе\b", joined) and _EN_PASSANT_ASKED_OR_REFUSED.search(joined):
        return (), tuple(words[:MAX_UNKNOWN_WORDS])

    tokens: list[Token] = []
    unknown: list[str] = []
    promotion_announced = False
    en_passant_claimed = False
    index = 0
    while index < len(words):
        word = words[index]
        if (
            word == "на"
            and index + 1 < len(words)
            and words[index + 1] == "проходе"
            and not _EN_PASSANT_ASKED_OR_REFUSED.search(joined)
        ):
            en_passant_claimed = True
            index += 2
            continue
        if word in _PIECES:
            # Piece right after an unnegated capture verb (with at most one
            # explicit color/ownership modifier like «черную») names the victim
            # once an attacker/source was spoken, or whenever the piece noun is
            # unambiguously accusative («съешь пешку f7», «бью слона f7»).
            modifier = (
                words[index - 1]
                if index >= 2 and words[index - 1] in _VICTIM_MODIFIERS and words[index - 2] in _CAPTURES
                else None
            )
            directly_after_capture = (index > 0 and words[index - 1] in _CAPTURES) or modifier is not None
            has_prior_attacker = any(
                token.kind in (TokenKind.PIECE, TokenKind.SQUARE, TokenKind.FILE, TokenKind.RANK)
                for token in tokens[:-1]
            )
            is_captured_victim = (
                bool(tokens)
                and tokens[-1].kind is TokenKind.CAPTURE
                and directly_after_capture
                and word not in _INSTRUMENTAL_ATTACKER_PIECES
                and (has_prior_attacker or word in _ACCUSATIVE_VICTIM_PIECES)
            )
            if is_captured_victim:
                color_prefix = (
                    "w" if modifier in _WHITE_VICTIM_MODIFIERS else ("b" if modifier in _BLACK_VICTIM_MODIFIERS else "")
                )
                tokens.append(Token(TokenKind.CAPTURED_PIECE, f"{color_prefix}{_PIECES[word]}"))
            else:
                tokens.append(Token(TokenKind.PIECE, _PIECES[word]))
        elif word in _GLUED_PIECE_FILES and index + 1 < len(words) and words[index + 1] in _RANKS:
            piece, file = _GLUED_PIECE_FILES[word]
            tokens.append(Token(TokenKind.PIECE, piece))
            tokens.append(Token(TokenKind.FILE, file))
        elif (
            index > 0
            and words[index - 1] in _PIECES
            and (_PIECES[words[index - 1]], word) in _FILES_HEARD_AFTER_PIECE
            and index + 1 < len(words)
            and words[index + 1] in _RANKS
        ):
            tokens.append(Token(TokenKind.FILE, _FILES_HEARD_AFTER_PIECE[_PIECES[words[index - 1]], word]))
        elif word in _RANKS:
            kind = TokenKind.DESTINATION_RANK if index in recovered else TokenKind.RANK
            tokens.append(Token(kind, _RANKS[word]))
        elif word in _FILES_STRICT:
            tokens.append(Token(TokenKind.FILE, _FILES_STRICT[word]))
        elif word in _FILES_WEAK:
            # A bare "с" or "а" is a preposition; followed by a rank it is a file.
            following = words[index + 1] if index + 1 < len(words) else None
            followed_by_rank = following in _RANKS
            followed_by_file = following in _FILES_STRICT or following in _FILES_WEAK
            if followed_by_rank or (followed_by_file and word not in _FUNCTION_WORD_FILES):
                tokens.append(Token(TokenKind.FILE, _FILES_WEAK[word]))
            # Otherwise it is the preposition or conjunction it also spells;
            # dropping it silently keeps confidence intact.
        elif word in _CAPTURES:
            if index > 0 and words[index - 1] == "не":
                if len(unknown) < MAX_UNKNOWN_WORDS:
                    unknown.append(word)
            else:
                tokens.append(Token(TokenKind.CAPTURE))
        elif word in _PROMOTIONS:
            promotion_announced = True
        elif word not in _FILLER:
            if len(unknown) < MAX_UNKNOWN_WORDS:
                unknown.append(word)
        index += 1

    merged = _merge_squares(tokens)
    spoken = [word for word in words if word not in _FILLER]
    implicit_promotion = bool(spoken and spoken[-1] in _IMPLICIT_PROMOTION_PIECES and _final_rank(merged) in {"1", "8"})
    signature = _mark_promotion(merged, explicit=promotion_announced, implicit=implicit_promotion)
    if en_passant_claimed and signature:
        signature = (*signature, Token(TokenKind.EN_PASSANT))
    return signature, tuple(unknown)


def _split_glued_ranks(words: tuple[str, ...]) -> tuple[tuple[str, ...], frozenset[int]]:
    """The words with glued rank pairs split, and where the second half landed.

    That second half is the rank the move ends on, and only it: a rank spoken
    again on its own — «пешка е четыре, повторяю, четыре» — is an echo.
    """
    # A doubtful file needs a piece named somewhere for the number after it to
    # become a square: «конь а 23» is a move and «и 24» is not.
    named_piece = any(word in _PIECES for word in words)
    split: list[str] = []
    recovered: set[int] = set()
    for index, word in enumerate(words):
        previous = words[index - 1] if index else ""
        after_file = previous in _FILES_STRICT | _FILES_WEAK and (named_piece or previous not in _GLUE_AMBIGUOUS_FILES)
        if after_file and _GLUED_RANKS.match(word):
            split.extend(word)
            recovered.add(len(split) - 1)
        else:
            split.append(word)
    return tuple(split), frozenset(recovered)


def _final_rank(tokens: list[Token]) -> str | None:
    """The rank the move ends on; a bare rank stands in for a file ASR swallowed."""
    for token in reversed(tokens):
        if token.kind is TokenKind.RANK or token.kind is TokenKind.DESTINATION_RANK:
            return token.value
        if token.kind is TokenKind.SQUARE:
            return token.value[1]
    return None


def _merge_squares(tokens: list[Token]) -> list[Token]:
    merged: list[Token] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if token.kind is TokenKind.FILE and following is not None and following.kind is TokenKind.RANK:
            merged.append(Token(TokenKind.SQUARE, token.value + following.value))
            index += 2
            continue
        merged.append(token)
        index += 1
    return merged


def _mark_promotion(tokens: list[Token], *, explicit: bool, implicit: bool) -> Signature:
    """A piece named after the destination square is the promotion piece."""
    if not (explicit or implicit):
        return tuple(tokens)
    if not tokens or tokens[-1].kind is not TokenKind.PIECE:
        return tuple(tokens)
    if tokens[-1].value not in {"Q", "R", "B", "N"}:
        return tuple(tokens)
    # Explicit «d7 d8 пешка превращается в ферзя»: collapse the trailing pawn
    # only when the destination is on rank 1/8 and no conflicting moving piece
    # was named earlier.
    if (
        explicit
        and len(tokens) >= 3
        and tokens[-2] == Token(TokenKind.PIECE, "P")
        and any(token.kind is TokenKind.SQUARE for token in tokens[:-2])
        and _final_rank(tokens[:-2]) in {"1", "8"}
    ):
        earlier_pieces = {token.value for token in tokens[:-2] if token.kind is TokenKind.PIECE}
        promo = Token(TokenKind.PROMOTION, tokens[-1].value.lower())
        if not earlier_pieces:
            return (Token(TokenKind.PIECE, "P"), *tokens[:-2], promo)
        if earlier_pieces == {"P"}:
            return (*tokens[:-2], promo)
        # Contradictory moving piece (e.g. «конь g1 f3 пешка превращается в ферзя»): preserve as-is.
        return tuple(tokens)
    if not any(token.kind is TokenKind.SQUARE for token in tokens[:-1]):
        return tuple(tokens)
    return (*tokens[:-1], Token(TokenKind.PROMOTION, tokens[-1].value.lower()))
