"""Church Slavonic -> modern Russian letters, for SEARCH ONLY.

BGE-M3 does not know many Church Slavonic letters and marks (it reads them as
``<unk>``), and accents break words into fragments, so a passage quoted in its
original spelling can hardly be found. Indexing and querying therefore both see
a simplified spelling:

    Помина́юще ᲂу҆̀бо спаси́тельнꙋю сію̀ за́поведь
    Поминающе убо спасительную сию заповедь

The articles, citations and the text given to the LLM keep the original.

The rules follow ``cu2ru`` (``noaccents``, ``modernrules``) of Lingua::CU,
https://github.com/typiconman/Perl-Lingua-CU, with these differences:

* the abbreviation table (``titlo.tsv``) is matched without regard to accents
  and capitals, longest entry first, and has a supplement for this corpus;
* a titlo word is read as a number only if the whole word is a valid numeral;
* abbreviations are also recognized with the titlo over another letter, and in
  those still unresolved, superscript letters move into the line;
* Old Church Slavonic letters (ѫ, ѭ, ꙑ, ...) and "оу" are covered too.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

_TITLO = "҃"
_LETTER_TITLA = "ⷠ-ⷿ"
_PAEROK = "̾ⸯꙿ"
_MARKS = rf"̀-ͯ҃-҇{_LETTER_TITLA}ⸯ꙯ꙴ-ꙿ︀-️"
_CYR = "Ѐ-ҁҊ-ԯᲀ-ᲈꙀ-ꙮꚀ-ꚝ"

_WORD = re.compile(rf"҂?[{_CYR}](?:[{_CYR}{_MARKS}]|҂(?=[{_CYR}]))*")
# Typikon signs and manuscript punctuation: unknown to the model, no use in search.
_SIGNS = re.compile("[꙳꙾⁖⁘⹃\U0001f540-\U0001f543]")

# Letters (after NFD) -> modern ones. "ѵ", "й" and "ѿ" are handled in _letters().
_LETTERS = {
    "є": "е", "ѥ": "е", "ѣ": "е", "ѕ": "з", "ꙃ": "з", "ꙁ": "з", "і": "и", "ꙇ": "и",
    "ѡ": "о", "ѻ": "о", "ꙍ": "о", "ѽ": "о", "ᲂ": "о", "ꙋ": "у", "ѹ": "у", "ѫ": "у",
    "ѭ": "ю", "ѧ": "я", "ꙙ": "я", "ѩ": "я", "ꙝ": "я", "ꙗ": "я", "ꙑ": "ы",
    "ѯ": "кс", "ѱ": "пс", "ѳ": "ф",
}
_LETTERS |= {k.upper(): v.capitalize() for k, v in _LETTERS.items() if k.upper() != k}
_LETTERS_RE = re.compile("[" + "".join(_LETTERS) + "]")

# U+2DE0..U+2DFF, the letters written above the line, in code point order.
_ABOVE = dict(zip(
    map(chr, range(0x2DE0, 0x2E00)),
    ["б", "в", "г", "д", "ж", "з", "к", "л", "м", "н", "о", "п", "р", "с", "т", "х",
     "ц", "ч", "ш", "щ", "ф", "ст", "а", "е", "г", "у", "е", "ю", "я", "я", "у", "ю"],
))

_ONES = dict(zip("авгдеѕзиѳ", range(1, 10)))
_TENS = dict(zip("іклмнѯопч", range(10, 100, 10)))
_HUNDREDS = dict(zip("рстуфхѱѡц", range(100, 1000, 100)))
_NUMERIC_VARIANTS = str.maketrans("єᲂѻꙋѵѿꙍꙁ", "еооууѡѡз")
_NUMERAL = re.compile(
    rf"((?:҂[{''.join(_ONES)}{''.join(_TENS)}{''.join(_HUNDREDS)}])*)"
    rf"([{''.join(_HUNDREDS)}]?)(?:([{''.join(_ONES)}])(і)|([{''.join(_TENS)}]?)([{''.join(_ONES)}]?))"
)


def _letters(word: str) -> str:
    """Modern letters, no accents or breathings; titlo marks are kept."""
    s = unicodedata.normalize("NFD", word)
    # Izhitsa is "в" after а/е and "и" elsewhere, or wherever it carries a mark.
    s = re.sub(r"ѵ(?=[̀́̈̏̑҆])", "и", s)
    s = re.sub(r"Ѵ(?=[̀́̈̏̑҆])", "И", s)
    s = re.sub(rf"(?<=[аеєАЕЄ])([{_MARKS}]*)[ѵѴ]", r"\1в", s)
    s = s.replace("ѵ", "и").replace("Ѵ", "И")
    s = re.sub(r"([иИ])̆", lambda m: "й" if m[1] == "и" else "Й", s)
    # Paerok stands for "ъ", which modern spelling keeps only before these vowels.
    s = re.sub(rf"[{_PAEROK}]+(?=[еєѣюѧꙗѩиі])", "ъ", s)
    s = re.sub(rf"(?![{_TITLO}{_LETTER_TITLA}])[{_MARKS}]", "", s)
    s = re.sub(r"[ѿѾ](?=[еєѣюѧꙗѩ])", lambda m: "отъ" if m[0] == "ѿ" else "Отъ", s)
    s = s.replace("ѿ", "от").replace("Ѿ", "От")
    # The digraph, before "ꙋ" becomes "у": "благоꙋтробный" has a real "о".
    s = re.sub(r"[оᲂ]у", "у", s)
    s = re.sub(r"О[уУ]", "У", s)
    return _LETTERS_RE.sub(lambda m: _LETTERS[m[0]], s)


def _cap(s: str, upper: bool) -> str:
    return (s[:1].upper() if upper else s[:1].lower()) + s[1:]


def _inline(s: str) -> str:
    """Drop titla and move superscript letters into the line."""
    s = re.sub(rf"[{_LETTER_TITLA}]", lambda m: _ABOVE[m[0]], s)
    return s.replace(_TITLO, "").replace("\u0482", "")


def _compile(forms: dict[str, str]) -> re.Pattern:
    """Match any key, longest first; "." in a key is the edge of a word."""
    alts = []
    for k in sorted(forms, key=lambda k: (-len(k.strip(".")), -len(k))):
        body = re.escape(k.strip("."))
        alts.append(("^" if k.startswith(".") else "") + body + ("$" if k.endswith(".") else ""))
    return re.compile("|".join(alts), re.IGNORECASE)


@lru_cache(maxsize=1)
def _tables() -> list[tuple[re.Pattern, dict[str, str]]]:
    """The abbreviations, as {simplified lowercase key: full form}, in two versions.

    The second has the titla taken out of the keys. It catches words whose titlo
    stands over another letter than usual ("гд҃и", "б҃же").
    """
    forms: dict[str, str] = {}
    from_lower: set[str] = set()
    supplement = False
    for line in (Path(__file__).parent / "titlo.tsv").read_text(encoding="utf-8").splitlines():
        supplement = supplement or line.startswith("# Part 2")
        if not line or line.startswith("#"):
            continue
        raw, full = line.split("\t")
        key, full = _letters(raw), _letters(full)
        lower = key.lower()
        if key != lower:
            # An entry given only with a capital serves lowercase words as well.
            if lower not in from_lower:
                forms.setdefault(lower, _cap(full, False))
        elif supplement or lower not in from_lower or full == _cap(forms[lower], False):
            # Of entries that differed only in accents the first counts, except that
            # the same word without a capital is preferred.
            forms[lower] = full
            from_lower.add(lower)
    bare: dict[str, str] = {}
    for key, full in forms.items():
        plain = _inline(key)
        # Skip "подⷣ" -> "подобен" and the like, which would match ordinary words.
        if len(plain.strip(".")) > 2 and not full.lower().startswith(plain.strip(".")):
            bare.setdefault(plain, full)
    return [(_compile(forms), forms), (_compile(bare), bare)]


def _expand(word: str, pattern: re.Pattern, forms: dict[str, str]) -> str:
    def full(m: re.Match) -> str:
        key = m[0].lower()
        start, end = m.start() == 0, m.end() == len(word)
        value = next(
            forms[k]
            for k in ("." * start + key + "." * end, "." * start + key, key + "." * end, key)
            if k in forms
        )
        if not start:
            return _cap(value, False)
        return _cap(value, True) if m[0][0].isupper() else value

    return pattern.sub(full, word)


def _number(word: str) -> str | None:
    """'рк҃а' -> '121'; None if the word is not a well-formed Cyrillic numeral."""
    s = unicodedata.normalize("NFD", word).lower()
    if _TITLO not in s and "҂" not in s:
        return None
    if re.search(rf"[{_LETTER_TITLA}]", s):
        return None
    s = re.sub(rf"[{_MARKS}]", "", s).translate(_NUMERIC_VARIANTS)
    m = _NUMERAL.fullmatch(s)
    if not m:
        return None
    value = {**_ONES, **_TENS, **_HUNDREDS}
    total = 1000 * sum(value[c] for c in m[1] if c != "҂")
    return str(total + sum(value[c] for c in m.groups()[1:] if c)) if s else None


def simplify_word(word: str) -> str:
    s = _letters(word)
    if re.search(rf"[{_TITLO}{_LETTER_TITLA}]", s) or "҂" in s:
        usual, bare = _tables()
        resolved = _expand(s, *usual)
        if resolved == s:
            if (number := _number(word)) is not None:
                return number
            misplaced = _TITLO in s
            s = _inline(s)
            # A superscript letter alone ("ѿпꙋстиⷯ") need not be an abbreviation.
            resolved = _expand(s, *bare) if misplaced else s
        s = _inline(resolved)
    s = re.sub(r"ъи", "ы", s)
    s = re.sub(r"(?<=[жшщчЖШЩЧ])([ыяю])", lambda m: {"ы": "и", "я": "а", "ю": "у"}[m[1]], s)
    s = re.sub(r"(?<=^[оО]т)ъ(?=[бвгджзклмнопрстуфхцчшщ])", "", s)
    s = re.sub(r"(?<=.)[ъЪ]$", "", s)
    return unicodedata.normalize("NFC", s)


def simplify(text: str) -> str:
    """Simplify a passage known to be Church Slavonic."""
    text = unicodedata.normalize("NFC", text)
    return _WORD.sub(lambda m: simplify_word(m[0]), _SIGNS.sub(" ", text))


# --- questions -------------------------------------------------------------
# A question is not marked up, so Church Slavonic is recognized word by word.
# Modern Russian (and any other language) must come through unchanged.
# (Both cases are listed, as IGNORECASE would take the modern "о" for "ᲂ".)
_SLAVONIC = re.compile(
    rf"[{_TITLO}҄-҇{_LETTER_TITLA}{_PAEROK}̀̑҂"
    r"ѡѻꙍѽѿᲂꙋѹѫѭѧꙙѩꙝꙗꙑѯѱѳѵѣѥꙁꙃꙇѠѺꙌѼѾꙊѸѪѬѦꙘѨꙜꙖꙐѮѰѲѴѢѤꙀꙂꙆ]"
)
_STRESS = re.compile(r"(?<=[аеиоуыэюяіАЕИОУЫЭЮЯІ])́")


def simplify_question(question: str) -> str:
    """Spell any Church Slavonic in a question the way it is spelled in the index."""

    def slavonic(word: str) -> bool:
        if word in ("ѝ", "Ѝ", "ѐ", "Ѐ"):  # Bulgarian and Macedonian pronouns
            return False
        return _SLAVONIC.search(unicodedata.normalize("NFD", word)) is not None

    quoting = any(slavonic(w) for w in _WORD.findall(question))

    def one(m: re.Match) -> str:
        word = m[0]
        if slavonic(word):
            return simplify_word(word)
        # Stress marks and the final "ъ" are not modern spelling either.
        nfd = unicodedata.normalize("NFD", word)
        plain = _STRESS.sub("", nfd)
        old = len(plain) > 1 and plain[-1] in "ъЪ"
        if old:
            plain = plain[:-1]
        if old or quoting:
            plain = re.sub("[іІєЄѕЅ]", lambda c: _LETTERS[c[0]], plain.replace("ї", "і"))
        return word if plain == nfd else unicodedata.normalize("NFC", plain)

    return _WORD.sub(one, question)
