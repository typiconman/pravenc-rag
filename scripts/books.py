"""Parse and chunk whole books (azbuka-md) for the second, optional collection.

A book differs from an encyclopedia article in ways that matter here:

* **Length.** A chapter can run to a million characters, far too much to hand to
  the LLM. Each chapter is cut at paragraph boundaries into parts of a few pages,
  and a part plays the role a section has in an article. The cuts are made in the
  Markdown source, so they are the same for the index and for the LLM.
* **Headings.** "Глава 2" says nothing alone, so a part carries the whole path of
  headings above it.
* **Footnotes.** Many citations are in them. Each note is moved to the part that
  refers to it.
* **No headword.** Titles are not abbreviated in the text, so there is no siglum
  expansion, and no signature to strip.
"""
from __future__ import annotations

import re
from pathlib import Path

import frontmatter
from markdown_it import MarkdownIt

from .chunk import Chunker
from .ingest import _normalize, _simplify_slavonic, _walk_inline
from .models import Document, Section

PART_CHARS = 7000        # of Markdown source, notes included
TITLE_CHARS = 120        # of a title or a single heading, in the text to embed
HEADING_CHARS = 100
# The embedding model reads 512 tokens; leave room for title and headings.
MAX_TOKENS = 400

# Without the block rules that would drop text or its numbering: indented lines are
# not code here, "5) ..." is a paragraph, and "[x]: ..." is not a link definition.
_md = MarkdownIt("commonmark").enable("table").disable(
    ["code", "fence", "html_block", "list", "reference", "lheading", "hr"]
)

_HEADING = re.compile(r"(#{1,6})\s+(.*)")
_NOTE_DEF = re.compile(r"\[\^([^\]]+)\]:\s*(.*)")
_NOTE_REF = re.compile(r"\[\^([^\]]+)\]")
_NOT_A_LINK = re.compile(r"\]\((?!https?:|/|#)")    # editors write "бѫд[е](ѫ)тъ"


def book_id(path: Path, books_dir: Path) -> str:
    """Path below ``books_dir`` without ".md". It always has a "/", unlike an article
    id, and tells apart books of the same name by different authors."""
    return path.relative_to(books_dir).with_suffix("").as_posix()


def find_books(books_dir: Path | None) -> list[Path]:
    return sorted(books_dir.glob("*/*.md")) if books_dir else []


def _take_notes(lines: list[str]) -> tuple[list[str], dict[str, str]]:
    """Split off the footnotes. Where a note was, a line "\\0<id>" is left, so that a
    note nothing refers to can stay in its place."""
    starts = {}
    for i, line in enumerate(lines):
        if m := _NOTE_DEF.match(line):
            starts[m[1]] = i      # a repeated id: the last one is the note
    notes: dict[str, str] = {}
    body: list[str] = []
    i = 0
    while i < len(lines):
        m = _NOTE_DEF.match(lines[i])
        if not m or starts[m[1]] != i:
            body.append(lines[i])
            i += 1
            continue
        text = [m[2]]
        i += 1
        while i < len(lines):     # continued by indented lines, maybe after blank ones
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j == len(lines) or not lines[j].startswith(("    ", "\t")):
                break
            text += [""] * (j > i) + [lines[j].strip()]
            i = j + 1
        notes[m[1]] = "\n".join(text)
        body += ["", "\0" + m[1], ""]
    return body, notes


def _plain(source: str, simplify_slavonic: bool) -> str:
    """Markdown source -> text, one line per paragraph or table row."""
    # The LLM gets a plain marker: in brackets it would look like a citation.
    source = _NOTE_REF.sub("" if simplify_slavonic else r" (прим. \1)", source)
    source = _NOT_A_LINK.sub(r"]\(", source)
    parts: list[str] = []
    in_cell = False
    for tok in _md.parse(source):
        if tok.type == "inline":
            _walk_inline(tok.children or [], parts, [], [], [], mark_cu=simplify_slavonic)
            if not in_cell:
                parts.append("\n")
        elif tok.type in ("td_open", "th_open"):
            in_cell = True
        elif tok.type in ("td_close", "th_close"):
            in_cell = False
            parts.append(" | ")
        elif tok.type == "tr_close":
            parts.append("\n")
    text = "".join(parts)
    return _normalize(_simplify_slavonic(text) if simplify_slavonic else text)


def _parts(content: str):
    """Yield (headings, blocks, note ids) for each part of a book, in Markdown source."""
    lines, notes = _take_notes(content.split("\n"))
    referred = {r for text in [*lines, *notes.values()] for r in _NOTE_REF.findall(text)}

    path: list[tuple[int, str]] = []    # (level, heading) of the headings above
    blocks: list[str] = []
    used: list[str] = []
    placed: set[str] = set()
    size = 0

    def add(block: str):
        nonlocal size
        # notes can have notes; `found` grows while it is read
        found = [r for r in _NOTE_REF.findall(block)]
        for r in found:
            if r in notes:
                found += [x for x in _NOTE_REF.findall(notes[r]) if x not in found]
        new = [r for r in dict.fromkeys(found) if r in notes and r not in placed]
        length = len(block) + sum(len(notes[r]) for r in new)
        full = None
        if size and size + length > PART_CHARS:
            full = take()
        if block:
            blocks.append(block)
        used.extend(new)
        placed.update(new)
        size += length
        return full

    def take():
        nonlocal blocks, used, size
        part = ([h for _, h in path if h], blocks, used)
        blocks, used, size = [], [], 0
        return part

    current: list[str] = []
    heading_notes = ""

    def close():
        nonlocal current, heading_notes
        text, current = "\n".join(current), []
        if not text:
            return None
        text, heading_notes = heading_notes + text, ""
        return add(text)

    for line in [*lines, ""]:
        heading = _HEADING.match(line)
        if line.strip() and not heading and not line.startswith("\0"):
            current.append(line.strip())
            continue
        if part := close():
            yield part, notes
        if heading:
            if blocks or used:
                yield take(), notes
            level = len(heading[1])
            # An ornament ("* * *") starts a new part under the same headings.
            title = _plain(_NOTE_REF.sub("", heading[2]), False)
            path = [(l, h) for l, h in path if l < level]
            path.append((level, title if re.search(r"\w", title) else ""))
            # Notes on the heading go with the text below it.
            heading_notes += "".join(f"[^{r}]" for r in _NOTE_REF.findall(heading[2]))
        elif line.startswith("\0") and line[1:] not in referred:
            used.append(line[1:])
            placed.add(line[1:])
            size += len(notes[line[1:]])
    if blocks or used:
        yield take(), notes


def parse_book(
    path: str | Path,
    books_dir: str | Path,
    section_types: dict[str, str] | None = None,
    simplify_slavonic: bool = False,
) -> Document:
    """Parse one book. ``simplify_slavonic`` is for the text to be indexed only, as in
    ``parse_article``; there, the note numbers in the text are left out as well."""
    path = Path(path)
    post = frontmatter.load(str(path))
    meta = post.metadata
    author = str(meta.get("author") or "").strip()
    doc = Document(
        id=book_id(path, Path(books_dir)),
        title=str(meta.get("book_title") or path.stem).strip(),
        authors=[author] if author else [],
        volume=None,
        page_numbers=None,
        source_url=str(meta.get("source_url") or "").strip(),
        downloaded_at=str(meta["downloaded_at"]) if meta.get("downloaded_at") else None,
        source=str(meta.get("source") or "").strip() or None,
    )
    for (headings, blocks, used), notes in _parts(post.content):
        text = [_plain("\n\n".join(blocks), simplify_slavonic)] if blocks else []
        for n in used:
            text.append(f"Прим. {n}: " + _plain(notes[n], simplify_slavonic))
        last = headings[-1].strip(" .") if headings else ""
        doc.sections.append(Section(
            type=(section_types or {}).get(last, "other") if headings else "body",
            heading=" › ".join(headings) or None,
            text="\n".join(text),
        ))
    return doc


class BookChunker(Chunker):
    def __init__(self, model_name: str, max_tokens: int = 512, overlap_tokens: int = 64):
        super().__init__(model_name, min(max_tokens, MAX_TOKENS), overlap_tokens,
                         expand_sigla=False)

    def _prefix(self, text: str, doc: Document, section: Section) -> str:
        def short(s: str, n: int) -> str:
            return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "…"

        header = [*doc.authors, short(doc.title, TITLE_CHARS)]
        # the two innermost headings say most
        header += [short(h, HEADING_CHARS) for h in (section.heading or "").split(" › ")[-2:] if h]
        return ". ".join(header) + "\n\n" + text

    def _payload(self, doc: Document, section: Section, text: str, section_idx: int) -> dict:
        payload = super()._payload(doc, section, text, section_idx)
        # The author is needed to tell "Лекции по литургике" from its namesake.
        payload["article_title"] = f"{doc.title} ({', '.join(doc.authors)})" if doc.authors else doc.title
        payload["citation"] = " — ".join(x for x in (doc.source or doc.title, doc.source_url) if x)
        return payload
