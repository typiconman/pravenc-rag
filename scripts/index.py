"""Offline indexing entry point: repo -> parse -> chunk -> embed -> Qdrant.

    pravenc-index build                     # index the whole corpus
    pravenc-index build --recreate          # drop and rebuild the collection
    pravenc-index build --limit 50          # smoke-test on the first 50 files

    pravenc-index update updates/v2.4.txt   # apply a change manifest incrementally

    pravenc-index books                     # bring the books collection up to date
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path

import typer

from .books import BookChunker, find_books, parse_book
from .chunk import Chunker
from .config import Config
from .embed import Embedder
from .ingest import parse_article
from .store import Store

app = typer.Typer(add_completion=False)

# Fixed namespace so a chunk's string id maps to a stable Qdrant UUID across runs
# (upserts are then idempotent — re-indexing overwrites rather than duplicates).
_NS = uuid.UUID("6f9619ff-8b86-d011-b42d-00cf4fc964ff")


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NS, chunk_id))


def _index_files(files, cfg, store, chunker, embedder, progress_every: int = 200) -> int:
    """Parse, chunk, embed and upsert a list of article files. Returns chunk count."""
    ids: list[str] = []
    texts: list[str] = []
    payloads: list[dict] = []
    n_chunks = 0

    def flush() -> None:
        nonlocal n_chunks
        if not texts:
            return
        dense, sparse = embedder.encode(texts, batch_size=cfg.batch_size)
        store.upsert(ids, dense, sparse, payloads)
        n_chunks += len(texts)
        ids.clear()
        texts.clear()
        payloads.clear()

    for n, f in enumerate(files, 1):
        doc = parse_article(f, cfg.section_types, simplify_slavonic=True)
        for ch in chunker.chunk_document(doc):
            ids.append(_point_id(ch.id))
            texts.append(ch.text)
            payload = dict(ch.payload)
            payload["chunk_id"] = ch.id
            payloads.append(payload)
            if len(texts) >= cfg.batch_size:
                flush()
        if progress_every and n % progress_every == 0:
            typer.echo(f"  {n}/{len(files)} files, {n_chunks + len(texts)} chunks")
    flush()
    return n_chunks


def _parse_manifest(text: str) -> tuple[list[str], list[str]]:
    """Read `git diff --name-status` output -> (stems_to_index, stems_to_delete).

    Handles A/M/D and R.../C... (rename/copy carry two paths). Only articles/*.md
    lines are considered; anything else is ignored.
    """
    to_index: list[str] = []
    to_delete: list[str] = []
    for line in text.splitlines():
        line = line.rstrip()
        if not line:
            continue
        parts = line.split("\t")
        status = parts[0][:1]
        paths = [p for p in parts[1:] if p.endswith(".md")]
        if not paths:
            continue
        if status in ("A", "M"):
            stem = Path(paths[0]).stem
            to_delete.append(stem)   # M needs a clean slate; A is a harmless no-op
            to_index.append(stem)
        elif status == "D":
            to_delete.append(Path(paths[0]).stem)
        elif status in ("R", "C"):
            old, new = paths[0], paths[-1]
            if status == "R":
                to_delete.append(Path(old).stem)
            to_delete.append(Path(new).stem)
            to_index.append(Path(new).stem)
    return list(dict.fromkeys(to_index)), list(dict.fromkeys(to_delete))


@app.command()
def build(
    config: str = "config.yaml",
    recreate: bool = typer.Option(False, help="Drop and recreate the collection first."),
    limit: int = typer.Option(0, help="Index only the first N files (0 = all)."),
) -> None:
    cfg = Config.load(config)
    store = Store(cfg.qdrant_url, cfg.collection, cfg.dense_dim, cfg.qdrant_timeout)
    store.ensure_collection(recreate=recreate)
    chunker = Chunker(cfg.embed_model, cfg.max_tokens, cfg.overlap_tokens)
    embedder = Embedder(cfg.embed_model)

    files = sorted(Path(cfg.corpus_dir).glob("*.md"))
    if limit:
        files = files[:limit]
    typer.echo(f"Indexing {len(files)} files -> collection '{cfg.collection}'")
    n_chunks = _index_files(files, cfg, store, chunker, embedder)
    typer.echo(f"Done: {n_chunks} chunks indexed.")


@app.command()
def update(
    manifest: str = typer.Argument(..., help="Path to a change manifest (git --name-status)."),
    config: str = "config.yaml",
) -> None:
    """Apply an incremental corpus update from a maintainer-emitted manifest.

    Deletes the points of every changed/removed/renamed article first (so
    shrunk or deleted sections leave nothing stale), then re-indexes the
    added/modified/new-name files.
    """
    cfg = Config.load(config)
    to_index, to_delete = _parse_manifest(Path(manifest).read_text(encoding="utf-8"))

    store = Store(cfg.qdrant_url, cfg.collection, cfg.dense_dim, cfg.qdrant_timeout)
    store.ensure_collection(recreate=False)

    files = [Path(cfg.corpus_dir) / f"{s}.md" for s in to_index]
    missing = [f for f in files if not f.exists()]
    files = [f for f in files if f.exists()]
    if missing:
        typer.echo(f"  warning: {len(missing)} manifest files not found on disk (skipped)")

    # Load the model before deleting anything: if that fails, the index is untouched.
    if files:
        chunker = Chunker(cfg.embed_model, cfg.max_tokens, cfg.overlap_tokens)
        embedder = Embedder(cfg.embed_model)

    for stem in to_delete:
        store.delete_doc(stem)

    n_chunks = 0
    if files:
        n_chunks = _index_files(files, cfg, store, chunker, embedder, progress_every=10)

    typer.echo(
        f"update: {len(to_delete)} docs cleared, {len(files)} re-indexed ({n_chunks} chunks)."
    )


@app.command()
def books(
    config: str = "config.yaml",
    count: bool = typer.Option(False, help="Only print the number of passages to embed."),
) -> None:
    """Bring the books collection in line with the books on disk.

    Every passage is stored with a hash of its content, so only new and changed ones
    are embedded, whatever the reason for the change (the book, the Church Slavonic
    rules, the chunking). No manifest is needed, and an interrupted run continues
    where it stopped.
    """
    cfg = Config.load(config)
    files = find_books(cfg.books_dir)
    if not files:       # rather than emptying the collection
        typer.echo("0" if count else f"No books found in {cfg.books_dir}; nothing to do.")
        return
    store = Store(cfg.qdrant_url, cfg.books_collection, cfg.dense_dim, cfg.qdrant_timeout)
    chunker = BookChunker(cfg.embed_model, cfg.max_tokens, cfg.overlap_tokens)
    wanted: dict[str, tuple[str, dict]] = {}
    for f in files:
        doc = parse_book(f, cfg.books_dir, cfg.section_types, simplify_slavonic=True)
        for ch in chunker.chunk_document(doc):
            payload = dict(ch.payload, chunk_id=ch.id)
            content = json.dumps([cfg.embed_model, ch.text, payload], ensure_ascii=False, sort_keys=True)
            payload["hash"] = hashlib.sha256(content.encode()).hexdigest()[:32]
            wanted[_point_id(ch.id)] = (ch.text, payload)

    present = store.hashes() if store.client.collection_exists(store.collection) else {}
    todo = [i for i, (_, payload) in wanted.items() if present.get(i) != payload["hash"]]
    if count:
        typer.echo(len(todo))
        return
    typer.echo(f"{len(files)} books, {len(wanted)} passages: {len(todo)} to embed")
    if todo:
        embedder = Embedder(cfg.embed_model)
        store.ensure_collection()
        start = shown = time.monotonic()
        for n in range(0, len(todo), cfg.batch_size):
            ids = todo[n : n + cfg.batch_size]
            dense, sparse = embedder.encode([wanted[i][0] for i in ids], batch_size=cfg.batch_size)
            store.upsert(ids, dense, sparse, [wanted[i][1] for i in ids])
            done, now = n + len(ids), time.monotonic()
            if now - shown > 60:
                left = (now - start) / done * (len(todo) - done) / 60
                typer.echo(f"  {done}/{len(todo)} passages, about {left:.0f} min left")
                shown = now
    stale = [i for i in present if i not in wanted]
    for n in range(0, len(stale), 1000):
        store.delete_points(stale[n : n + 1000])
    typer.echo(f"Done: {len(todo)} passages embedded, {len(stale)} old ones deleted.")


if __name__ == "__main__":
    app()
