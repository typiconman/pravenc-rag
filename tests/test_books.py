"""Books: parsing, incremental indexing and search. Run: python -m tests.test_books

Needs neither the embedding model nor a Qdrant server.
"""
import dataclasses
import hashlib
import re
import tempfile
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from scripts import index
from scripts.books import PART_CHARS, BookChunker, parse_book
from scripts.config import Config
from scripts.hydrate import ParentHydrator
from scripts.retrieve import HybridRetriever
from scripts.store import Store

BOOK = """---
book_title: {title}
author: Иван Иванов
source: 'Иванов И. {title}. - Москва, 1900.'
source_url: https://example.org/book/
---
Вступление.

# Часть 1[^h]

## \\* \\* \\*

## Глава 1

Текст с примечанием[^1], а также[^2]:

[^2]: это ещё текст.

5) Пункт пятый <span class="cu">Гдⷭ҇и</span>.

    Строка с отступом.

Чтение бѫд[е](ѫ)тъ и [ссылка](https://example.org).

| Слово | Перевод |
| --- | --- |
| один | два |

{long}

[^h]: К заглавию.

[^1]: Там-же

[^2]: Начало примечания.

    Продолжение примечания.

[^3]: Ничье примечание.

# Литература

Книга.
"""


def write_book(folder: Path, author="Ivanov", title="Лекции", n=60) -> Path:
    path = folder / author / "lektsii.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    long = "\n\n".join(f"Абзац {i} о предмете {author}{i}. " + "Слово за слово. " * 20 for i in range(n))
    path.write_text(BOOK.format(title=title, long=long), encoding="utf-8")
    return path


def test_parse():
    folder = Path(tempfile.mkdtemp())
    path = write_book(folder)
    doc = parse_book(path, folder, {"Литература": "literature"})
    index_doc = parse_book(path, folder, {"Литература": "literature"}, simplify_slavonic=True)
    assert doc.id == "Ivanov/lektsii"
    first = doc.sections[1]
    assert first.heading == "Часть 1 › Глава 1"
    for expected in ("(прим. 1), а также (прим. 2):", "это ещё текст", "5) Пункт пятый Гдⷭ҇и.",
                     "Строка с отступом.", "бѫд[е](ѫ)тъ и ссылка.", "один | два |", "Прим. h: К заглавию.", "Прим. 1: Там-же",
                     "Продолжение примечания."):
        assert expected in first.text, expected
    assert "Господи" in index_doc.sections[1].text and "(прим." not in index_doc.sections[1].text
    assert sum("Прим. 3: Ничье" in s.text for s in doc.sections) == 1
    assert doc.sections[-1].type == "literature"
    assert len(doc.sections) > 4 and all(len(s.text) < PART_CHARS + 500 for s in doc.sections)
    # the same cuts for the index and for the LLM
    assert [s.heading for s in doc.sections] == [s.heading for s in index_doc.sections]
    for a, b in zip(doc.sections, index_doc.sections):
        assert re.findall(r"Абзац \d+", a.text) == re.findall(r"Абзац \d+", b.text)


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, words):
        return " ".join(words)


class FakeEmbedder:
    """Deterministic vectors in which texts that share words are similar."""

    embedded = 0

    def __init__(self, *_):
        pass

    def encode(self, texts, batch_size=16):
        dense, sparse = np.zeros((len(texts), 64), np.float32), []
        for row, text in zip(dense, texts):
            words = {}
            for w in re.findall(r"\w+", text.lower()):
                n = int(hashlib.md5(w.encode()).hexdigest()[:6], 16)
                row[n % 64] += 1
                words[n] = words.get(n, 0) + 0.1
            row /= np.linalg.norm(row) or 1
            sparse.append(words)
        FakeEmbedder.embedded += len(texts)
        return dense, sparse


def setup(folder: Path):
    cfg = dataclasses.replace(
        Config.load(Path(__file__).parent.parent / "config.yaml"),
        books_dir=folder, dense_dim=64, max_tokens=60, overlap_tokens=5, corpus_dir=folder,
    )
    cfg.retrieval.use_reranker = False
    client = QdrantClient(":memory:")

    class MemoryStore(Store):
        def __init__(self, url, collection, dense_dim, timeout):
            self.client, self.collection, self.dense_dim = client, collection, dense_dim

    class WordChunker(BookChunker):
        def __init__(self, _model, max_tokens, overlap):
            self.tok, self.max_tokens, self.overlap = WordTokenizer(), max_tokens, overlap
            self.prefix_context, self.expand_sigla = True, False

    index.Store, index.Embedder, index.BookChunker = MemoryStore, FakeEmbedder, WordChunker
    index.Config = type("C", (), {"load": staticmethod(lambda _: cfg)})
    return cfg, client


def sync() -> int:
    FakeEmbedder.embedded = 0
    index.books(config="", count=False)
    return FakeEmbedder.embedded


def test_sync_and_search():
    folder = Path(tempfile.mkdtemp())
    write_book(folder, "Ivanov")
    path = write_book(folder, "Petrov")
    cfg, client = setup(folder)
    size = lambda: client.count("azbuka").count

    # books not indexed yet: only the encyclopedia is searched
    retriever = HybridRetriever(cfg, FakeEmbedder(), client)
    assert not retriever.books_available()

    total = sync()
    assert total == size() > 20
    assert sync() == 0                                        # nothing changed
    path.write_text(path.read_text().replace("Абзац 30 ", "Раздел 30 "))
    assert 0 < sync() <= 3                                    # one changed passage
    client.delete("azbuka", models.PointIdsList(points=[client.scroll("azbuka", limit=1)[0][0].id]))
    assert sync() == 1                                        # an interrupted run continues
    write_book(folder, "Petrov", n=10)
    sync()
    assert size() < total                                     # old passages are gone

    # the passage found is in the part the LLM gets, for books of the same name too
    index.Store("", cfg.collection, 64, 0).ensure_collection()
    assert retriever.books_available()
    for author, n in (("Ivanov", 40), ("Petrov", 5)):
        nodes = retriever.retrieve(f"предмете {author}{n}")
        assert any(x.metadata["doc_id"] == f"{author}/lektsii" and f"{author}{n}." in x.text for x in nodes)
        assert "Православная" not in nodes[0].metadata["citation"]

    path.unlink()
    (folder / "Ivanov/lektsii.md").unlink()
    before = size()
    sync()
    assert size() == before                                   # no books on disk: keep the index
    assert ParentHydrator(folder, books_dir=folder).hydrate({"doc_id": "a/b", "section_idx": 0}) == ""


def test_encyclopedia_only():
    folder = Path(tempfile.mkdtemp())
    write_book(folder)
    cfg, client = setup(folder)
    articles = index.Store("", cfg.collection, 64, 0)
    articles.ensure_collection()
    texts = {"1": "Абзац о предмете", "2": "Лекции о предмете", "3": "Совсем другое"}
    for doc_id, text in texts.items():
        (folder / f"{doc_id}.md").write_text(f"---\narticle_title: Статья {doc_id}\n---\n{text}\n")
    dense, sparse = FakeEmbedder().encode(list(texts.values()))
    articles.upsert([1, 2, 3], dense, sparse, [
        {"doc_id": d, "section_idx": 0, "section_type": "body", "text": t} for d, t in texts.items()
    ])
    retriever = HybridRetriever(cfg, FakeEmbedder(), client)
    found = lambda: [n.metadata["doc_id"] for n in retriever.retrieve("абзац о предмете")]
    without_index = found()                                   # books not indexed
    assert without_index[0] == "1" and set(without_index) <= set(texts)
    sync()
    assert any("/" in d for d in found())
    cfg.retrieval.search_books = False                        # books switched off
    assert found() == without_index


def test_two_collections_search_like_one():
    folder = Path(tempfile.mkdtemp())
    cfg, client = setup(folder)
    rng = np.random.default_rng(1)
    for name in ("pravenc", "azbuka", "both"):
        index.Store("", name, 64, 0).ensure_collection()
    for i in range(400):
        v = rng.normal(size=64)
        words = rng.choice(300, 8, replace=False)
        point = dict(dense=[v / np.linalg.norm(v)], sparse=[{int(w): float(rng.random()) for w in words}],
                     payloads=[{"doc_id": str(i), "section_type": "other" if i % 7 else "literature"}])
        for name in ("pravenc" if i % 5 else "azbuka", "both"):
            index.Store("", name, 64, 0).upsert([i], **point)
    for _ in range(20):
        q = rng.normal(size=64)
        dense = (q / np.linalg.norm(q)).tolist()
        sparse = models.SparseVector(indices=[int(x) for x in rng.choice(300, 10, replace=False)],
                                     values=[float(x) for x in rng.random(10)])
        r = HybridRetriever(cfg, FakeEmbedder(), client)
        ours = r._search_all(["pravenc", "azbuka"], dense, sparse)
        one = client.query_points(
            "both", query=models.FusionQuery(fusion=models.Fusion.RRF), limit=40,
            prefetch=[models.Prefetch(query=dense, using="dense", limit=40, filter=r._filter()),
                      models.Prefetch(query=sparse, using="sparse", limit=40, filter=r._filter())],
        ).points
        assert np.allclose([p.score for p in ours], [p.score for p in one])
        cut = one[-1].score + 1e-9        # equal scores may be ordered differently
        assert {p.id for p in ours if p.score > cut} == {p.id for p in one if p.score > cut}


if __name__ == "__main__":
    test_parse()
    test_sync_and_search()
    test_encyclopedia_only()
    test_two_collections_search_like_one()
    print("ok")
