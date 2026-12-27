# pravenc-rag

A RAG pipeline over [pravenc-md](https://github.com/slavonic/pravenc-md)
(Markdown of the Russian-language Orthodox Encyclopedia): an offline indexing
stage that builds a hybrid Qdrant collection, and an online query stage that
answers cross-lingual questions with verified citations. Metadata stays
Russian-canonical throughout.

**Indexing** (offline): parse (`ingest.py`) → chunk (`chunk.py`) → embed with
BGE-M3 (`embed.py`) → write to Qdrant (`store.py`), all orchestrated by the
`pravenc-index build` / `pravenc-index update` commands.

**Query** (online): embed question → Qdrant hybrid RRF → BGE rerank → hydrate
parent sections → a hosted LLM via OpenRouter (or local Ollama) → verified
citations, via `pravenc-ask`.

## Prerequisites

- Python ≥ 3.11
- [Docker](https://docs.docker.com/get-docker/) (to run Qdrant locally)
- [uv](https://docs.astral.sh/uv/) (recommended) or `pip`
- An [OpenRouter](https://openrouter.ai/) API key for the query stage's LLM
  (default provider), or [Ollama](https://ollama.com/) if you'd rather run the
  LLM locally — see `llm.provider` in `config.yaml`
- ~2 GB free disk space for the BGE-M3 weights, plus a few GB more for the
  reranker, plus space for the corpus (and for an Ollama model, if used locally)
- A CUDA GPU is optional but strongly recommended for indexing the full corpus
  and for reranking at query time

## Layout

```
pravenc-rag/
├── config.yaml            # paths, model, chunking, section-type map
├── docker-compose.yml     # local Qdrant
├── pyproject.toml
├── data/pravenc-md/       # the corpus (submodule, git-ignored contents)
└── scripts/
    ├── models.py          # Document / Section / Chunk / Reference / Media
    ├── ingest.py          # one .md → Document (frontmatter, sections, refs, media)
    ├── slavonic.py        # Church Slavonic → modern letters, for search only
    ├── titlo.tsv          # its table of titlo abbreviations
    ├── chunk.py           # Document → child chunks + citation payload
    ├── embed.py           # BGE-M3 dense + sparse
    ├── store.py           # Qdrant hybrid collection + upsert + delete-by-doc
    ├── index.py           # `pravenc-index` CLI (build, update)
    ├── audit.py           # `pravenc-audit` CLI (survey keys + headings)
    ├── hydrate.py         # query-stage: rebuild parent section text from source
    ├── retrieve.py        # query-stage: hybrid search + rerank -> LlamaIndex retriever
    ├── generate.py        # query-stage: hosted/local LLM + CitationQueryEngine + verification
    ├── app.py             # Gradio UI, served by `pravenc-ask ui`
    └── ask.py             # `pravenc-ask` CLI (q, compare, retrieve, models, ui, check)
```

## Setup

### 1. Fetch the corpus

The corpus is a **shallow, sparse submodule** — the pinned commit records
exactly which corpus state each index was built from (citation provenance),
while depth-1 + sparse-checkout keeps only the current article text on disk (no
history, no non-article dirs).

```bash
git submodule add --depth 1 https://github.com/slavonic/pravenc-md data/pravenc-md
git -C data/pravenc-md config core.sparseCheckout true
git -C data/pravenc-md sparse-checkout set articles
```

(If you're cloning this repo fresh and the submodule is already registered,
run `git submodule update --init --depth 1` instead.)

### 2. Start Qdrant

```bash
docker compose up -d
```

If docker is not installed, you can launch Qdrant directly, e.g.:

```bash
cd ~ && mkdir -p qdrant && cd qdrant
curl -L https://github.com/qdrant/qdrant/releases/latest/download/qdrant-x86_64-unknown-linux-musl.tar.gz \
  | tar xz
./qdrant &        # serves on localhost:6333, storage in ./storage
```

### 3. Install the project

```bash
uv venv && source .venv/bin/activate
uv pip install -e .
```

This registers the `pravenc-index`, `pravenc-audit`, and `pravenc-ask` CLI
commands (from `scripts/index.py`, `scripts/audit.py`, and `scripts/ask.py`)
in your virtualenv. `pip install -e .` works too if you don't have `uv`.

`FlagEmbedding` pulls in PyTorch; a CUDA GPU makes indexing the full corpus far
faster, but CPU works fine for smoke tests. The first run downloads the BGE-M3
weights (~2 GB) from Hugging Face, so make sure you have network access and
disk space available.

**On a fresh pod/box, pin torch first.** Fresh GPU pods (and some prebuilt ML
images) ship a mismatched torch/torchvision pair, which fails at import with
`RuntimeError: operator torchvision::nms does not exist`. Install the matched
pair from the right wheel index **before** `pip install -e .`:

```bash
# GPU pod (swap cu124 -> cu121 if `nvidia-smi` shows an older driver):
pip install -r requirements-gpu.txt --index-url https://download.pytorch.org/whl/cu124
# CPU box (query stage / smoke tests):
pip install -r requirements-cpu.txt --index-url https://download.pytorch.org/whl/cpu
# then:
uv pip install -e .
```

Use `--index-url`, **not** `--extra-index-url`. `--extra-index-url` merely adds
the PyTorch index alongside PyPI, and pip will happily resolve `torch` from
PyPI's **CPU-only** wheel — you end up with a `+cpu` build that silently runs
embedding on the CPU even when a GPU is present. `--index-url` replaces the
default index so pip can only pull the CUDA build. If a broken/CPU pair is
already installed, add `--force-reinstall` (or `pip uninstall -y torch
torchvision` first).

**Then verify the GPU before building** — this one line catches a `+cpu` wheel
or a driver mismatch in seconds, instead of after hours of CPU-bound embedding:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# want e.g. '2.6.0+cu124 True'.  '+cpu' or 'False' => stop and fix before building.
```

(A `torchaudio ... requires torch==2.4.1` conflict warning from a preinstalled
pod package is harmless — nothing here uses torchaudio; `pip uninstall -y
torchaudio` silences it if you like.)

## Build the index

```bash
# 1. Survey the corpus — lists frontmatter keys and section headings
pravenc-audit run

# 2. Extend section_types in config.yaml using that output, then smoke-test
#    on a handful of files before committing to a full run
pravenc-index build --limit 50

# 3. Index everything (add --recreate to drop and rebuild the collection)
pravenc-index build
pravenc-index build --recreate
```

## Updating the index

A new version of the corpus starts with a `v…` tag in pravenc-md. After that:

1. **Pull request, automatic.** Once a day the `corpus-update` workflow looks for
   a new tag and opens a draft pull request "Corpus v…". It moves the submodule
   and adds `updates/<tag>.txt`, the list of changed articles. To avoid the wait,
   press *Run workflow* on the Actions page.
2. **Large updates only: index on a GPU pod.** The script finds the versions and
   the last released snapshot by itself:

   ```bash
   cd /root && git clone https://github.com/typiconman/pravenc-rag
   GH_TOKEN=... bash pravenc-rag/runpod/update_on_pod.sh
   ```

   With `GH_TOKEN` (a fine-grained GitHub token for this repository, with
   *Contents: read and write*) it publishes the new snapshot as a release. Without
   it, attach the file (or all the parts) it makes to a new release yourself,
   keeping the names.
3. **Merge the pull request.**
4. **On the server,** run `bash deploy/update_server.sh` and restart the app. If
   there is a released snapshot for the new articles, the script loads it.
   Otherwise it indexes the changed articles there, on the CPU. Over 300 articles
   (`MAX_ARTICLES`), it stops without changing the index; use a pod then.

Update the server only with this script, not with `git submodule update`: sections
are looked up in the articles by number, so articles and index must match. The
script records what the index was built from in `.index-state`; without that file
it starts from the last released snapshot. Small updates need no release: the next
pod run starts from the last released snapshot and includes them.

The workflow needs *Settings → Actions → General → Allow GitHub Actions to create
and approve pull requests*. GitHub turns off daily workflows after 60 days
without activity in the repository; turn it back on from the Actions page.

To apply a list on a machine that already has the index and the new articles, run
`pravenc-index update updates/<tag>.txt`. It deletes every point of each changed
or removed article first (so shrunk or deleted sections leave nothing stale),
then embeds the added and changed files.

Articles must also be re-embedded when the *indexing code* changes. Both
scripts do this by themselves for the Church Slavonic rules; on a pod, `ALSO='some text'` adds
every article containing that text, and `FULL=1` rebuilds everything.

## Books

Besides the encyclopedia, books from azbyka.ru can be searched. They come from
[azbuka-md](https://github.com/typiconman/azbuka-md), a private repository, and
are optional: without access to it, everything else works as before, and
`git submodule update --init` skips it.

The books have their own collection, `azbuka`. **Don't publish a snapshot of it:**
an index contains the text of the books. The scripts release only the
encyclopedia's collection.

**Set up, once, on the server.** The machine needs read access to azbuka-md, for
example a read-only deploy key (azbuka-md → Settings → Deploy keys). Then:

```bash
git pull
git submodule update --init --checkout --depth 1 data/azbuka-md
bash deploy/update_server.sh
```

From then on, `deploy/update_server.sh` keeps the books up to date as well. It
embeds only new and changed passages, and continues where it stopped if it is
interrupted. (Text added early in a book moves the later parts, so those passages
are embedded again too.) The first run takes long on a CPU.

**Add new books** after pushing them to azbuka-md, on your own computer:

```bash
git submodule update --init --remote --checkout data/azbuka-md
git add data/azbuka-md && git commit -m "Update books" && git push
```

Then run `deploy/update_server.sh` on the server.

Chapters are cut into parts of a few pages, which play the role of an article's
sections (see `books.py`). The app has a checkbox to leave the books out; the
default is `retrieval.search_books` in `config.yaml`. `pravenc-ask check` shows
whether the books are indexed.

## Church Slavonic

The embedding model does not know many Church Slavonic letters and marks, and
accents break words apart. For search only, `slavonic.py` therefore respells
everything in `<span class="cu">` in modern letters and writes out titlo
abbreviations: `Гдⷭ҇и, спасѝ ны̀` is indexed as `Господи, спаси ны`. Church
Slavonic in a question is recognized word by word and respelled the same way.
Articles, citations and the text the LLM reads keep the original spelling.

The rules come from [Lingua::CU](https://github.com/typiconman/Perl-Lingua-CU).
Abbreviations are listed in `titlo.tsv`; to add one, append a line to its second
part; the next update on a pod re-embeds the articles with Church Slavonic.

## Moving the index to another machine

Embedding the full corpus is the slowest step (BGE-M3 over every article), so
if you build the index on one machine and want to query from
another, move the built Qdrant
**collection snapshot** instead of re-running `pravenc-index build`.

On the machine that built the index:

```bash
# Create a snapshot (Qdrant writes it server-side under its storage dir)
curl -X POST http://localhost:6333/collections/pravenc/snapshots

# List snapshots to get the exact filename, then download it
curl http://localhost:6333/collections/pravenc/snapshots
curl -o pravenc.snapshot \
  http://localhost:6333/collections/pravenc/snapshots/<snapshot-name>
```

Copy `pravenc.snapshot` to the target machine (`scp`, rsync, cloud storage —
whatever fits), then, with Qdrant running there (`docker compose up -d`):

```bash
curl -X PUT http://localhost:6333/collections/pravenc/snapshots/upload \
  -F "snapshot=@pravenc.snapshot"
```

This recreates the `pravenc` collection from the snapshot, vectors and payload
included — no re-embedding needed. Point `qdrant_url` in `config.yaml` at
wherever Qdrant is running (a rented GPU instance's exposed port, etc.) and
`pravenc-ask` will query it directly; the query stage only needs the embedding
model and reranker locally, plus network access to an LLM. With the default
`llm.provider: openrouter` that's just an `OPENROUTER_API_KEY` export — no
local model to move. If you use `llm.provider: ollama` instead, run Ollama on
the remote instance and set `llm.ollama_url` accordingly.

Within this repository, a zipped snapshot sits in Releases. GitHub takes files
under 2 GB only, so a bigger snapshot is released in parts, named `….1of2`,
`….2of2` and so on. The update scripts join them; to do it by hand, use `cat` with
the parts in order.

## Troubleshooting

- **`pravenc-index` / `pravenc-audit` / `pravenc-ask` command not found** — make
  sure you've activated the virtualenv (`source .venv/bin/activate`) and ran
  `uv pip install -e .` in step 3 of Setup.
- **Qdrant connection errors** — confirm the container is up with
  `docker compose ps`, and that `qdrant_url` in `config.yaml` matches the port
  in `docker-compose.yml` (default `http://localhost:6333`).
- **Empty audit output / `corpus_dir` not found** — check that the submodule
  was checked out (`ls data/pravenc-md/articles`) and that `corpus_dir` in
  `config.yaml` points at it.
- **`pravenc-ask check` reports `LLM: <VAR> is not set`** — export your
  provider's API key under the name `llm.api_key_env` in `config.yaml` points
  at (default `OPENROUTER_API_KEY`).
- **`pravenc-ask check` / `pravenc-ask models` reports an LLM catalog error at
  `api_base`** — confirm the key is valid and `llm.api_base` in `config.yaml`
  is reachable (default `https://openrouter.ai/api/v1`); model slugs on
  OpenRouter churn, so re-run `pravenc-ask models` if `llm.model` or an entry
  in `llm.models` comes back "not in catalog."
- **`pravenc-ask check` reports Ollama FAILED** (only relevant with
  `llm.provider: ollama`) — confirm the Ollama daemon is running
  (`ollama list`) and that `llm.ollama_url` in `config.yaml` matches where it's
  listening (default `http://localhost:11434`); pull the configured model with
  `ollama pull <model>` if it's missing.
- **`ValueError: ... require users to upgrade torch to at least v2.6`** — this
  repo pins `torch>=2.6` in `pyproject.toml`; if you still hit it, your
  environment has a stale `torch` installed outside of `pip install -e .`
  (common on prebuilt ML container images) — reinstall with `uv pip install -e
  .` (or `pip install -e .`) to pick up the pin.
- **`RuntimeError: operator torchvision::nms does not exist`** — a `torchvision`
  built against a different `torch` is ABI-mismatched (common on fresh GPU pods
  and prebuilt ML images). Preferred fix: install the matched pair from the
  pinned requirements file, `pip install --force-reinstall -r requirements-gpu.txt
  --index-url https://download.pytorch.org/whl/cu124` (see step 3 of Setup) —
  `--index-url` (not `--extra-index-url`) forces the CUDA wheels and
  `--force-reinstall` overwrites the mismatched leftover. This repo doesn't use
  `torchvision` directly (only `transformers` imports it opportunistically), so
  `pip uninstall -y torchvision` is a valid quick alternative if you don't want
  it at all.
- **Embedding runs on CPU despite a GPU on the pod** — check
  `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
  A `+cpu` version string means pip pulled the CPU wheel from PyPI (the usual
  cause: `--extra-index-url` instead of `--index-url`, which lets pip fall back
  to PyPI). Reinstall with `--index-url https://download.pytorch.org/whl/cu124`.
  If the string already shows `+cu124` but `cuda.is_available()` is `False`, the
  pod's NVIDIA driver is older than the CUDA build — check `nvidia-smi` and drop
  to `cu121` to match.
- **UI: the "Processing…" state and disabled Ask button never appear when
  served through nginx over HTTPS, but the final answer still shows up** —
  nginx's default `proxy_buffering on` holds the whole streamed response and
  flushes it in one shot at the end instead of forwarding each update as
  `pravenc-ask ui`'s Gradio app produces it, so the two states arrive back-to-
  back and only the last one ever gets painted. Plain HTTP (no proxy in the
  path) streams fine, which is why this only shows up behind nginx. Fix in the
  nginx `location` block proxying to Gradio:

  ```nginx
  location / {
      proxy_pass http://127.0.0.1:7860;
      proxy_buffering off;
      proxy_http_version 1.1;
      proxy_set_header Connection "";

      proxy_set_header Host $host;
      proxy_set_header X-Real-IP $remote_addr;
      proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
      proxy_set_header X-Forwarded-Proto $scheme;

      proxy_read_timeout 300s;
  }
  ```

  `proxy_buffering off` is what actually restores streaming; the rest keep the
  proxied connection alive/correctly-labeled for it. Reload nginx after
  editing (`nginx -t && systemctl reload nginx`).

  Two things people commonly add here that are worth knowing about:
  - **Don't add `proxy_set_header Upgrade $http_upgrade;`.** It's leftover
    advice from older Gradio versions that used WebSocket; this one uses
    Server-Sent Events instead (its client explicitly refuses to speak `ws`).
    The header does nothing useful, and pairing it with `Connection ""` above
    would actively break a real WebSocket upgrade if one were ever attempted,
    since a proper upgrade needs `Connection: upgrade`, not an empty string.
  - **`proxy_read_timeout` doesn't need to match or exceed `llm.request_timeout`
    in `config.yaml`.** Gradio's `/queue/data` stream sends a heartbeat frame
    every 15s (`GRADIO_HEARTBEAT_INTERVAL`) regardless of how long the actual
    request is taking — the work runs in a worker thread, not on the event
    loop that sends heartbeats. With `proxy_buffering off`, each heartbeat
    reaches nginx immediately and resets its inactivity timer, so a value like
    `300s` comfortably survives a `request_timeout: 900` generation.

## Notes

- The filename stem is the article id and equals the number in `source_url`; it
  is the citation key and the cross-reference target key.
- **Parent text is not stored in Qdrant.** Payloads hold vectors, citation
  metadata, and the child text only; `hydrate.ParentHydrator` rebuilds the full
  section text from the source file at query time (cached per document). This
  avoids duplicating section text across every chunk — the dominant index-size
  cost on a corpus this large. It assumes the on-disk article matches what was
  indexed, which the update workflow keeps true.
- Reference sections (`Источники`, `Литература`) are tagged, not dropped — the
  query side can filter them in or out via the `section_type` payload index.
- Resolved cross-references (`refs_resolved`) form a see-also graph by article
  id; unresolved ones are kept separately for later title-based resolution.
- `/char/` glyph images become a `⟨glyph⟩` placeholder in the text so the gap is
  visible rather than a silent join, with the source URL kept in `media`.
- Re-indexing is idempotent: chunk ids map to stable Qdrant point UUIDs, so a
  rebuild overwrites points instead of duplicating them.

## Query stage

Generation runs against a **hosted LLM** by default (`llm.provider:
openrouter` in `config.yaml`) rather than a local model — export an
[OpenRouter](https://openrouter.ai/) API key under the variable named in
`llm.api_key_env` (default `OPENROUTER_API_KEY`):

```bash
export OPENROUTER_API_KEY=sk-or-...
```

`llm.model` is the active model (a slug like `qwen/qwen3.6-27b`); `llm.models`
is a candidate list used by the UI's model picker and by `pravenc-ask
compare`. OpenRouter's catalog changes weekly, so treat the defaults in
`config.yaml` as a starting point — `pravenc-ask models` lists what's actually
live for your key.

If you'd rather run the LLM locally, set `llm.provider: ollama` and pull a
model first:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma3:12b        # gemma3:4b (3.3 GB) is far faster on CPU
```

Check everything is wired up, then ask:

```bash
pravenc-ask check                        # Qdrant points, LLM provider, corpus
pravenc-ask models --filter qwen         # live model catalog for your provider
pravenc-ask q "Кто такой Алексий, человек Божий?"
pravenc-ask q "Who was Alexius, Man of God?" --language en --model google/gemma-4-31b-it
pravenc-ask compare "Заменил ли канон кондак?"   # same question across llm.models
pravenc-ask retrieve "Кто такой Алексий, человек Божий?"   # ranked candidates, no LLM call
pravenc-ask q "Кто такой Алексий, человек Божий?" --debug  # narrate every step live
pravenc-ask ui                           # http://localhost:7860
```

### How the query path works

1. **Encode** the question with BGE-M3 (dense + sparse). Cross-lingual, so an
   English question retrieves Russian passages.
2. **Hybrid search** in Qdrant: dense and sparse prefetch, fused server-side
   with RRF, filtered to exclude bibliography sections by default.
3. **Rerank** the top candidates with BGE-reranker-v2-m3.
4. **Hydrate** each surviving chunk to its full parent section from the corpus
   (nothing but child text lives in the index), deduplicating chunks that share
   a section.
5. **Generate** with the configured LLM (hosted via OpenRouter by default, or
   local Ollama) through `CitationQueryEngine`, which numbers the sources and
   asks for `[N]` markers.
6. **Verify** every bracketed marker the model emits against the sources
   actually retrieved. Anything that isn't a valid in-range `[N]` — an
   out-of-range number, `[New Source]`, `[Author, pages]` — is stripped and
   reported; an answer with no valid citations is flagged.

### Notes

- **`--language auto|ru|en`** (on `q`, `compare`, and as a radio button in the
  UI) controls the language of the generated answer — not the query language,
  which can be anything BGE-M3 embeds (retrieval is cross-lingual regardless).
  `auto` (the default) picks by the Cyrillic-character ratio of the *question*:
  ≥80% Cyrillic answers in Russian, ≤20% answers in English, and in the mixed
  middle — an English question quoting a Cyrillic title, say — the language of
  the question's first word decides. Pass `ru` or `en` explicitly to bypass
  detection entirely, which matters for genuinely ambiguous questions or when
  you want a consistent language across a `compare` run regardless of how the
  question happens to be phrased. Either way, article titles inside citations
  stay in their original Cyrillic form even in English answers — the Russian
  title is the citation anchor and must stay verifiable against the printed
  edition.
- **Model choice matters for citation discipline.** Smaller/looser models
  fabricate citation-shaped brackets (author names, page ranges, multi-number
  markers) more often than they invent plain out-of-range `[N]`s; `pravenc-ask
  compare` and the `suspect` flag (3+ fabricated markers, or none at all) help
  spot this per model.
- **`num_ctx` matters for Ollama.** Its default context is much smaller than
  most models' nominal window and will silently truncate retrieved sections,
  which looks like the model ignoring its sources. `llm.num_ctx` is passed
  through explicitly; for the OpenRouter path it's used as a context-window
  hint rather than an enforced truncation point.
- **Reranking is the CPU bottleneck** — one cross-encoder pass per candidate.
  Lower `retrieval.rerank_candidates`, or set `use_reranker: false`, if queries
  feel slow. Both are also toggles in the UI. `pravenc-ask compare` retrieves
  **once** (embedding, hybrid search, reranking are model-independent) and
  reuses that pool across every model, so comparing N models costs one
  retrieval plus N generations, not N of each.
- **`pravenc-ask retrieve`** runs the same retrieval pipeline as `q`/`compare`
  but stops before generation — no LLM call, no API key needed. It prints every
  candidate ranked by score (rerank score if `use_reranker` is on, hybrid RRF
  score otherwise), marks with `>` the ones that would actually be sent to the
  LLM (`top_n` after dedup by section), and summarizes distinct articles in the
  pool. Use it to debug retrieval quality in isolation: is the article you
  expect even in the candidate pool, or is a broad, loosely-related article
  crowding it out? `--rerank`/`--no-rerank` overrides `use_reranker` for that
  one run, so you can A/B whether reranking is helping for a given query
  without touching `config.yaml`.
- **`--debug`** (on `q` and `compare`) narrates the full pipeline live, as each
  stage runs, instead of only printing the final answer:
  - `[retrieve]` — the hybrid-search candidates (embed + search timing), in the
    exact table format `pravenc-ask retrieve` uses.
  - `[rerank]` — the reordered candidates after the cross-encoder pass (or a
    one-line note if `use_reranker` is off), plus timing.
  - `[llm]` — the provider, model, and context window about to be called;
    then, after the response, its raw length and generation time; then which
    citation markers were kept vs. stripped as fabricated.
- The index stores `doc_id` + `section_idx`, not section text, so **the corpus
  checkout must match the commit the index was built from** or hydration
  misaligns. Run `pravenc-index update` whenever you bump the submodule.