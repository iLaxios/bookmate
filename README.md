# Bookmate - first increment

A PDF book chatbot with provider-independent model and storage interfaces.
The current integrations use an OpenAI-compatible model API, local Qdrant,
PyMuPDF, and LangSmith. FastAPI serves the API, Streamlit provides the UI,
and LangChain/LangGraph handle chunking and workflow orchestration.

## Setup

Use Python 3.11-3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Configure these environment variables yourself, either in your shell or a
local `.env` in the project root (the application loads it automatically):

| Variable | Purpose / default |
| --- | --- |
| `MODEL_API_KEY` | Required credential for the model endpoint |
| `CHAT_MODEL` | `google/gemma-4-31b-it:free`; rewriting, expansion, reranking, and answers |
| `ANALYSIS_MODEL` | `nvidia/nemotron-3.5-lightning:free`; book overviews and question classification |
| `EMBEDDING_MODEL` | `openai/text-embedding-3-small` |
| `MODEL_BASE_URL` | OpenAI-compatible endpoint; defaults to `https://openrouter.ai/api/v1` |
| `TRACING_ENABLED` | Set `true` to enable tracing; defaults to `false` |
| `TRACING_API_KEY` | Required when tracing is enabled |
| `TRACING_PROJECT` | `bookmate` |
| `TRACING_ENDPOINT` | Optional LangSmith API URL for your workspace's region |
| `TRACING_AGENT_ID` | Optional LangSmith agent ID; requires `TRACING_AGENT_ENVIRONMENT` |
| `TRACING_AGENT_ENVIRONMENT` | Optional LangSmith agent environment; requires `TRACING_AGENT_ID` |
| `VECTOR_STORE_PATH` | `./data/qdrant` |
| `API_BASE_URL` | UI's backend URL, `http://127.0.0.1:8000` |
| `RETRIEVAL_CANDIDATES` | Maximum fused passages considered for reranking; default `20`, maximum `50` |
| `RETRIEVAL_K` | Final passages used to answer; default `4`, no greater than `RETRIEVAL_CANDIDATES` |

Both chat models and embeddings use the configured endpoint, key, and model names.
Existing `CHAT_MODEL` environment settings override the new default. The two
`:free` chat models are subject to OpenRouter availability and rate limits;
the embedding model is separate and may incur charges. To use another
OpenAI-compatible endpoint, change `MODEL_BASE_URL`, `MODEL_API_KEY`,
`CHAT_MODEL`, `ANALYSIS_MODEL`, and `EMBEDDING_MODEL`; it must support both
chat completions and embeddings. Native non-compatible APIs require a new model adapter.
Changing the embedding provider or model requires re-uploading existing books.

Existing `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `LANGSMITH_TRACING`,
`LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`,
`LANGSMITH_AGENT_ID`, `LANGSMITH_AGENT_ENVIRONMENT`, and `QDRANT_PATH` variables remain
supported as compatibility aliases. When both names are supplied in the same
configuration source, the generic name takes precedence. Normal environment
variable precedence over `.env` values still applies.

For tracing, configure `TRACING_ENABLED=true` and `TRACING_API_KEY`.
The current tracing adapter uses LangSmith. Tracing hooks are included from the beginning:
PDF extraction, ingestion, embeddings, LangGraph retrieval/generation, and chat calls.
Traces contain book text, questions, answers, and conversation history, so tracing defaults to off
until you explicitly enable it. The configured model endpoint receives text
used for embeddings and answers regardless of tracing. Do not
upload confidential books without permission. The existing `apikey` file is
not read or used. Keep credentials out of source control.

If your LangSmith workspace specifies a regional API URL, set
`TRACING_ENDPOINT` (or `LANGSMITH_ENDPOINT`) to that URL. For example, an AWS
workspace may provide `https://aws.api.smith.langchain.com`. The API key must
belong to the selected workspace/region. An HTTP 403 can also indicate a key,
workspace, or permissions problem; changing the endpoint is not a guarantee.
When both optional agent settings are supplied, traces use that agent address
instead of `TRACING_PROJECT`; otherwise they use the configured project.
Restart the API after changing `.env`. Tracing errors may be reported
asynchronously even when the question request succeeds.

Model provider failures return HTTP 502. When available, the error also shows
the provider's HTTP status (for example, 429 for rate limiting), without
exposing the provider's raw error message.

In two terminals, from the project root:

```bash
uv run uvicorn bookmate.api:app --host 127.0.0.1 --port 8000
```

```bash
uv run streamlit run streamlit_app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501, upload a PDF, click **Index book**, and ask a
question. API docs: http://127.0.0.1:8000/docs.

### Spoiler-free mode

To use spoiler-free mode, upload the PDF with **Index with chapter metadata**
selected. This creates a separate index and embeds the book again; existing
indexes and IDs are unchanged. Chapter-aware indexing currently requires a
PDF outline with consecutively numbered chapter entries and matching
`Chapter N` headings and titles on the destination pages. Unsupported or
ambiguous outlines are rejected rather than searched without a limit.

Enable **Spoiler-free mode**, inspect the detected PDF page numbers, confirm
that every chapter start and the total chapter count are correct, and select
the last chapter you have completed. Titles are not displayed. Detection
cannot establish that an outline is complete, so this verification matters.
The loader splits text at chapter headings before embedding, including when
two chapters start on the same PDF page. Front matter and outlined material
after the last chapter are excluded from spoiler-free searches; if a later
outline entry marks back matter, its entire starting page is excluded.

In this mode, both Qdrant and BM25 search only chapters 1 through the selected
chapter, before ranking. The full-book overview is not used for classification;
the API returns `null` for `classification`. Query rewriting, expansion and
conversation history are disabled so that previous unrestricted answers cannot
enter the request. Changing mode, confirmation, or progress clears the UI chat.
Normal mode retains the existing behavior.

This reduces spoiler risk but **cannot guarantee spoiler-free answers**:
chapter detection can be wrong or incomplete, a question may contain spoilers,
and a generative model may use knowledge not present in the retrieved text.
Indexing still sends the entire book to the configured model provider and,
when enabled, indexing traces can contain the entire book; do not inspect those
traces if you want to avoid spoilers.

## Workflow

1. The PDF loader extracts text with original, one-based PDF page numbers.
2. The text splitter splits each page into overlapping chunks.
3. The embedding provider embeds chunks; the book store persists them per upload.
4. The analysis model creates a book overview in batches and stores it with
   the index. The overview is used for classification, not as answer evidence.
5. If conversation history is provided, the chat model rewrites the latest
   question into a standalone search question. Without history, this step
   does not call the model.
6. The analysis model classifies the standalone question against the overview.
   Clearly off-topic questions receive a book-scope response; unclear questions
   receive a request for clarification. Only book-related questions proceed.
7. The chat model generates three complementary search queries: a paraphrase,
   keywords or synonyms, and a related event or context.
8. The standalone question (or original question without history) and each alternative are embedded and searched using
   both semantic similarity and BM25 keyword matching in the selected book.
   The four rankings are fused and deduplicated by chunk ID.
9. The chat model reranks the combined candidates against the standalone question
   when there are more than `RETRIEVAL_K` passages.
10. The chat model answers exclusively from the selected passages, citing
   `[Page N]`; the UI displays the answer and retrieved passages.

The overview covers the extracted chunks in batches. Summarization requires
multiple chat requests for longer books; indexing can therefore be slow or hit
provider rate limits. Older indexed books without an overview generate and
save one on their first query, without re-uploading or re-embedding. Existing
overviews are reused even if the analysis model changes. If summarization or
classification fails or returns invalid output, the API reports an error.

The classifier returns `book_related`, `off_topic`, or `unclear`. An overview
is incomplete, and the classifier can wrongly reject a relevant question or
allow an unrelated one; its decision is not a security guarantee. A
book-related question can still lack sufficient retrieved evidence. All book
text used to create the overview and every question classified are sent to the
analysis model provider, and may appear in LangSmith traces when enabled.

Keyword indexes are built in memory from the stored chunks on first search
and cached for up to four books. Existing collections do not need re-uploading
or re-embedding. This simple local index scans a book's chunks when first
building the index and keeps them in memory; it is intended for small/local use.
The reranker sends up to `RETRIEVAL_CANDIDATES` passages and the question to the
configured chat model in an additional request. This increases latency, cost,
and text sent to the model provider. If the provider fails or returns an
invalid ranking, the app retries once with corrective feedback and then reports
an error instead of silently skipping reranking. The reranker requests only
the top `RETRIEVAL_K` distinct passage IDs; a complete ranking is also accepted.
If there are no more candidates than `RETRIEVAL_K`, reranking is unnecessary
and no additional model call is made.

Query expansion makes one additional chat request containing the question and
three additional embedding requests per question. Generated alternatives are
search terms, not evidence: the model is instructed not to guess answers or add
facts, and the final answer still uses the original question and book passages.
Expansion can nevertheless introduce misleading terms or miss relevant text.
Invalid expansion responses and provider errors are reported rather than
silently falling back. LangSmith traces show the generated queries, each hybrid
search, and the fused candidates when tracing is enabled.

For follow-ups, the model also receives the current question and up to six
previous messages (three exchanges) to resolve references. Each message is
limited to 4,000 characters; the UI truncates longer messages in the history
it sends. The rewritten question is used for search, and the original question,
rewrite, and history are provided as context for generating the answer. History
and prior answers are not book evidence; the model is instructed to rely on
the newly retrieved passages. Rewriting can still misunderstand the question,
and grounding is not mechanically verified. Follow-ups require one additional
chat request, increasing latency and cost. The model provider and, if enabled,
LangSmith receive the conversation history.

Qdrant runs embedded, without Docker or a separate server. Run **one API
process only**, with no multiple workers: the local storage path is
exclusively locked. Books persist under `data/qdrant` across API restarts.
Keep the returned book ID to query a persisted book via the API. The UI's
selected book and messages are session-only. Indexing a book, including reusing
an existing index, clears the UI conversation. The API does not remember
history between requests; callers are responsible for keeping history tied to
the correct book and session.

### Duplicate uploads

The app fingerprints the PDF bytes together with the embedding endpoint,
embedding model, and chunking settings. It saves the fingerprint and book
metadata in `book_index.sqlite3` inside `VECTOR_STORE_PATH`, alongside Qdrant.
Uploading identical bytes with the same settings reuses the existing book ID
and collection without generating embeddings again, even after a restart.
The response retains the original upload's filename because that is the
filename stored with the indexed passages.

Different PDF bytes (even if the text looks identical), embedding endpoint or
model, or chunking settings create a separate book. A renamed file with the
same bytes is reused. Books indexed before this feature have no fingerprint:
their collections and IDs remain usable, but the first re-upload is indexed
again. Back up the SQLite index together with Qdrant data. Removing the index
loses the ability to identify prior uploads, but does not delete collections.

## Integration boundaries

- `rag.py`: book-scoped RAG workflow; depends on `EmbeddingProvider`,
  `ChatProvider`, and `BookStore`, not concrete model or database SDK clients.
- `providers.py`: model contracts, current API-compatible adapters, and
  translation of SDK errors into `ModelProviderError`.
- `storage.py`: book-store contract and current Qdrant implementation.
- `search.py`: book-scoped keyword/semantic fusion and model-based reranking.
- `documents.py`: PDF extraction library integration.
- `tracing.py`: tracing library integration behind the generic `trace` hook.
- `factory.py`: composition root that selects and wires the integrations.
- `api.py` and `streamlit_app.py`: HTTP and UI layers without model-provider
  or database SDK imports.

Libraries remain explicit inside their integration modules; generic naming
does not imply that every database, tracing backend, or model API is already
implemented. Swapping the store or a native model API requires an adapter
implementing the appropriate contract and wiring it in the factory.

## API

```bash
curl -F 'file=@/path/to/book.pdf' http://127.0.0.1:8000/books/upload
curl -F 'file=@/path/to/book.pdf' -F 'chapter_aware=true' http://127.0.0.1:8000/books/upload
curl -H 'Content-Type: application/json' \
  -d '{"book_id":"UUID_FROM_UPLOAD","question":"What is the main idea?"}' \
  http://127.0.0.1:8000/query
curl -H 'Content-Type: application/json' \
  -d '{"book_id":"CHAPTER_AWARE_BOOK_ID","question":"What happened?","chapter_limit":1}' \
  http://127.0.0.1:8000/query
curl -H 'Content-Type: application/json' \
  -d '{"book_id":"UUID_FROM_UPLOAD","question":"Tell me more.","history":[{"role":"user","content":"What is the main idea?"},{"role":"assistant","content":"Previous answer."}]}' \
  http://127.0.0.1:8000/query
```

Upload returns `book_id`, `filename`, `page_count`, `chunk_count`, and
`already_indexed` (true when an existing book was reused), and `chapters`
(chapter numbers and starting PDF pages, or an empty array for a regular
index). Uploads return 201
for both new and reused books for compatibility.
Query returns `book_id`, `answer`, `classification`, and `sources` (page,
filename, text). Off-topic and unclear responses have no sources.
The optional `history` array accepts up to six messages with `user` or
`assistant` roles and nonblank `content` of at most 4,000 characters each.
Omitting it keeps questions independent, as in previous versions.
The optional positive `chapter_limit` enables spoiler-free search and requires
a chapter-aware book ID; history must be omitted or empty. Out-of-range
progress and books without verified chapter metadata are rejected.
Sources are **retrieved passages**, not a guarantee that every passage
supports every generated claim. The prompt asks the model to abstain when
the context lacks the answer; groundedness is not mechanically verified.

## Tests

```bash
uv sync --group dev
uv run pytest
uv run ruff check .
```

Tests use generated PDFs, deterministic local embeddings, a fake chat model,
and real local Qdrant. They require no real API keys and send no external requests.

## Deliberate limits

- Text-based PDF only, up to 20 MiB by default (`MAX_UPLOAD_BYTES`).
- No OCR, persistent conversation memory, streaming, authentication, or deletion UI yet.
- Small/local prototype: extraction, embeddings, and indexing are synchronous
  and held in memory. No background job queue or production upload hardening.
- Local use only; do not expose the unauthenticated API publicly.
