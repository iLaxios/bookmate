# Bookmate

A RAG-powered chatbot for asking questions about PDF books.

## Features

- Upload a text-based PDF and ask questions with page references.
- Retrieve relevant passages using hybrid search and reranking.
- Ask follow-up questions and filter off-topic questions in normal mode.
- Enable spoiler-free mode to search only chapters you have completed.
- Trace the workflow with LangSmith (optional).

Spoiler-free mode requires a PDF with a supported chapter outline and verified
chapter boundaries. It reduces spoiler risk but cannot guarantee spoiler-free answers.

## System Architecture

```text
PDF -> PyMuPDF -> chunks and embeddings -> Qdrant

Question -> Streamlit -> FastAPI -> LangGraph -> hybrid search (Qdrant + BM25)
                                                    -> reranking -> LLM -> answer
```

LangSmith optionally traces the indexing and question-answering workflows.

## Framework and Stack

- **Language:** Python
- **API and UI:** FastAPI and Streamlit
- **RAG and orchestration:** LangChain and LangGraph
- **PDF processing:** PyMuPDF
- **Search and storage:** Qdrant and BM25
- **Tracing:** LangSmith

## How to Setup

Requirements: Python 3.11-3.14, [uv](https://docs.astral.sh/uv/), and an
OpenRouter API key. A LangSmith API key is optional.

1. Install dependencies:

   ```bash
   uv sync
   ```

2. Create a `.env` file in the project root:

   ```dotenv
   MODEL_API_KEY=your_openrouter_api_key

   # Optional LangSmith tracing:
   # TRACING_ENABLED=true
   # TRACING_API_KEY=your_langsmith_api_key
   ```

   The default model endpoint is OpenRouter. You can also configure
   `MODEL_BASE_URL`, `CHAT_MODEL`, `ANALYSIS_MODEL`, and `EMBEDDING_MODEL`
   for another compatible endpoint and its models. Model usage may incur costs.

3. Start the API and UI in separate terminals:

   ```bash
   uv run uvicorn bookmate.api:app --host 127.0.0.1 --port 8000
   ```

   ```bash
   uv run streamlit run streamlit_app.py --server.address 127.0.0.1
   ```

4. Open [localhost:8501](http://127.0.0.1:8501), upload a PDF, and click
   **Index book**. For spoiler-free mode, select **Index with chapter metadata**,
   verify the detected boundaries, and select your last completed chapter.

Run one API process at a time; the embedded Qdrant database uses an exclusive
lock. Book text is sent to the configured model provider and, if enabled,
LangSmith.

## What I Learnt

- Building a RAG pipeline.
- Combining semantic and keyword search with hybrid search and reranking.
- Applying metadata filtering to control retrieval.
- Handling off-topic questions as a guardrail.
- Using multi-query expansion.
- Rewriting queries.
- Orchestrating and tracing an LLM workflow.
- Supporting follow-ups with conversation history.
- Grounding answers in retrieved passages with page citations.

## A Glimpse of Bookmate

The screenshots below may contain book spoilers.

**Asking questions**

![Bookmate answers questions with page references](docs/images/bookmate-questions.png)

**Follow-ups and off-topic handling**

![Bookmate handles follow-up and off-topic questions](docs/images/bookmate-follow-up.png)

**Spoiler-free mode**

![Bookmate's spoiler-free mode](docs/images/bookmate-spoiler-free.png)
