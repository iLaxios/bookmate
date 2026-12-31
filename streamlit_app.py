import httpx
import streamlit as st

from bookmate.config import get_settings
from bookmate.conversation import MAX_HISTORY_MESSAGES, MAX_MESSAGE_LENGTH

st.set_page_config(page_title="Bookmate", page_icon=":books:")
st.title("Bookmate")
st.caption("Upload a PDF and ask questions about its contents.")
settings = get_settings()
base_url = settings.api_base_url.rstrip("/")


def api_request(path: str, **kwargs) -> dict | None:
    try:
        response = httpx.post(f"{base_url}{path}", timeout=1800, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except ValueError:
            detail = exc.response.text
        st.error(f"API error ({exc.response.status_code}): {detail}")
    except httpx.RequestError as exc:
        st.error(f"Could not reach the API: {exc}")
    return None


with st.sidebar:
    st.header("Your book")
    uploaded = st.file_uploader("Upload a text-based PDF", type=["pdf"])
    chapter_index = st.checkbox("Index with chapter metadata")
    if st.button("Index book", disabled=uploaded is None) and uploaded is not None:
        with st.spinner("Extracting text and indexing the book..."):
            upload_options = {"data": {"chapter_aware": "true"}} if chapter_index else {}
            result = api_request(
                "/books/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                **upload_options,
            )
        if result is not None:
            st.session_state.book = result
            st.session_state.messages = []
            if result["already_indexed"]:
                st.success(f"Already indexed: {result['filename']}. Reusing the existing book.")
            else:
                st.success(f"Indexed {result['page_count']} pages, {result['chunk_count']} chunks.")
    if "book" in st.session_state:
        st.write(st.session_state.book["filename"])
        st.caption(f"Book ID: {st.session_state.book['book_id']}")
        chapters = st.session_state.book.get("chapters", [])
        spoiler_mode = st.checkbox("Spoiler-free mode", disabled=not chapters)
        chapter_limit = None
        confirmed = False
        if spoiler_mode:
            st.caption(
                "Verify every chapter start and check that no chapters are missing; "
                "titles are hidden."
            )
            with st.expander("Detected chapter boundaries"):
                for chapter in chapters:
                    st.write(f"Chapter {chapter['number']}: PDF page {chapter['page']}")
            confirmed = st.checkbox(
                "I verified the chapter boundaries",
                key=f"chapters_confirmed_{st.session_state.book['book_id']}",
            )
            chapter_limit = st.selectbox(
                "Last chapter completed",
                [chapter["number"] for chapter in chapters],
                index=None,
                placeholder="Select a chapter",
            )
            st.caption("Questions are independent in spoiler-free mode.")
        scope = (st.session_state.book["book_id"], spoiler_mode, chapter_limit, confirmed)
        previous_scope = st.session_state.get("conversation_scope")
        if (previous_scope is not None and previous_scope != scope) or (
            previous_scope is None and spoiler_mode
        ):
            st.session_state.messages = []
            st.session_state.conversation_scope = scope
        if not chapters:
            st.caption("Re-upload with chapter metadata to enable spoiler-free mode.")
    else:
        spoiler_mode = False
        chapter_limit = None
        confirmed = False
    st.caption("PDFs up to 20 MiB by default. Scanned PDFs and OCR are not supported yet.")
    st.caption("Follow-ups use the last three exchanges from this session.")


def show_sources(sources: list[dict]) -> None:
    with st.expander("Retrieved passages"):
        for source in sources:
            st.markdown(f"**{source['filename']} - page {source['page']}**")
            st.text(source["text"])


for message in st.session_state.get("messages", []):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

question = st.chat_input(
    "Ask a question about your book",
    disabled="book" not in st.session_state
    or (spoiler_mode and (not confirmed or chapter_limit is None)),
)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the book..."):
            history = (
                []
                if spoiler_mode
                else [
                    {
                        "role": message["role"],
                        "content": message["content"].strip()[:MAX_MESSAGE_LENGTH],
                    }
                    for message in st.session_state.messages[-MAX_HISTORY_MESSAGES:]
                ]
            )
            result = api_request(
                "/query",
                json={
                    "book_id": st.session_state.book["book_id"],
                    "question": question,
                    "history": history,
                    **({"chapter_limit": chapter_limit} if spoiler_mode else {}),
                },
            )
        if result is not None:
            st.markdown(result["answer"])
            if result["sources"]:
                show_sources(result["sources"])
            st.session_state.messages.extend(
                [
                    {"role": "user", "content": question},
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    },
                ]
            )
