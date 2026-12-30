from bookmate.book_index import BookIndex
from bookmate.config import Settings
from bookmate.providers import create_model_providers
from bookmate.rag import BookService
from bookmate.storage import create_book_store
from bookmate.tracing import configure_tracing


def create_service(settings: Settings) -> BookService:
    configure_tracing(settings)
    embeddings, chat, analysis = create_model_providers(settings)
    store = create_book_store(settings)
    try:
        index = BookIndex(settings.vector_store_path / "book_index.sqlite3")
        return BookService(settings, store, embeddings, chat, index, analysis)
    except Exception:
        store.close()
        raise
