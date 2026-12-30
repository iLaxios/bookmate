class InvalidBook(ValueError):
    pass


class BookNotFound(LookupError):
    pass


class EmbeddingModelMismatch(ValueError):
    pass


class ModelProviderError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class BookIndexError(RuntimeError):
    pass


class RerankingError(RuntimeError):
    pass


class QueryExpansionError(RuntimeError):
    pass


class QueryRewriteError(RuntimeError):
    pass


class BookSummaryError(RuntimeError):
    pass


class QuestionClassificationError(RuntimeError):
    pass
