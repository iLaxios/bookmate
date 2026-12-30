class InvalidBook(ValueError):
    pass


class BookNotFound(LookupError):
    pass


class EmbeddingModelMismatch(ValueError):
    pass


class ModelProviderError(RuntimeError):
    pass


class BookIndexError(RuntimeError):
    pass


class RerankingError(RuntimeError):
    pass


class QueryExpansionError(RuntimeError):
    pass


class QueryRewriteError(RuntimeError):
    pass
