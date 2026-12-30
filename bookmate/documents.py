import pymupdf
from langchain_core.documents import Document

from bookmate.errors import InvalidBook


def load_pdf(content: bytes, filename: str, max_upload_bytes: int) -> tuple[list[Document], int]:
    if not content:
        raise InvalidBook("The uploaded PDF is empty.")
    if len(content) > max_upload_bytes:
        raise InvalidBook("The PDF exceeds the configured upload limit.")
    try:
        pdf = pymupdf.open(stream=content, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as exc:
        raise InvalidBook("The file could not be opened as a PDF.") from exc
    with pdf:
        if pdf.needs_pass:
            raise InvalidBook("Password-protected PDFs are not supported.")
        documents = []
        page_count = len(pdf)
        for index, page in enumerate(pdf):
            text = page.get_text().strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={"page": index + 1, "filename": filename},
                    )
                )
    if not documents:
        raise InvalidBook("No text found. Scanned PDFs require OCR, which is not supported yet.")
    return documents, page_count
