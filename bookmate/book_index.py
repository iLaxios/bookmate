import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from bookmate.chapters import Chapter


@dataclass(frozen=True)
class IndexedBook:
    fingerprint: str
    book_id: str
    filename: str
    page_count: int
    chunk_count: int
    status: str


class BookIndex:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS books (
                    fingerprint TEXT PRIMARY KEY,
                    book_id TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'ready'))
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS book_summaries (
                    book_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS book_chapters (
                    book_id TEXT NOT NULL,
                    number INTEGER NOT NULL,
                    page INTEGER NOT NULL,
                    offset INTEGER NOT NULL,
                    PRIMARY KEY (book_id, number)
                )
                """
            )

    def get_chapters(self, book_id: str) -> list[Chapter]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT number, page, offset FROM book_chapters WHERE book_id = ? ORDER BY number",
                (book_id,),
            ).fetchall()
        return [Chapter(*row) for row in rows]

    def save_chapters(self, book_id: str, chapters: list[Chapter]) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany(
                "INSERT INTO book_chapters (book_id, number, page, offset) VALUES (?, ?, ?, ?)",
                [(book_id, chapter.number, chapter.page, chapter.offset) for chapter in chapters],
            )

    def remove_chapters(self, book_id: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM book_chapters WHERE book_id = ?", (book_id,))

    def get_summary(self, book_id: str) -> str | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT summary FROM book_summaries WHERE book_id = ?", (book_id,)
            ).fetchone()
        return row[0] if row else None

    def save_summary(self, book_id: str, summary: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO book_summaries (book_id, summary) VALUES (?, ?)",
                (book_id, summary),
            )

    def remove_summary(self, book_id: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM book_summaries WHERE book_id = ?", (book_id,))

    def find(self, fingerprint: str) -> IndexedBook | None:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT fingerprint, book_id, filename, page_count, chunk_count, status "
                "FROM books WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
        return IndexedBook(*row) if row else None

    def pending(self) -> list[IndexedBook]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT fingerprint, book_id, filename, page_count, chunk_count, status "
                "FROM books WHERE status = 'pending'"
            ).fetchall()
        return [IndexedBook(*row) for row in rows]

    def add_pending(self, book: IndexedBook) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT INTO books VALUES (?, ?, ?, ?, ?, 'pending')",
                (book.fingerprint, book.book_id, book.filename, book.page_count, book.chunk_count),
            )

    def mark_ready(self, fingerprint: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            cursor = db.execute(
                "UPDATE books SET status = 'ready' WHERE fingerprint = ? AND status = 'pending'",
                (fingerprint,),
            )
            if cursor.rowcount != 1:
                raise RuntimeError("The pending book index entry is missing.")

    def remove(self, fingerprint: str) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM books WHERE fingerprint = ?", (fingerprint,))
