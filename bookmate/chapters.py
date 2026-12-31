import re
from dataclasses import dataclass
from itertools import pairwise

import pymupdf
from langchain_core.documents import Document

from bookmate.errors import InvalidBook


@dataclass(frozen=True)
class Chapter:
    number: int
    page: int
    offset: int


_ONES = {
    word: number
    for number, word in enumerate(
        (
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        )
    )
}
_TENS = {
    word: number
    for number, word in (
        (20, "twenty"),
        (30, "thirty"),
        (40, "forty"),
        (50, "fifty"),
        (60, "sixty"),
        (70, "seventy"),
        (80, "eighty"),
        (90, "ninety"),
    )
}


def _chapter_number(value: str) -> int | None:
    value = value.casefold()
    if value.isdecimal():
        return int(value)
    if value in _ONES:
        return _ONES[value]
    parts = value.split("-")
    if parts[0] in _TENS and len(parts) <= 2:
        if len(parts) == 1:
            return _TENS[parts[0]]
        if parts[1] in _ONES and 0 < _ONES[parts[1]] < 10:
            return _TENS[parts[0]] + _ONES[parts[1]]
    if re.fullmatch(r"[ivxlcdm]+", value):
        values = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
        total = 0
        previous = 0
        for character in reversed(value):
            number = values[character]
            total += -number if number < previous else number
            previous = max(previous, number)
        return total
    return None


def _normalized(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalnum())


def split_by_chapter(
    content: bytes, documents: list[Document], page_count: int
) -> tuple[list[Document], list[Chapter]]:
    with pymupdf.open(stream=content, filetype="pdf") as pdf:
        outline = pdf.get_toc()
    numbered = []
    for index, (_, title, page) in enumerate(outline):
        match = re.match(r"^\s*(?:chapter\s+)?(\d+)(?:[\s.:-]+)(.+?)\s*$", title, re.IGNORECASE)
        if match:
            numbered.append((index, int(match.group(1)), match.group(2), page))
    if not numbered or [entry[1] for entry in numbered] != list(range(1, len(numbered) + 1)):
        raise InvalidBook(
            "A consecutive numbered chapter outline is required for spoiler-free indexing."
        )
    if numbered[-1][0] - numbered[0][0] + 1 != len(numbered):
        raise InvalidBook("The chapter outline contains unsupported intervening entries.")

    pages = {document.metadata["page"]: document for document in documents}
    chapters = []
    for _, number, title, page in numbered:
        if page not in pages or not 1 <= page <= page_count:
            raise InvalidBook(f"Could not verify the start of chapter {number}.")
        text = pages[page].page_content
        normalized_title = _normalized(title)
        markers = [
            match
            for match in re.finditer(r"(?im)^[^\w\n]*chapter[ \t\r\n]+([a-z0-9-]+)", text)
            if _chapter_number(match.group(1)) == number
            and normalized_title
            and normalized_title in _normalized(text[match.end() : match.end() + 200])
        ]
        if len(markers) != 1:
            raise InvalidBook(
                f"Could not verify the heading of chapter {number} on PDF page {page}."
            )
        chapters.append(Chapter(number, page, markers[0].start()))
    if any((a.page, a.offset) >= (b.page, b.offset) for a, b in pairwise(chapters)):
        raise InvalidBook("Chapter boundaries are not in reading order.")

    end_page = page_count + 1
    for _, _, page in outline[numbered[-1][0] + 1 :]:
        if page <= chapters[-1].page:
            raise InvalidBook("Could not verify the end of the last chapter.")
        end_page = min(end_page, page)

    events: dict[int, list[tuple[int, int]]] = {}
    for chapter in chapters:
        events.setdefault(chapter.page, []).append((chapter.offset, chapter.number))
    if end_page <= page_count:
        events.setdefault(end_page, []).append((0, 0))

    split = []
    current_chapter = 0
    for document in documents:
        page = document.metadata["page"]
        if page >= end_page:
            current_chapter = 0
        start = 0
        for offset, chapter in events.get(page, []):
            if offset > start:
                split.append(
                    Document(
                        page_content=document.page_content[start:offset],
                        metadata={**document.metadata, "chapter": current_chapter},
                    )
                )
            current_chapter = chapter
            start = offset
        if start < len(document.page_content):
            split.append(
                Document(
                    page_content=document.page_content[start:],
                    metadata={**document.metadata, "chapter": current_chapter},
                )
            )
    return split, chapters
