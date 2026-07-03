from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


class PageSelectionError(ValueError):
    """Raised when a page selection cannot be parsed or validated."""


@dataclass(frozen=True)
class PageSelection:
    mode: str = "all"
    start: int | None = None
    end: int | None = None
    pages: tuple[int, ...] = ()

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> "PageSelection":
        payload = payload or {}
        mode = str(payload.get("mode", "all")).strip().lower()

        if mode == "all":
            return cls()

        if mode == "range":
            try:
                start = int(payload.get("start"))
                end = int(payload.get("end"))
            except (TypeError, ValueError) as exc:
                raise PageSelectionError("Start and end pages must be whole numbers.") from exc
            if start < 1 or end < 1:
                raise PageSelectionError("Page numbers start at 1.")
            if start > end:
                raise PageSelectionError("The start page cannot be after the end page.")
            return cls(mode="range", start=start, end=end)

        if mode == "pages":
            pages = _parse_page_expression(str(payload.get("pages", "")))
            return cls(mode="pages", pages=tuple(pages))

        raise PageSelectionError(f"Unsupported page selection mode: {mode}")

    def resolve(self, total_pages: int) -> list[int]:
        if total_pages < 1:
            raise PageSelectionError("The PDF does not contain any pages.")

        if self.mode == "all":
            selected = list(range(1, total_pages + 1))
        elif self.mode == "range":
            selected = list(range(self.start or 1, (self.end or 0) + 1))
        else:
            selected = list(self.pages)

        invalid = [page for page in selected if page > total_pages]
        if invalid:
            raise PageSelectionError(
                f"Selected page(s) {invalid} exceed the PDF's {total_pages} pages."
            )
        return selected


def _parse_page_expression(expression: str) -> list[int]:
    expression = expression.strip()
    if not expression:
        raise PageSelectionError("Enter at least one page number.")

    pages: set[int] = set()
    for token in expression.split(","):
        token = token.strip()
        if re.fullmatch(r"\d+", token):
            pages.add(int(token))
            continue

        match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", token)
        if not match:
            raise PageSelectionError(
                f"Invalid page token '{token}'. Use values such as 1,3,5-8."
            )
        start, end = map(int, match.groups())
        if start > end:
            raise PageSelectionError(f"Invalid descending range '{token}'.")
        pages.update(range(start, end + 1))

    if not pages or min(pages) < 1:
        raise PageSelectionError("Page numbers start at 1.")
    return sorted(pages)
