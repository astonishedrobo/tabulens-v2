from __future__ import annotations

import base64
import hashlib
import io
import os
from pathlib import Path
import threading
from typing import Any

from .page_selection import PageSelection, PageSelectionError


class ExtractionError(RuntimeError):
    """A user-facing table extraction failure."""


class TableExtractionService:
    """Runs one isolated table-extraction job and serializes UI artifacts."""

    def __init__(self, jobs_root: str | Path | None = None) -> None:
        configured = jobs_root or os.getenv("TABULENS_JOBS_ROOT", "/tmp/tabulens_jobs")
        self.jobs_root = Path(configured)
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._detector = None
        self._tokenizer = None
        self._ocr_model = None
        self._inference_lock = threading.Lock()

    def extract(
        self,
        pdf_bytes: bytes,
        filename: str,
        selection: PageSelection,
    ) -> dict[str, Any]:
        if not pdf_bytes.startswith(b"%PDF"):
            raise ExtractionError("The uploaded file is not a valid PDF.")
        if len(pdf_bytes) > 200 * 1024 * 1024:
            raise ExtractionError("The PDF exceeds the 200 MB upload limit.")

        job_hash = hashlib.sha256(
            pdf_bytes + repr(selection).encode("utf-8")
        ).hexdigest()[:16]
        job_dir = self.jobs_root / job_hash
        output_dir = job_dir / "output"
        job_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = job_dir / "source.pdf"
        pdf_path.write_bytes(pdf_bytes)

        try:
            import fitz
            from .pipeline import SmartTableOCRPipeline, build_default_config
        except ImportError as exc:
            missing = f" Missing module: {exc.name}." if exc.name else ""
            raise ExtractionError(
                f"OCR dependency import failed: {exc}.{missing} "
                "Restart the Python process after installing requirements.txt."
            ) from exc

        try:
            with fitz.open(pdf_path) as document:
                total_pages = len(document)
            selected_pages = selection.resolve(total_pages)

            with self._inference_lock:
                config = build_default_config(str(pdf_path), str(output_dir))
                config.page_numbers = selected_pages
                config.mode = "tables"
                pipeline = SmartTableOCRPipeline(config)
                pipeline.detector = self._detector
                pipeline.tokenizer = self._tokenizer
                pipeline.ocr_model = self._ocr_model
                result = pipeline.run()
                self._detector = pipeline.detector
                self._tokenizer = pipeline.tokenizer
                self._ocr_model = pipeline.ocr_model
            return self._serialize_result(result, filename, total_pages, selected_pages)
        except PageSelectionError:
            raise
        except Exception as exc:
            raise ExtractionError(str(exc)) from exc

    def _serialize_result(
        self,
        result: dict[str, Any],
        filename: str,
        total_pages: int,
        selected_pages: list[int],
    ) -> dict[str, Any]:
        tables = []
        for artifact in result["tables"]:
            csv_path = Path(artifact["csv_path"])
            csv_text = csv_path.read_text(encoding="utf-8")
            try:
                import pandas as pd

                frame = pd.read_csv(io.StringIO(csv_text), dtype=str).fillna("")
                rows = frame.to_dict(orient="records")
            except Exception:
                rows = []

            tables.append({
                "id": artifact["table_id"],
                "name": csv_path.name,
                "pages": artifact["pages"],
                "caption": artifact["caption"],
                "parts_merged": artifact["parts_merged"],
                "columns": artifact["columns"],
                "rows": rows,
                "csv": csv_text,
            })

        pages = []
        for page in result["rendered_pages"]:
            page_number = page["page_num"]
            preview = _preview_data_url(Path(page["image_path"]))
            table_ids = [
                table["id"] for table in tables if page_number in table["pages"]
            ]
            pages.append({
                "page_number": page_number,
                "image": preview,
                "table_ids": table_ids,
            })

        return {
            "filename": Path(filename).name,
            "total_pages": total_pages,
            "selected_pages": selected_pages,
            "pages": pages,
            "tables": tables,
        }


def _preview_data_url(path: Path) -> str:
    from PIL import Image

    with Image.open(path).convert("RGB") as image:
        image.thumbnail((1200, 1600))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=84, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
