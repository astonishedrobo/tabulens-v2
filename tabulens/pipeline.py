# ============================================================
# Tabulens table OCR pipeline
#
# Modes:
#   mode="tables" -> YOLO table detection -> keep table pages -> smart batches -> OCR -> merge tables
#
# YOLO fix:
#   Uses plain ultralytics, NOT ultralyticsplus.
#
# Output: configured job directory containing rendered pages, detections,
# OCR batches, and postprocessed tables.
# ============================================================

# Install dependencies from requirements.txt before running this module.

# Interactive Python processes can retain an older Ultralytics import after a
# package replacement. Remove cached modules before importing YOLO below.
import importlib
import sys

for module_name in list(sys.modules):
    if module_name == "ultralytics" or module_name.startswith("ultralytics."):
        del sys.modules[module_name]
importlib.invalidate_caches()

# -------------------------
# PIL compatibility patch
# Important: do NOT manually import torchvision here.
# -------------------------
from typing import Any
import PIL
import PIL._typing as pil_typing

if not hasattr(pil_typing, "_Ink"):
    pil_typing._Ink = Any

from PIL import Image, ImageDraw, ImageFont

# -------------------------
# Imports
# -------------------------
import os
import re
import gc
import io
import json
from io import StringIO
from pathlib import Path
from dataclasses import dataclass, field
from contextlib import redirect_stdout

import fitz
import torch
import pandas as pd



def display(value):
    """Notebook-compatible output without requiring IPython at runtime."""
    print(value)


# ============================================================
# Configs
# ============================================================

@dataclass
class DetectorConfig:
    enabled: bool = True

    # Preferred: local best.pt path.
    model_path: str = "best.pt"

    # Optional fallback: download best.pt from HF if local path is missing.
    hf_repo_id: str | None = None
    hf_filename: str = "best.pt"

    conf: float = 0.25
    iou: float = 0.45
    max_det: int = 1000
    imgsz: int = 1024
    device: str = "cuda"


@dataclass
class OCRConfig:
    # "local" uses transformers infer_multi(); "vllm" uses the forwarded API.
    backend: str = "local"
    model_id: str = "baidu/Unlimited-OCR"
    base_url: str | None = None
    api_key: str | None = None
    timeout_seconds: float = 900
    prompt: str = "<image>Multi page parsing."
    image_size: int = 1024
    max_length: int = 32768
    no_repeat_ngram_size: int = 35
    ngram_window: int = 1024
    temperature: float = 0.0
    dtype: object = torch.bfloat16


@dataclass
class PipelineConfig:
    pdf_path: str = "input.pdf"
    output_root: str = "smart_table_ocr_output"

    # The application intentionally exposes table extraction only.
    mode: str = "tables"

    # "page" = send full table-containing pages to Unlimited-OCR.
    # "crop" = send cropped table regions. Faster, but worse for continuation.
    table_input_mode: str = "page"

    dpi: int = 200
    max_pages: int | None = None
    # Explicit 1-based PDF pages. None means all pages.
    page_numbers: list[int] | None = None

    max_pages_per_ocr_batch: int = 12
    allow_batch_overflow_for_continuation: bool = True

    bottom_threshold: float = 0.70
    top_threshold: float = 0.36
    x_overlap_threshold: float = 0.80
    width_similarity_threshold: float = 0.85

    crop_margin_px: int = 40

    detector: DetectorConfig = field(default_factory=DetectorConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)


# ============================================================
# Utility functions
# ============================================================

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def bbox_width(b):
    return b[2] - b[0]


def bbox_height(b):
    return b[3] - b[1]


def x_overlap_ratio(a, b):
    if a is None or b is None:
        return 0.0
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    denom = max(1, min(bbox_width(a), bbox_width(b)))
    return inter / denom


def width_similarity(a, b):
    if a is None or b is None:
        return 0.0
    wa, wb = bbox_width(a), bbox_width(b)
    return min(wa, wb) / max(wa, wb)


def parse_bbox_string(s):
    nums = [int(x.strip()) for x in s.split(",")]
    return tuple(nums) if len(nums) == 4 else None


def strip_tags(text):
    text = re.sub(r"<\|det\|>[^<]*<\|/det\|>", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# Main class
# ============================================================

class SmartTableOCRPipeline:
    HTML_TABLE_RE = re.compile(r"<table[\s\S]*?</table>", re.IGNORECASE)
    DET_TABLE_RE = re.compile(
        r"<\|det\|>table\s*\[([0-9,\s]+)\]<\|/det\|>\s*(<table[\s\S]*?</table>)",
        re.IGNORECASE,
    )
    PAGE_SPLIT_RE = re.compile(r"(?=<PAGE>)")

    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self.output_root = Path(config.output_root)
        self.pages_dir = self.output_root / "rendered_pages"
        self.det_dir = self.output_root / "detections"
        self.ocr_dir = self.output_root / "ocr_batches"
        self.post_dir = self.output_root / "postprocessed_tables"

        for d in [self.output_root, self.pages_dir, self.det_dir, self.ocr_dir, self.post_dir]:
            ensure_dir(d)

        self.page_infos = []
        self.detector = None
        self.tokenizer = None
        self.ocr_model = None

    # --------------------------------------------------------
    # Stage 1: PDF rendering
    # --------------------------------------------------------
    def render_pdf(self):
        pdf_path = self.cfg.pdf_path

        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        doc = fitz.open(pdf_path)
        total_pages = len(doc)

        if self.cfg.page_numbers is None:
            selected_pages = list(range(1, total_pages + 1))
        else:
            selected_pages = sorted(set(self.cfg.page_numbers))
            invalid = [p for p in selected_pages if p < 1 or p > total_pages]
            if invalid:
                doc.close()
                raise ValueError(
                    f"Page selection contains pages outside 1-{total_pages}: {invalid}"
                )

        if self.cfg.max_pages is not None:
            selected_pages = selected_pages[: self.cfg.max_pages]

        if not selected_pages:
            doc.close()
            raise ValueError("Page selection is empty.")

        mat = fitz.Matrix(self.cfg.dpi / 72, self.cfg.dpi / 72)
        self.page_infos = []

        for page_num in selected_pages:
            page = doc[page_num - 1]
            out_path = self.pages_dir / f"page_{page_num:04d}.png"

            pix = page.get_pixmap(matrix=mat, alpha=False)
            pix.save(str(out_path))

            with Image.open(out_path) as im:
                w, h = im.size

            self.page_infos.append({
                "page_num": page_num,
                "image_path": str(out_path),
                "width": w,
                "height": h,
                "tables": [],
            })

        doc.close()

        print(f"PDF pages found: {total_pages}")
        print(f"Pages rendered: {len(self.page_infos)} ({selected_pages})")
        print("Rendered pages dir:", self.pages_dir)

    # --------------------------------------------------------
    # Stage 2: YOLO table detection
    # --------------------------------------------------------
    def load_detector(self):
        if not self.cfg.detector.enabled:
            return

        import ultralytics
        import ultralytics.nn.modules as yolo_modules
        from ultralytics import YOLO

        # Old YOLOv8 releases exposed nn.modules as one file. Checkpoints made
        # by newer releases reference submodules such as nn.modules.conv.
        if not hasattr(yolo_modules, "__path__"):
            raise RuntimeError(
                "Python is still using an old in-memory Ultralytics package "
                f"({ultralytics.__version__} from {ultralytics.__file__}). "
                "Use Runtime > Restart session, then run this cell once."
            )

        print("Ultralytics:", ultralytics.__version__)

        model_path = self.cfg.detector.model_path

        if not os.path.exists(model_path):
            if self.cfg.detector.hf_repo_id:
                from huggingface_hub import hf_hub_download

                print("\nLocal best.pt not found. Downloading from HF:")
                print("repo:", self.cfg.detector.hf_repo_id)
                print("file:", self.cfg.detector.hf_filename)

                model_path = hf_hub_download(
                    repo_id=self.cfg.detector.hf_repo_id,
                    filename=self.cfg.detector.hf_filename,
                )
            else:
                raise FileNotFoundError(
                    f"YOLO model not found: {model_path}\n"
                    "Provide best.pt or set detector.hf_repo_id."
                )

        print("\nLoading YOLO detector from:", model_path)

        # For trusted local checkpoints only.
        # Handles PyTorch weights_only behavior for older YOLO checkpoints.
        original_torch_load = torch.load

        def patched_torch_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original_torch_load(*args, **kwargs)

        torch.load = patched_torch_load

        try:
            self.detector = YOLO(model_path)
        finally:
            torch.load = original_torch_load

        print("YOLO detector loaded.")

    def detect_tables(self):
        if self.cfg.mode != "tables":
            print("\nSkipping table detection because mode='full'.")
            return

        self.load_detector()

        if self.detector is None:
            raise RuntimeError("Detector is not loaded.")

        print("\nRunning table detection...")

        all_rows = []

        for info in self.page_infos:
            img_path = info["image_path"]

            device = 0 if self.cfg.detector.device == "cuda" and torch.cuda.is_available() else "cpu"

            results = self.detector.predict(
                source=img_path,
                imgsz=self.cfg.detector.imgsz,
                conf=self.cfg.detector.conf,
                iou=self.cfg.detector.iou,
                max_det=self.cfg.detector.max_det,
                device=device,
                verbose=False,
                save=False,
            )

            r = results[0]
            boxes = getattr(r, "boxes", None)

            dets = []

            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
                clss = boxes.cls.detach().cpu().numpy().astype(int)

                names = getattr(r, "names", None)
                if names is None:
                    names = getattr(self.detector, "names", {})

                for box, conf, cls_id in zip(xyxy, confs, clss):
                    x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                    label = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(cls_id)

                    det = {
                        "bbox": [x1, y1, x2, y2],
                        "conf": float(conf),
                        "class_id": int(cls_id),
                        "label": label,
                    }

                    dets.append(det)

                    all_rows.append({
                        "page_num": info["page_num"],
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "conf": float(conf),
                        "label": label,
                    })

            dets = sorted(dets, key=lambda d: (d["bbox"][1], d["bbox"][0]))
            info["tables"] = dets

            print(f"page {info['page_num']:04d}: {len(dets)} table(s)")

        det_csv = self.det_dir / "table_detections.csv"
        pd.DataFrame(all_rows).to_csv(det_csv, index=False)
        print("Detections saved:", det_csv)

    # --------------------------------------------------------
    # Smart batching
    # --------------------------------------------------------
    def _last_table_bbox(self, page_info):
        if not page_info["tables"]:
            return None
        return page_info["tables"][-1]["bbox"]

    def _first_table_bbox(self, page_info):
        if not page_info["tables"]:
            return None
        return page_info["tables"][0]["bbox"]

    def _continuation_candidate(self, prev_info, curr_info):
        pb = self._last_table_bbox(prev_info)
        cb = self._first_table_bbox(curr_info)

        if pb is None or cb is None:
            return False

        prev_h = prev_info["height"]
        curr_h = curr_info["height"]

        prev_ends_low = pb[3] > self.cfg.bottom_threshold * prev_h
        curr_starts_high = cb[1] < self.cfg.top_threshold * curr_h

        xo = x_overlap_ratio(pb, cb)
        ws = width_similarity(pb, cb)

        return (
            prev_ends_low
            and curr_starts_high
            and xo >= self.cfg.x_overlap_threshold
            and ws >= self.cfg.width_similarity_threshold
        )

    def _make_crop_images_for_batch(self, batch_page_infos, batch_dir):
        crop_paths = []
        meta = []

        for info in batch_page_infos:
            page_num = info["page_num"]
            image_path = info["image_path"]

            with Image.open(image_path).convert("RGB") as im:
                w, h = im.size

                for ti, table in enumerate(info["tables"], start=1):
                    x1, y1, x2, y2 = table["bbox"]
                    m = self.cfg.crop_margin_px

                    crop_box = (
                        max(0, int(x1 - m)),
                        max(0, int(y1 - m)),
                        min(w, int(x2 + m)),
                        min(h, int(y2 + m)),
                    )

                    crop = im.crop(crop_box)
                    out = batch_dir / f"page_{page_num:04d}_table_{ti:02d}.png"
                    crop.save(out)

                    crop_paths.append(str(out))
                    meta.append({
                        "crop_path": str(out),
                        "page_num": page_num,
                        "table_idx": ti,
                        "bbox": table["bbox"],
                    })

        return crop_paths, meta

    def build_batches(self):
        if self.cfg.mode == "full":
            selected = self.page_infos
        else:
            selected = [p for p in self.page_infos if len(p["tables"]) > 0]

        if not selected:
            raise RuntimeError("No pages selected for OCR. In table mode, YOLO found no tables.")

        batches = []
        current = []

        for info in selected:
            if not current:
                current = [info]
                continue

            prev = current[-1]
            consecutive = info["page_num"] == prev["page_num"] + 1
            continuation = consecutive and self._continuation_candidate(prev, info)

            under_limit = len(current) < self.cfg.max_pages_per_ocr_batch
            overflow_allowed = (
                self.cfg.allow_batch_overflow_for_continuation
                and continuation
                and len(current) == self.cfg.max_pages_per_ocr_batch
            )

            if consecutive and (under_limit or overflow_allowed):
                current.append(info)
            else:
                batches.append(current)
                current = [info]

        if current:
            batches.append(current)

        print("\nOCR batches:")
        for i, b in enumerate(batches, start=1):
            pages = [x["page_num"] for x in b]
            print(f"batch {i:03d}: pages {pages[0]}-{pages[-1]} ({len(pages)} pages/images before crop)")

        return batches

    # --------------------------------------------------------
    # Stage 3: Unlimited-OCR
    # --------------------------------------------------------
    def load_ocr_model(self):
        if self.ocr_model is not None:
            return

        backend = self.cfg.ocr.backend.strip().lower()
        if backend == "vllm":
            if not self.cfg.ocr.base_url:
                raise RuntimeError(
                    "TABULENS_OCR_BASE_URL is required when TABULENS_OCR_BACKEND=vllm."
                )
            from tabulens.ocr_client import VLLMOCRClient

            print("\nConnecting to remote Unlimited-OCR:", self.cfg.ocr.base_url)
            self.ocr_model = VLLMOCRClient(
                base_url=self.cfg.ocr.base_url,
                model=self.cfg.ocr.model_id,
                api_key=self.cfg.ocr.api_key,
                timeout_seconds=self.cfg.ocr.timeout_seconds,
            )
            health = self.ocr_model.check_health()
            print("Remote OCR ready. Models:", health["models"])
            return

        if backend != "local":
            raise RuntimeError(f"Unsupported OCR backend: {self.cfg.ocr.backend}")

        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU detected for local OCR inference.")

        print("\nGPU:", torch.cuda.get_device_name(0))
        print("Torch:", torch.__version__)
        print("CUDA:", torch.version.cuda)

        print("\nLoading Unlimited-OCR:", self.cfg.ocr.model_id)

        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.ocr.model_id,
            trust_remote_code=True,
        )

        self.ocr_model = AutoModel.from_pretrained(
            self.cfg.ocr.model_id,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=self.cfg.ocr.dtype,
        ).eval().cuda()

        torch.cuda.empty_cache()
        print("Unlimited-OCR loaded.")

    def run_ocr(self):
        self.load_ocr_model()

        batches = self.build_batches()
        batch_summaries = []

        for batch_idx, batch_infos in enumerate(batches, start=1):
            page_nums = [p["page_num"] for p in batch_infos]
            page_start, page_end = min(page_nums), max(page_nums)

            batch_dir = self.ocr_dir / f"batch_{batch_idx:03d}_pages_{page_start:04d}_{page_end:04d}"
            ensure_dir(batch_dir)
            (batch_dir / "source_pages.json").write_text(
                json.dumps(page_nums),
                encoding="utf-8",
            )

            if self.cfg.mode == "tables" and self.cfg.table_input_mode == "crop":
                image_files, crop_meta = self._make_crop_images_for_batch(batch_infos, batch_dir)
                (batch_dir / "crop_meta.json").write_text(
                    json.dumps(crop_meta, indent=2),
                    encoding="utf-8",
                )
            else:
                image_files = [p["image_path"] for p in batch_infos]

            print("\n" + "=" * 90)
            print(f"OCR batch {batch_idx}: original pages {page_start}-{page_end}")
            print("Images passed to OCR:", len(image_files))
            print("=" * 90)

            stdout_buffer = io.StringIO()

            if self.cfg.ocr.backend.strip().lower() == "vllm":
                result = self.ocr_model.infer_multi(
                    image_files=image_files,
                    prompt=self.cfg.ocr.prompt,
                    max_tokens=self.cfg.ocr.max_length,
                    temperature=self.cfg.ocr.temperature,
                )
                raw_stdout = result[0] if isinstance(result, tuple) else str(result)
            else:
                with torch.inference_mode():
                    with redirect_stdout(stdout_buffer):
                        result = self.ocr_model.infer_multi(
                            self.tokenizer,
                            prompt=self.cfg.ocr.prompt,
                            image_files=image_files,
                            output_path=str(batch_dir),
                            image_size=self.cfg.ocr.image_size,
                            max_length=self.cfg.ocr.max_length,
                            no_repeat_ngram_size=self.cfg.ocr.no_repeat_ngram_size,
                            ngram_window=self.cfg.ocr.ngram_window,
                            temperature=self.cfg.ocr.temperature,
                            save_results=True,
                        )
                raw_stdout = stdout_buffer.getvalue()

            raw_path = batch_dir / "raw_stdout_with_det_tags.txt"
            raw_path.write_text(raw_stdout, encoding="utf-8", errors="replace")

            if isinstance(result, tuple):
                text, output_tokens = result
            else:
                text, output_tokens = result, None

            text = "\n".join(map(str, text)) if isinstance(text, list) else str(text)
            result_path = batch_dir / "result_return_text.md"
            result_path.write_text(text, encoding="utf-8", errors="replace")

            print(raw_stdout[-3000:])
            print("Output tokens:", output_tokens)
            print("Saved raw OCR:", raw_path)
            print("Saved return text:", result_path)

            batch_summaries.append({
                "batch_idx": batch_idx,
                "page_start": page_start,
                "page_end": page_end,
                "num_images": len(image_files),
                "raw_path": str(raw_path),
                "result_path": str(result_path),
                "output_tokens": output_tokens,
            })

            torch.cuda.empty_cache()
            gc.collect()

        summary_path = self.output_root / "ocr_batch_summary.csv"
        pd.DataFrame(batch_summaries).to_csv(summary_path, index=False)
        print("\nOCR summary saved:", summary_path)

    # --------------------------------------------------------
    # Stage 4: Postprocess OCR tables
    # --------------------------------------------------------
    def _detect_ocr_page_number(self, page_chunk):
        m = re.search(
            r"<\|det\|>page_number\s*\[[^\]]+\]<\|/det\|>\s*(\d+)",
            page_chunk,
        )
        if m:
            return int(m.group(1))

        lines = []
        for line in page_chunk.splitlines()[:12]:
            clean = strip_tags(line).strip()
            if clean:
                lines.append(clean)

        for line in lines:
            if re.fullmatch(r"\d{1,4}", line):
                return int(line)

        return None

    def _get_nearby_caption(self, page_chunk, start_pos):
        before = page_chunk[max(0, start_pos - 1000):start_pos]
        after = page_chunk[start_pos:start_pos + 1000]
        ctx = strip_tags(before + " " + after)

        m = re.search(r"(Table\s+[A-Za-z]?\d+[^\.]{0,140})", ctx)
        if m:
            return m.group(1).strip()

        return ""

    def _make_unique_columns(self, cols):
        seen = {}
        out = []

        for c in cols:
            c = str(c).strip()
            if c not in seen:
                seen[c] = 1
                out.append(c)
            else:
                seen[c] += 1
                out.append(f"{c}_{seen[c]}")

        return out

    def _norm_col(self, c):
        c = re.sub(r"_\d+$", "", str(c))
        return re.sub(r"[^a-z0-9]+", " ", c.lower()).strip()

    def _parse_html_table(self, html):
        try:
            dfs = pd.read_html(StringIO(html))
        except Exception:
            return None

        if not dfs:
            return None

        df = dfs[0].dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [
                " ".join([str(x).strip() for x in tup if str(x) != "nan"]).strip()
                for tup in df.columns
            ]

        first = [str(x).strip() for x in df.iloc[0].tolist()]
        first_join = " ".join(first).lower()

        header_terms = [
            "rank", "district", "event", "exposure", "sensitivity",
            "adaptive capacity", "vulnerability index", "vulnerability",
            "s. no", "s no", "index",
        ]

        if sum(term in first_join for term in header_terms) >= 2:
            df.columns = first
            df = df.iloc[1:].reset_index(drop=True)

        df.columns = self._make_unique_columns(df.columns)
        df = df.apply(lambda col: col.map(lambda x: str(x).strip() if pd.notna(x) else ""))

        keep = []
        col_text = " ".join(str(c).lower() for c in df.columns)

        for _, row in df.iterrows():
            row_text = " ".join(str(x).lower().strip() for x in row.tolist())

            if row_text == col_text:
                keep.append(False)
            elif "rank district event exposure sensitivity" in row_text:
                keep.append(False)
            elif "s no district index" in row_text.replace(".", ""):
                keep.append(False)
            else:
                keep.append(True)

        return df.loc[keep].reset_index(drop=True)

    def _column_type_signature(self, df, max_rows=10):
        sig = []
        sample = df.head(max_rows)

        for c in sample.columns:
            vals = [
                str(x).strip()
                for x in sample[c].tolist()
                if str(x).strip() and str(x).strip().lower() != "nan"
            ]

            if not vals:
                sig.append("empty")
                continue

            int_count = 0
            dec_count = 0
            num_count = 0
            short_text_count = 0

            for v in vals:
                if re.fullmatch(r"-?\d+", v):
                    int_count += 1
                    num_count += 1
                elif re.fullmatch(r"-?\d+(\.\d+)?", v):
                    dec_count += 1
                    num_count += 1
                elif len(v) <= 30:
                    short_text_count += 1

            n = len(vals)

            if dec_count / n >= 0.55:
                sig.append("decimal")
            elif int_count / n >= 0.55:
                sig.append("integer")
            elif num_count / n >= 0.55:
                sig.append("number")
            elif short_text_count / n >= 0.70:
                sig.append("category")
            else:
                sig.append("text")

        return sig

    def _signature_similarity(self, a, b):
        if len(a) != len(b) or not a:
            return 0.0
        return sum(x == y for x, y in zip(a, b)) / len(a)

    def _schema_compatible(self, prev_df, curr_df):
        if len(prev_df.columns) != len(curr_df.columns):
            return False, 0.0

        prev_cols = [self._norm_col(c) for c in prev_df.columns]
        curr_cols = [self._norm_col(c) for c in curr_df.columns]

        if prev_cols == curr_cols:
            return True, 1.0

        header_overlap = len(set(prev_cols) & set(curr_cols)) / max(
            1, len(set(prev_cols) | set(curr_cols))
        )

        sig_sim = self._signature_similarity(
            self._column_type_signature(prev_df),
            self._column_type_signature(curr_df),
        )

        curr_unnamed = all(c.isdigit() or c.startswith("unnamed") for c in curr_cols)
        score = sig_sim if curr_unnamed else max(header_overlap, sig_sim)

        return score >= 0.65, score

    def _first_col_numbers(self, df):
        vals = []
        for x in df.iloc[:, 0].tolist():
            m = re.search(r"\d+", str(x))
            if m:
                vals.append(int(m.group(0)))
        return vals

    def _first_col_looks_ordinal(self, df):
        vals = self._first_col_numbers(df)
        if len(vals) < 4:
            return False

        diffs = [b - a for a, b in zip(vals[:-1], vals[1:])]
        good = sum((d == 0 or 1 <= d <= 3) for d in diffs)

        return good / max(1, len(diffs)) >= 0.70 and min(vals) <= 5

    def _numeric_continuity_bonus(self, prev_df, curr_df):
        if not self._first_col_looks_ordinal(prev_df):
            return False

        a = self._first_col_numbers(prev_df)
        b = self._first_col_numbers(curr_df)

        if not a or not b:
            return False

        return b[0] > a[-1] and (b[0] - a[-1]) <= 10

    def _current_restarts_ordinal(self, prev_df, curr_df):
        if not self._first_col_looks_ordinal(prev_df):
            return False

        vals = self._first_col_numbers(curr_df)
        return bool(vals and vals[0] == 1)

    def _x_edge_similarity(self, a, b, tol=45):
        if a is None or b is None:
            return False
        return abs(a[0] - b[0]) <= tol and abs(a[2] - b[2]) <= tol

    def _geometry_merge_score(self, prev, curr):
        pb, cb = prev["bbox"], curr["bbox"]
        if pb is None or cb is None:
            return 0, {}

        page_h = max(
            prev.get("page_h", 1000),
            curr.get("page_h", 1000),
            pb[3],
            cb[3],
            1000,
        )

        same_page = prev["page_num"] == curr["page_num"]

        next_page = (
            prev["page_num"] is not None
            and curr["page_num"] is not None
            and curr["page_num"] == prev["page_num"] + 1
        )

        xo = x_overlap_ratio(pb, cb)
        ws = width_similarity(pb, cb)
        edges = self._x_edge_similarity(pb, cb)

        prev_near_bottom = pb[3] > 0.70 * page_h
        curr_near_top = cb[1] < 0.36 * page_h

        same_page_same_band = same_page and xo > 0.80 and ws > 0.85

        cross_page_bottom_to_top = (
            next_page
            and prev_near_bottom
            and curr_near_top
            and xo > 0.80
            and ws > 0.85
        )

        score = 0

        if same_page:
            score += 2
        if next_page:
            score += 3

        if xo > 0.88:
            score += 3
        elif xo > 0.75:
            score += 2

        if ws > 0.92:
            score += 3
        elif ws > 0.85:
            score += 2

        if edges:
            score += 2

        if same_page_same_band:
            score += 3

        if cross_page_bottom_to_top:
            score += 4

        return score, {
            "same_page": same_page,
            "next_page": next_page,
            "x_overlap": round(xo, 3),
            "width_similarity": round(ws, 3),
            "x_edges_similar": edges,
            "prev_near_bottom": prev_near_bottom,
            "curr_near_top": curr_near_top,
            "same_page_same_band": same_page_same_band,
            "cross_page_bottom_to_top": cross_page_bottom_to_top,
            "geometry_score": score,
        }

    def _should_merge_ocr_tables(self, prev, curr):
        schema_ok, schema_score = self._schema_compatible(prev["df"], curr["df"])

        if not schema_ok:
            return False, {
                "reason": "schema_not_compatible",
                "schema_score": round(schema_score, 3),
            }

        geo_score, geo_details = self._geometry_merge_score(prev, curr)
        same_page = prev["page_num"] == curr["page_num"]
        numeric_bonus = self._numeric_continuity_bonus(prev["df"], curr["df"])

        if not same_page and self._current_restarts_ordinal(prev["df"], curr["df"]):
            return False, {
                "reason": "ordinal_restart_from_1",
                "schema_score": round(schema_score, 3),
                **geo_details,
            }

        score = geo_score + 3

        if schema_score > 0.85:
            score += 2
        elif schema_score > 0.65:
            score += 1

        if numeric_bonus:
            score += 2

        if prev["bbox"] is not None and curr["bbox"] is not None:
            merge = score >= 10
        else:
            merge = numeric_bonus and schema_score >= 0.75

        return merge, {
            "reason": "merge" if merge else "score_below_threshold",
            "score": score,
            "schema_score": round(schema_score, 3),
            "numeric_bonus": numeric_bonus,
            **geo_details,
        }

    def _extract_ocr_tables(self):
        raw_files = sorted(self.ocr_dir.glob("batch_*/raw_stdout_with_det_tags.txt"))

        if not raw_files:
            raw_files = sorted(self.ocr_dir.glob("batch_*/result_return_text.md"))

        if not raw_files:
            raise RuntimeError("No OCR output files found. Run run_ocr() first.")

        print("\nPostprocessing OCR tables from:")
        for p in raw_files:
            print(" -", p)

        pages = []
        for raw_file in raw_files:
            raw_text = raw_file.read_text(encoding="utf-8", errors="replace")
            page_chunks = [
                chunk for chunk in self.PAGE_SPLIT_RE.split(raw_text) if chunk.strip()
            ]
            source_pages_path = raw_file.parent / "source_pages.json"
            source_pages = (
                json.loads(source_pages_path.read_text(encoding="utf-8"))
                if source_pages_path.exists()
                else []
            )
            for index, chunk in enumerate(page_chunks):
                source_page = source_pages[index] if index < len(source_pages) else None
                pages.append((chunk, source_page))

        tables = []

        for page_idx, (page_chunk, source_page) in enumerate(pages, start=1):
            # Batch order is authoritative. OCR-detected page labels are only a fallback
            # because printed document page numbers may differ from PDF page indexes.
            page_num = source_page or self._detect_ocr_page_number(page_chunk)
            det_matches = list(self.DET_TABLE_RE.finditer(page_chunk))

            if det_matches:
                for local_idx, m in enumerate(det_matches, start=1):
                    bbox = parse_bbox_string(m.group(1))
                    html = m.group(2)
                    df = self._parse_html_table(html)

                    if df is None or df.empty:
                        continue

                    tables.append({
                        "df": df,
                        "bbox": bbox,
                        "page_num": page_num,
                        "page_idx": page_idx,
                        "local_idx": local_idx,
                        "caption": self._get_nearby_caption(page_chunk, m.start()),
                        "page_h": 1000,
                    })
            else:
                for local_idx, m in enumerate(self.HTML_TABLE_RE.finditer(page_chunk), start=1):
                    html = m.group(0)
                    df = self._parse_html_table(html)

                    if df is None or df.empty:
                        continue

                    tables.append({
                        "df": df,
                        "bbox": None,
                        "page_num": page_num,
                        "page_idx": page_idx,
                        "local_idx": local_idx,
                        "caption": self._get_nearby_caption(page_chunk, m.start()),
                        "page_h": 1000,
                    })

        return tables

    def postprocess_tables(self):
        tables = self._extract_ocr_tables()

        print("\nRaw OCR tables extracted:", len(tables))

        for i, t in enumerate(tables, start=1):
            print(
                f"{i:02d} | page={t['page_num']} | bbox={t['bbox']} | "
                f"shape={t['df'].shape} | caption={t['caption'][:90]}"
            )

        merged = []
        debug_rows = []

        for t in tables:
            if not merged:
                item = dict(t)
                item["parts"] = [t]
                item["merge_notes"] = []
                merged.append(item)
                continue

            prev = merged[-1]
            merge, details = self._should_merge_ocr_tables(prev, t)

            debug_rows.append({
                "prev_page": prev["page_num"],
                "curr_page": t["page_num"],
                "prev_bbox": prev["bbox"],
                "curr_bbox": t["bbox"],
                "prev_shape": prev["df"].shape,
                "curr_shape": t["df"].shape,
                "merge": merge,
                **details,
            })

            if merge:
                curr_df = t["df"].copy()

                if len(curr_df.columns) == len(prev["df"].columns):
                    curr_df.columns = prev["df"].columns

                prev["df"] = pd.concat([prev["df"], curr_df], ignore_index=True)
                prev["df"] = prev["df"].drop_duplicates().reset_index(drop=True)

                if (
                    prev["bbox"] is not None
                    and t["bbox"] is not None
                    and prev["page_num"] == t["page_num"]
                ):
                    a, b = prev["bbox"], t["bbox"]
                    prev["bbox"] = (
                        min(a[0], b[0]),
                        min(a[1], b[1]),
                        max(a[2], b[2]),
                        max(a[3], b[3]),
                    )

                prev["parts"].append(t)
                prev["merge_notes"].append(details)

            else:
                item = dict(t)
                item["parts"] = [t]
                item["merge_notes"] = []
                merged.append(item)

        debug_df = pd.DataFrame(debug_rows)
        debug_path = self.post_dir / "merge_debug.csv"
        debug_df.to_csv(debug_path, index=False)

        print("\nMerged table groups:", len(merged))
        print("Merge debug saved:", debug_path)
        display(debug_df)

        combined_md = []
        artifacts = []

        for i, item in enumerate(merged, start=1):
            df = item["df"].copy()

            pages_used = [p["page_num"] for p in item["parts"] if p["page_num"] is not None]

            if pages_used:
                page_label = (
                    f"{min(pages_used)}-{max(pages_used)}"
                    if min(pages_used) != max(pages_used)
                    else str(pages_used[0])
                )
            else:
                page_label = "unknown"

            caption = item.get("caption") or f"Table group {i}"
            safe_page_label = page_label.replace("-", "_").replace("unknown", "unknown")

            csv_path = self.post_dir / f"table_group_{i:02d}_pages_{safe_page_label}.csv"
            md_path = self.post_dir / f"table_group_{i:02d}_pages_{safe_page_label}.md"

            df.to_csv(csv_path, index=False)

            table_md = df.to_markdown(index=False)

            md_text = (
                f"## Table group {i}\n\n"
                f"Pages: {page_label}\n\n"
                f"Parts merged: {len(item['parts'])}\n\n"
                f"Caption/context: {caption}\n\n"
                f"{table_md}\n"
            )

            md_path.write_text(md_text, encoding="utf-8")
            combined_md.append(md_text)
            artifacts.append({
                "table_id": i,
                "pages": sorted(set(pages_used)),
                "caption": caption,
                "parts_merged": len(item["parts"]),
                "rows": len(df),
                "columns": [str(c) for c in df.columns],
                "csv_path": str(csv_path),
                "markdown_path": str(md_path),
            })

            print("\n" + "=" * 100)
            print(f"TABLE GROUP {i}")
            print("Pages:", page_label)
            print("Parts merged:", len(item["parts"]))
            print("Rows:", len(df))
            print("CSV:", csv_path)
            print("MD:", md_path)
            display(df)

        combined_path = self.post_dir / "all_merged_tables.md"
        combined_path.write_text("\n\n".join(combined_md), encoding="utf-8")

        print("\nDONE")
        print("Postprocessed output dir:", self.post_dir)
        print("Combined Markdown:", combined_path)
        return artifacts

    # --------------------------------------------------------
    # Run all
    # --------------------------------------------------------
    def run(self):
        self.render_pdf()

        if self.cfg.mode == "tables":
            self.detect_tables()

        self.run_ocr()
        artifacts = self.postprocess_tables()
        return {
            "output_root": str(self.output_root),
            "rendered_pages": [dict(page) for page in self.page_infos],
            "tables": artifacts,
        }


# ============================================================
# USER CONFIG: change this section only
# ============================================================

def build_default_config(pdf_path: str, output_root: str) -> PipelineConfig:
    """Build the table-only configuration used by the application."""
    return PipelineConfig(
        pdf_path=pdf_path,
        output_root=output_root,
        mode="tables",
        table_input_mode="page",
        dpi=200,
        max_pages_per_ocr_batch=int(
            os.getenv("TABULENS_OCR_BATCH_PAGES", "12")
        ),
        detector=DetectorConfig(
            enabled=True,
            model_path=os.getenv("TABULENS_DETECTOR_MODEL", "best.pt"),
            hf_repo_id=os.getenv(
                "TABULENS_DETECTOR_HF_REPO",
                "astonishedrobo/table-detection",
            ),
            hf_filename=os.getenv("TABULENS_DETECTOR_HF_FILE", "best.pt"),
            device=os.getenv("TABULENS_DEVICE", "cuda"),
        ),
        ocr=OCRConfig(
            backend=os.getenv("TABULENS_OCR_BACKEND", "local"),
            model_id=os.getenv("TABULENS_OCR_MODEL", "baidu/Unlimited-OCR"),
            base_url=os.getenv("TABULENS_OCR_BASE_URL"),
            api_key=os.getenv("TABULENS_OCR_API_KEY"),
            timeout_seconds=float(os.getenv("TABULENS_OCR_TIMEOUT", "900")),
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract tables from a PDF.")
    parser.add_argument("pdf", help="Path to the source PDF")
    parser.add_argument("--output", default="smart_table_ocr_output")
    parser.add_argument("--pages", nargs="*", type=int, default=None)
    args = parser.parse_args()

    config = build_default_config(args.pdf, args.output)
    config.page_numbers = args.pages
    SmartTableOCRPipeline(config).run()
