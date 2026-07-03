# Tabulens

Tabulens is a Streamlit interface for extracting tables from selected PDF pages and exporting them as CSV files.

## How it works

1. **Select and batch pages** — renders the chosen PDF pages, detects table regions with YOLO, and creates smart batches that preserve possible cross-page continuations.
2. **Extract tables** — sends each batch to `baidu/Unlimited-OCR` for structured table recognition.
3. **Merge and export** — compares schema, page geometry, and row continuity to merge continued tables, then produces CSV files synchronized with the page preview.

## Run

Use a CUDA-capable Python environment for the local OCR model:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If `best.pt` is not present, the detector is downloaded from `astonishedrobo/table-detection`. Use the gear button to select all pages, a page range, or explicit pages before starting extraction.
