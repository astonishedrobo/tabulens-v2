from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Iterable

import httpx


class OCRAPIError(RuntimeError):
    """Raised when the remote OCR service is unavailable or returns bad data."""


class VLLMOCRClient:
    """Synchronous client for vLLM's OpenAI-compatible multimodal API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 900,
        client: httpx.Client | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("The vLLM base URL is required.")
        if not model.strip():
            raise ValueError("The vLLM model name is required.")

        base = base_url.rstrip("/")
        self.api_root = base if base.endswith("/v1") else f"{base}/v1"
        self.server_root = self.api_root.removesuffix("/v1")
        self.model = model
        self._owns_client = client is None
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self.client = client or httpx.Client(
            headers=headers,
            timeout=httpx.Timeout(timeout_seconds),
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def check_health(self) -> dict[str, Any]:
        """Verify the forwarded vLLM server and requested model are reachable."""
        try:
            health = self.client.get(f"{self.server_root}/health")
            health.raise_for_status()
            models = self.client.get(f"{self.api_root}/models")
            models.raise_for_status()
            payload = models.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise OCRAPIError(f"Could not reach the vLLM OCR service: {exc}") from exc

        available = [
            str(item.get("id"))
            for item in payload.get("data", [])
            if isinstance(item, dict) and item.get("id")
        ]
        if available and self.model not in available:
            raise OCRAPIError(
                f"vLLM does not expose model '{self.model}'. Available: {available}"
            )
        return {"status": "ok", "models": available}

    def infer_multi(
        self,
        image_files: Iterable[str | Path],
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> tuple[str, int | None]:
        images = list(image_files)
        if not images:
            raise OCRAPIError("At least one page image is required for OCR.")

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image_path in images:
            path = Path(image_path)
            if not path.is_file():
                raise OCRAPIError(f"OCR image does not exist: {path}")
            mime = "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{encoded}"},
            })

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            response = self.client.post(
                f"{self.api_root}/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            body = response.json()
            message_content = body["choices"][0]["message"]["content"]
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            detail = ""
            if "response" in locals():
                detail = f" Response: {response.text[:1000]}"
            raise OCRAPIError(f"vLLM OCR request failed: {exc}.{detail}") from exc

        text = _content_to_text(message_content)
        usage = body.get("usage") or {}
        tokens = usage.get("completion_tokens")
        return text, int(tokens) if tokens is not None else None


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"}:
                parts.append(str(item.get("text", "")))
        if parts:
            return "\n".join(parts)
    raise OCRAPIError("vLLM returned an unsupported message content format.")
