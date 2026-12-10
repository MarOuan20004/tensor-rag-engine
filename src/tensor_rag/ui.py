"""Web interface template loader for TensorRAG-Engine."""

from pathlib import Path

_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "index.html"
CHAT_HTML: str = _TEMPLATE_PATH.read_text(encoding="utf-8")
