from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


WORKSPACE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(WORKSPACE_DIR / ".env", override=True)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "").strip()
# Orin'deki EmbeddingGemma servisi (8081). uysm_embeddinggemma_300m_* koleksiyonlari bununla gomuldu;
# Ollama'nin embeddinggemma'si ayni vektorleri vermez. Model adi koleksiyon adinda gecmeli.
EMBEDDING_URL = os.getenv("EMBEDDING_URL", "").strip()
EMBEDDING_SERVICE_MODEL = "embeddinggemma_300m"
DEFAULT_COLLECTION_NAME = os.getenv("RAG_COLLECTION", "uysm")
PG_DSN = os.getenv("PG_DSN", "")
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY", "")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY", "")
S3_BUCKET = os.getenv("S3_BUCKET", "uysm-documents")

EMBED_BATCH_SIZE = 50

SMART_PARENT_BLOCK_SIZE: int = int(os.getenv("SMART_PARENT_SIZE", "3000"))
SMART_CHILD_SIZE: int = int(os.getenv("SMART_CHILD_SIZE", "500"))
SMART_CHILD_OVERLAP: int = int(os.getenv("SMART_CHILD_OVERLAP", "100"))
SMART_BOUNDARY_LLM_MODEL: Optional[str] = os.getenv("BOUNDARY_LLM_MODEL", "qwen3:1.7b")


def _debug_log(run_id: str, hypothesis_id: str, location: str, message: str, data: dict) -> None:
    return None
