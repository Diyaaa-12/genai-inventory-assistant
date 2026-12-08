"""Make the project root importable in tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os

# Tests use the TF-IDF retriever: fast and needs no model download.
os.environ.setdefault("RAG_BACKEND", "tfidf")
