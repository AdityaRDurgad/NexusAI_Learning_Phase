"""Central configuration (paths, model names, tunables)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
INDEX_DIR = DATA_DIR / "faiss_index"
DOCS_PATH = DATA_DIR / "docs.json"          # full articles, keyed by doc id
QUERIES_PATH = DATA_DIR / "multihop_queries.json"

HF_DATASET = "yixuantt/MultiHopRAG"          # MultiHop-RAG on Hugging Face
HF_CORPUS_FILE = "corpus.json"
HF_QUERIES_FILE = "MultiHopRAG.json"

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "15"))   # max tool-calling rounds
