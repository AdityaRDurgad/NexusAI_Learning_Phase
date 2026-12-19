"""Build the knowledge base: download MultiHop-RAG, chunk it, embed it, store in FAISS.

Usage:
    python -m investigator.ingest                 # full corpus (~600 articles)
    python -m investigator.ingest --limit 100     # quick smoke test
    python -m investigator.ingest --corpus path/to/corpus.json   # use a local file
"""
import argparse
import json
import shutil
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

from . import config


def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings  # imported lazily (heavy)

    return HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def _hf_download(filename: str, dest: Path) -> Path:
    """Download a file of the MultiHop-RAG dataset from Hugging Face."""
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        cached = hf_hub_download(repo_id=config.HF_DATASET, filename=filename, repo_type="dataset")
        shutil.copy(cached, dest)
    except Exception as exc:  # fall back to the `datasets` loader
        print(f"hf_hub_download failed ({exc}); trying datasets.load_dataset ...")
        from datasets import load_dataset

        name = "corpus" if filename == config.HF_CORPUS_FILE else "MultiHopRAG"
        ds = load_dataset(config.HF_DATASET, name, split="train")
        dest.write_text(json.dumps([dict(r) for r in ds], ensure_ascii=False))
    return dest


def download_queries() -> Path:
    if not config.QUERIES_PATH.exists():
        _hf_download(config.HF_QUERIES_FILE, config.QUERIES_PATH)
    return config.QUERIES_PATH


def load_corpus(corpus_path: str | None) -> list[dict]:
    if corpus_path:
        path = Path(corpus_path)
    else:
        path = config.DATA_DIR / "corpus.json"
        if not path.exists():
            print("Downloading MultiHop-RAG corpus ...")
            _hf_download(config.HF_CORPUS_FILE, path)
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only index the first N articles")
    ap.add_argument("--corpus", type=str, default=None, help="path to a local corpus.json")
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus(args.corpus)
    if args.limit:
        corpus = corpus[: args.limit]
    print(f"{len(corpus)} articles loaded")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )

    docs_store: dict[str, dict] = {}
    chunks: list[Document] = []
    for i, art in enumerate(corpus):
        doc_id = f"D{i + 1:04d}"
        meta = {
            "title": art.get("title") or "Untitled",
            "author": art.get("author") or "Unknown",
            "source": art.get("source") or "Unknown",
            "published_at": art.get("published_at") or "Unknown",
            "category": art.get("category") or "Unknown",
            "url": art.get("url") or "",
        }
        body = art.get("body") or ""
        docs_store[doc_id] = {**meta, "body": body}
        for j, piece in enumerate(splitter.split_text(body)):
            # Prepend the title/source so each chunk carries its context when embedded.
            text = f"{meta['title']} ({meta['source']}, {meta['published_at']})\n{piece}"
            chunks.append(Document(page_content=text, metadata={**meta, "doc_id": doc_id, "chunk": j}))

    config.DOCS_PATH.write_text(json.dumps(docs_store, ensure_ascii=False), encoding="utf-8")
    print(f"{len(chunks)} chunks created. Embedding with {config.EMBED_MODEL} ...")

    emb = get_embeddings()
    store = None
    for start in tqdm(range(0, len(chunks), args.batch), desc="Embedding"):
        batch = chunks[start : start + args.batch]
        if store is None:
            store = FAISS.from_documents(batch, emb)
        else:
            store.add_documents(batch)

    store.save_local(str(config.INDEX_DIR))
    download_queries() if not args.corpus else None
    print(f"Saved FAISS index to {config.INDEX_DIR}")


if __name__ == "__main__":
    main()
