from functools import lru_cache
from pathlib import Path
from threading import Lock

from langchain.embeddings import init_embeddings
from langchain_chroma import Chroma
from langchain_text_splitters import MarkdownHeaderTextSplitter

from app.settings import settings

PROJECT_DIR = Path(__file__).resolve().parents[1]
POLICY_DIR = PROJECT_DIR / "data" / "policies"
_store_lock = Lock()


def load_chunks() -> list:
    splitter = MarkdownHeaderTextSplitter([("#", "policy"), ("##", "section")])
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        for chunk in splitter.split_text(path.read_text(encoding="utf-8")):
            # Context keeps generic wording such as "requests must be submitted"
            # searchable by policy and section.
            headings = [chunk.metadata[key] for key in ("policy", "section") if key in chunk.metadata]
            if headings:
                chunk.page_content = " / ".join(headings) + "\n" + chunk.page_content
            chunk.metadata["source"] = path.name
            chunks.append(chunk)
    return chunks


def get_store() -> Chroma:
    # Parallel first tool calls must wait for the same Chroma client to finish opening.
    with _store_lock:
        return _load_store()


@lru_cache(maxsize=1)
def _load_store() -> Chroma:
    store = Chroma(
        collection_name="hr_policies",
        embedding_function=init_embeddings(settings.embedding_model),
        persist_directory=str(PROJECT_DIR / "chroma_db"),
        collection_metadata={"hnsw:space": "cosine"},
    )
    if not store.get(limit=1)["ids"]:
        index(store)
    return store


def index(store: Chroma) -> None:
    chunks = load_chunks()
    ids = [f"{c.metadata['source']}#{i}" for i, c in enumerate(chunks)]
    store.add_documents(chunks, ids=ids)
    print(f"Indexed {len(chunks)} chunks")


def reindex() -> None:
    store = get_store()
    store.reset_collection()
    index(store)


if __name__ == "__main__":
    reindex()
