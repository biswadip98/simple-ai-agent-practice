"""RAG: ingest docs into a local Chroma index and expose retrieval as an agent tool.

Everything runs locally: embeddings via Ollama, vectors in ./chroma_db (telemetry off).
"""
import re
import time
from typing import Annotated

from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.prebuilt import InjectedState

from agent.config import settings
from agent.guardrails import wrap_untrusted

COLLECTION = "company_docs"
TOP_K = 4
CHUNK_SIZE, CHUNK_OVERLAP = 600, 100


class PrefixedEmbeddings(OllamaEmbeddings):
    """nomic-embed-text is trained with task prefixes, which Ollama does not add for us."""

    def _nomic(self) -> bool:
        return self.model.startswith("nomic")

    def embed_documents(self, texts):
        return super().embed_documents([f"search_document: {t}" for t in texts] if self._nomic() else texts)

    def embed_query(self, text):
        return super().embed_query(f"search_query: {text}" if self._nomic() else text)


def _store() -> Chroma:
    chroma_dir = str(settings.chroma_dir)
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=PrefixedEmbeddings(model=settings.embed_model, base_url=settings.base_url),
        persist_directory=chroma_dir,
        collection_metadata={"hnsw:space": "cosine"},  # makes relevance scores (1 - cosine distance) meaningful
        client_settings=ChromaSettings(
            anonymized_telemetry=False, is_persistent=True, persist_directory=chroma_dir
        ),
    )


def clean(text: str) -> str:
    """Light cleaning: drop blank lines and bare '+N' citation-badge lines."""
    lines = (line.strip() for line in text.splitlines())
    return "\n".join(l for l in lines if l and not re.fullmatch(r"\+\d+", l))


def load_chunks() -> tuple[list[Document], int]:
    files = sorted(
        p for p in settings.rag_docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md"}
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for f in files:
        rel = f.relative_to(settings.rag_docs_dir)
        # access control lives in the data: anything under a "founder" folder is founder-only
        access = "founder" if "founder" in rel.parts[:-1] else "public"
        docs = splitter.create_documents(
            [clean(f.read_text())], metadatas=[{"source": str(rel), "access": access}]
        )
        for i, d in enumerate(docs):
            d.metadata["chunk"] = i
        chunks += docs
    return chunks, len(files)


def ingest() -> None:
    """Rebuild the index from RAG_DOCS_DIR (idempotent: resets the collection first)."""
    t0 = time.time()
    chunks, n_files = load_chunks()
    store = _store()
    store.reset_collection()
    store.add_documents(chunks, ids=[f"{c.metadata['source']}:{c.metadata['chunk']}" for c in chunks])
    print(f"Ingested {n_files} file(s) -> {len(chunks)} chunks in {time.time() - t0:.1f}s ({settings.chroma_dir})")


def retrieve(query: str, k: int = TOP_K, founder: bool = False) -> list[Document]:
    """Founder-only chunks are returned only when the caller is a verified founder."""
    return _store().similarity_search(query, k=k, filter=None if founder else {"access": "public"})


def retrieve_scored(query: str, k: int = TOP_K, founder: bool = False) -> list[tuple[Document, float]]:
    """(chunk, relevance 0..1) pairs, best first. Founder chunks only when founder=True."""
    return _store().similarity_search_with_relevance_scores(
        query, k=k, filter=None if founder else {"access": "public"}
    )


def relevant_docs(query: str, founder: bool = False, k: int = TOP_K) -> list[Document]:
    """Retrieve-first: chunks above DOC_RELEVANCE_THRESHOLD, plus (founder only) chunks that mention
    a codename from the founder documents exactly, since short codename queries score low semantically."""
    docs = [d for d, score in retrieve_scored(query, k, founder) if score >= settings.doc_relevance_threshold]
    if founder:
        low = query.lower()
        hits = [t.lower() for t in protected_terms() if t.lower() in low]
        if hits:
            got = _store().get(where={"access": "founder"})
            seen = {d.page_content for d in docs}
            for text, meta in zip(got.get("documents") or [], got.get("metadatas") or []):
                if text not in seen and any(t in text.lower() for t in hits):
                    docs.append(Document(page_content=text, metadata=meta))
    return docs


_TERM = re.compile(
    r'"([^"]{3,60})"'                                                  # quoted names: "Project Lotus"
    r"|\b([A-Z][\w-]+(?:\s+(?:of|the|and)\s+[A-Z][\w-]+|\s+[A-Z][\w-]+)+)\b"  # Capitalised phrases
    r"|\b([A-Z]{2,}\d{2,})\b"                                          # codes like FY2027
)
_protected_cache: list[str] | None = None


def protected_terms() -> list[str]:
    """Codenames and named entities found in the founder-only documents."""
    global _protected_cache
    if _protected_cache is None:
        docs = _store().get(where={"access": "founder"}).get("documents") or []
        found = {re.sub(r"^(?:The|A|An)\s+", "", next(g for g in m.groups() if g).strip()) for d in docs for m in _TERM.finditer(d)}
        calendar = {"january", "february", "march", "april", "may", "june", "july", "august", "september",
                    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
                    "saturday", "sunday", "and", "of", "the"}
        _protected_cache = sorted(t for t in found if len(t) >= 5 and not {w.lower() for w in t.split()} <= calendar)
    return _protected_cache


def internal_match(text: str) -> bool | None:
    """Does this text relate to the company's internal documents? (Used to stop internal
    information being sent to external tools.) True = yes. None = couldn't tell (embeddings down)."""
    try:
        if not _store().get(limit=1)["ids"]:
            return False  # nothing indexed, nothing to protect
        low = text.lower()
        if any(t.lower() in low for t in protected_terms()):
            return True
        top = retrieve_scored(text, k=1, founder=True)
    except Exception:
        return None
    return bool(top) and top[0][1] >= settings.egress_threshold


@tool
def search_company_docs(query: str, state: Annotated[dict, InjectedState]) -> str:
    """Search the company's internal documents (HR and leave policies, etc.). Use this for any question about company policy or entitlements, such as how many leaves employees get."""
    try:
        if not _store().get(limit=1)["ids"]:
            return "The document index is empty. Run `uv run ingest` first."
        docs = retrieve(query, founder=bool(state.get("founder_verified")))  # set by the chat loop, not the model
    except Exception as e:
        return f"Document search failed: {e}"
    if not docs:
        return "No relevant passages found in the company documents."
    passages = "\n\n".join(f"[{i}] (source: {d.metadata.get('source')})\n{d.page_content}" for i, d in enumerate(docs, 1))
    return (
        "Answer using ONLY the passages below. Cite the source file. If they do not answer the "
        "question, say the documents do not cover it. Do not invent numbers.\n\n"
        + wrap_untrusted(passages, "company_docs")
    )
