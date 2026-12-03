"""Index vectoriel des documents (dossier docs/ à la racine) : PDF -> chunks -> embeddings Ollama -> Chroma."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

RACINE = Path(__file__).resolve().parents[2]
load_dotenv(RACINE / ".env")
DOCS_DIR = Path(os.getenv("DOCS_DIR", RACINE / "docs"))
CHROMA_DIR = Path(__file__).resolve().parent.parent / ".chroma_agentic_rag"
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")


_VS = None


def get_vectorstore(embeddings=None) -> Chroma:
    """Ouvre (une seule fois) la base Chroma persistante ; l'indexe au premier lancement."""
    global _VS
    if _VS is None:
        _VS = Chroma(collection_name="docs", persist_directory=str(CHROMA_DIR),
                     embedding_function=embeddings or OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_HOST))
        if _VS._collection.count() == 0:          # première exécution : indexation des PDF
            indexer(_VS)
    return _VS


def indexer(vs: Chroma) -> int:
    docs = []
    for pdf in sorted(DOCS_DIR.glob("*.pdf")):
        docs += PyMuPDFLoader(str(pdf)).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120).split_documents(docs)
    for c in chunks:   # métadonnées simples : nom du fichier + numéro de page (à partir de 1)
        c.metadata = {"source": Path(c.metadata.get("source", "")).name, "page": int(c.metadata.get("page", 0)) + 1}
    if chunks:
        vs.add_documents(chunks)
    print(f"[rag_index] {len(chunks)} chunks indexés depuis {DOCS_DIR}")
    return len(chunks)


def get_retriever(k: int = 4):
    return get_vectorstore().as_retriever(search_kwargs={"k": k})
