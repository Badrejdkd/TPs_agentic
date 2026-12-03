"""Configuration du projet de synthèse SAV (lue depuis le fichier .env à la racine du dépôt)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ICI = Path(__file__).resolve().parent
load_dotenv(ICI.parent / ".env")

DATA = ICI / "data"
MANUELS_DIR = DATA / "manuels"          # manuels PDF indexés par le RAG multimodal
PHOTOS_DIR = DATA / "photos"            # photos envoyées par les clients (référencées par un identifiant)
REGISTRE_DB = DATA / "registre_garantie.db"
INDEX_DIR = DATA / "index"              # base Chroma + textes et figures extraits
INDEX_DIR.mkdir(parents=True, exist_ok=True)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.5:9b")

CLIP_MODEL = os.getenv("CLIP_MODEL", "ViT-B-32")
CLIP_PRETRAINED = os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")

MCP_HOST = os.getenv("MCP_DOCS_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("MCP_DOCS_PORT", "8001"))
MCP_URL = os.getenv("MCP_DOCS_URL", f"http://localhost:{MCP_PORT}/mcp")


def get_llm(temperature: float = 0.0):
    """LLM multimodal local (Qwen3.5 via Ollama), mode « réflexion » désactivé pour la vitesse."""
    from langchain_ollama import ChatOllama
    return ChatOllama(model=LLM_MODEL, base_url=OLLAMA_HOST, temperature=temperature,
                      num_ctx=8192, reasoning=False)
