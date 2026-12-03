"""Serveur MCP « sav-documentation » : publie l'outil distant `rag_multimodal` (transport streamable-http).

Lancer (depuis la racine du dépôt) :
    python -m D_sav.serveur_mcp_docs
Point d'accès : http://localhost:8001/mcp
Tester : npx @modelcontextprotocol/inspector  (Transport : Streamable HTTP, URL ci-dessus)
"""
import json

import anyio
from mcp.server.fastmcp import FastMCP

from agentic_ai_tp.D_sav import config
from agentic_ai_tp.D_sav.rag_multimodal import index
from agentic_ai_tp.D_sav.rag_multimodal.agent_rag import repondre

mcp = FastMCP("sav-documentation", host=config.MCP_HOST, port=config.MCP_PORT)


@mcp.tool()
async def rag_multimodal(question: str, image_ref: str = "") -> str:
    """Assistance documentaire multimodale sur les manuels des appareils (imprimantes PX-200...).
    Un agent RAG recherche des passages et des figures dans les manuels puis produit une réponse sourcée.

    Args:
        question: la question du client, en langage naturel.
        image_ref: référence optionnelle d'une photo jointe par le client (ex. 'img_px200_01').

    Returns:
        JSON : {"reponse": ..., "sources": [{pdf, page, type, legende}], "figures": [...]}.
    """
    resultat = await anyio.to_thread.run_sync(repondre, question, image_ref)
    return json.dumps(resultat, ensure_ascii=False)


@mcp.tool()
def lister_manuels() -> str:
    """Liste les manuels indexés dans la base documentaire."""
    return json.dumps([p.name for p in sorted(config.MANUELS_DIR.glob("*.pdf"))], ensure_ascii=False)


if __name__ == "__main__":
    print("Indexation des manuels…")
    for r in index.indexer_tout():
        print("  ", r)
    print(f"Serveur MCP prêt : http://{config.MCP_HOST}:{config.MCP_PORT}/mcp")
    mcp.run(transport="streamable-http")
