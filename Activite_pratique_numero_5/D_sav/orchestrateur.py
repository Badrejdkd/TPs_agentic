"""Orchestrateur LangGraph du SAV.

    START ─► orchestrateur ─┬─► agent_documentaire ─┐   (outil DISTANT rag_multimodal via client MCP)
                ▲           └─► agent_garantie ─────┤   (outil LOCAL consulter_garantie, lecture seule)
                └───────────────────────────────────┘
    L'orchestrateur classe la demande dans UNE catégorie (documentation | garantie), délègue à l'agent
    spécialisé, puis reprend la main : dès qu'une réponse finale est disponible, il termine (END).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # racine du dépôt (pour LangGraph Studio)

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field

from agentic_ai_tp.D_sav import config
from agentic_ai_tp.D_sav.outils_garantie import consulter_garantie

AGENTS = {"documentation": "agent_documentaire", "garantie": "agent_garantie"}


# ============================================================================ état partagé
class EtatSAV(TypedDict, total=False):
    messages: Annotated[list, add_messages]   # trace de l'exécution
    demande: str                              # texte du client
    image_ref: str | None                     # référence de la photo jointe (ex. img_px200_01)
    categorie: str | None                     # documentation | garantie
    agent: str | None                         # agent spécialisé sélectionné
    reponse_finale: str | None
    sources: list


class Classification(BaseModel):
    """Catégorie unique de la demande client."""
    categorie: Literal["documentation", "garantie"] = Field(
        description="documentation = dépannage, voyant, pictogramme, utilisation, photo d'écran ; "
                    "garantie = vérification de la garantie à partir d'un numéro de série.")
    justification: str = Field(description="Une phrase qui justifie le choix.")


PROMPT_ORCHESTRATEUR = """Tu es l'orchestrateur du service après-vente d'un distributeur d'appareils électroniques.
Classe la demande du client dans UNE SEULE catégorie :
- "documentation" : dépannage, signification d'un voyant ou d'un pictogramme, utilisation, photo d'écran jointe ;
- "garantie" : savoir si l'appareil est sous garantie, à partir d'un numéro de série."""


def _classement_secours(demande: str) -> str:
    """Règle de secours si le LLM ne renvoie pas une sortie structurée valide."""
    d = demande.lower()
    if "garantie" in d or re.search(r"\bpx\d{3}-\d{4}\b", d):
        return "garantie"
    return "documentation"


# ============================================================================ nœuds
def construire_graphe(llm=None, mcp_url: str = config.MCP_URL, checkpointer=None):
    llm = llm or config.get_llm()
    client_mcp = MultiServerMCPClient({"sav_docs": {"url": mcp_url, "transport": "streamable_http"}})

    async def orchestrateur(etat: EtatSAV) -> Command:
        # 1) Une réponse finale est disponible -> fin de l'exécution
        if etat.get("reponse_finale"):
            return Command(goto=END, update={"messages": [AIMessage(
                f"[orchestrateur] Réponse finale reçue de {etat.get('agent')} : fin de l'exécution.")]})
        # 2) Sinon : classification (une seule catégorie) puis délégation
        try:
            c = await llm.with_structured_output(Classification).ainvoke(
                [SystemMessage(PROMPT_ORCHESTRATEUR), HumanMessage(etat["demande"])])
            categorie, justification = c.categorie, c.justification
        except Exception as e:  # sortie non conforme -> règle de secours
            categorie, justification = _classement_secours(etat["demande"]), f"règle de secours ({e.__class__.__name__})"
        agent = AGENTS[categorie]
        return Command(goto=agent, update={
            "categorie": categorie, "agent": agent,
            "messages": [AIMessage(f"[orchestrateur] Catégorie : {categorie} → {agent} ({justification})")]})

    async def agent_documentaire(etat: EtatSAV) -> dict:
        outils = await client_mcp.get_tools()   # outils DISTANTS publiés par le serveur MCP
        outils = [o for o in outils if o.name == "rag_multimodal"]
        agent = create_agent(llm, outils, system_prompt=(
            "Tu es l'agent documentaire du SAV. Pour toute demande, appelle l'outil `rag_multimodal` avec la "
            "question COMPLÈTE du client et, si elle existe, la référence de la photo (image_ref). "
            "Puis transmets au client une réponse claire en français, fidèle à la réponse de l'outil, "
            "en conservant la section « Sources ». N'invente rien."))
        demande = f"Demande du client : {etat['demande']}\nimage_ref : {etat.get('image_ref') or 'aucune'}"
        res = await agent.ainvoke({"messages": [HumanMessage(demande)]}, {"recursion_limit": 10})
        sources = []
        for m in res["messages"]:
            if isinstance(m, ToolMessage):
                sources += _sources_mcp(m.content)
        return {"reponse_finale": res["messages"][-1].content, "sources": sources,
                "messages": [AIMessage(f"[agent_documentaire] {len(sources)} source(s) récupérée(s) via MCP.")]}

    async def agent_garantie(etat: EtatSAV) -> dict:
        agent = create_agent(llm, [consulter_garantie], system_prompt=(
            "Tu es l'agent garantie du SAV. Extrais le numéro de série de la demande, appelle "
            "`consulter_garantie`, puis réponds en français : statut (sous garantie ou non), date d'achat, "
            "date de fin de garantie, jours restants. Si le numéro est absent ou invalide, demande-le. N'invente rien."))
        res = await agent.ainvoke({"messages": [HumanMessage(etat["demande"])]}, {"recursion_limit": 10})
        registre = [json.loads(m.content) for m in res["messages"] if isinstance(m, ToolMessage) and _est_json(m.content)]
        return {"reponse_finale": res["messages"][-1].content,
                "sources": [{"type": "registre_garantie", **r} for r in registre],
                "messages": [AIMessage("[agent_garantie] Registre consulté (lecture seule).")]}

    g = StateGraph(EtatSAV)
    g.add_node("orchestrateur", orchestrateur, destinations=("agent_documentaire", "agent_garantie", END))
    g.add_node("agent_documentaire", agent_documentaire)
    g.add_node("agent_garantie", agent_garantie)
    g.add_edge(START, "orchestrateur")
    g.add_edge("agent_documentaire", "orchestrateur")   # l'agent rend la main à l'orchestrateur
    g.add_edge("agent_garantie", "orchestrateur")
    return g.compile(checkpointer=checkpointer)


# ============================================================================ utilitaires
def _est_json(t) -> bool:
    try:
        json.loads(t)
        return True
    except Exception:
        return False


def _sources_mcp(contenu) -> list:
    """Le résultat MCP arrive en blocs de contenu ; on récupère le JSON renvoyé par rag_multimodal."""
    textes = [b.get("text", "") for b in contenu if isinstance(b, dict)] if isinstance(contenu, list) else [contenu]
    for t in textes:
        try:
            return json.loads(t).get("sources", [])
        except Exception:
            continue
    return []


async def traiter_demande(graphe, demande: str, image_ref: str | None = None, verbose: bool = True) -> dict:
    """Exécute une demande et affiche le parcours dans le graphe."""
    etat_final, parcours = {}, []
    async for maj in graphe.astream({"demande": demande, "image_ref": image_ref, "messages": [HumanMessage(demande)]},
                                    stream_mode="updates"):
        for noeud, valeurs in maj.items():
            parcours.append(noeud)
            for m in (valeurs or {}).get("messages", []):
                if verbose:
                    print(f"  ▸ {m.content}")
            etat_final.update({k: v for k, v in (valeurs or {}).items() if k != "messages"})
    etat_final["parcours"] = parcours
    return etat_final


# Graphe exporté pour LangGraph Studio (langgraph dev) : sans checkpointer (fourni par la plateforme)
graph = None
try:
    graph = construire_graphe()
except Exception:  # Ollama absent à l'import : le graphe sera construit à l'exécution
    pass
