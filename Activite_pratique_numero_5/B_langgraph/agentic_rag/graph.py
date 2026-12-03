"""Chatbot Agentic RAG avec LangGraph.

    START ─► generer_requete_ou_repondre ──(pas d'outil)──► END
                  ▲            │ (appel de l'outil)
                  │            ▼
        reecrire_question ◄── recuperer ──► [evaluer_documents] ──(pertinents)──► generer_reponse ─► END
            (non pertinents)

1. Le LLM décide : répondre directement OU appeler l'outil de recherche (`rechercher_documents`).
2. Les documents récupérés sont ÉVALUÉS (pertinents oui/non) par le LLM.
3. S'ils ne sont pas pertinents, la question est RÉÉCRITE et on recommence (2 fois maximum).
4. Sinon, la réponse est générée à partir du contexte, avec les sources.

LangGraph Studio :  cd B_langgraph  puis  langgraph dev
"""
import os
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from agentic_ai_tp.B_langgraph.agentic_rag.rag_index import get_retriever

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
MAX_REECRITURES = 2


class EtatRAG(MessagesState):
    reecritures: int          # nombre de réécritures déjà faites (évite une boucle infinie)
    question: str             # question courante (éventuellement réécrite)


def get_llm():
    return ChatOllama(model=os.getenv("LLM_MODEL", "qwen3.5:9b"), temperature=0, num_ctx=8192, reasoning=False,
                      base_url=os.getenv("OLLAMA_HOST", "http://localhost:11434"))


@tool
def rechercher_documents(requete: str) -> str:
    """Recherche des passages dans la base documentaire (manuels, articles indexés dans docs/).
    À utiliser pour toute question portant sur le contenu de ces documents."""
    docs = get_retriever().invoke(requete)
    return "\n\n---\n\n".join(f"[{d.metadata.get('source')} – page {d.metadata.get('page')}]\n{d.page_content}"
                              for d in docs) or "Aucun document trouvé."


class Evaluation(BaseModel):
    """Pertinence des documents récupérés pour la question."""
    pertinent: Literal["oui", "non"] = Field(description="'oui' si les documents permettent de répondre, sinon 'non'.")


def construire_graphe(llm=None, checkpointer=None):
    llm = llm or get_llm()

    def generer_requete_ou_repondre(etat: EtatRAG):
        """Le LLM décide de répondre directement ou d'appeler l'outil de recherche."""
        systeme = SystemMessage(
            "Tu es un assistant documentaire. Pour toute question sur les documents (manuels, produits, procédures), "
            "appelle `rechercher_documents` avec une requête courte. Pour une simple salutation ou une question "
            "générale, réponds directement. Réponds en français.")
        reponse = llm.bind_tools([rechercher_documents]).invoke([systeme] + etat["messages"])
        if not reponse.tool_calls:                         # réponse directe : fin du tour
            return {"messages": [reponse], "question": "", "reecritures": 0}
        question = etat.get("question") or _derniere_question(etat)
        return {"messages": [reponse], "question": question, "reecritures": etat.get("reecritures", 0)}

    def evaluer_documents(etat: EtatRAG) -> Literal["generer_reponse", "reecrire_question"]:
        """Arête conditionnelle : les documents récupérés sont-ils pertinents ?"""
        if etat.get("reecritures", 0) >= MAX_REECRITURES:
            return "generer_reponse"
        contexte = etat["messages"][-1].content
        try:
            note = llm.with_structured_output(Evaluation).invoke([HumanMessage(
                f"Question : {etat['question']}\n\nDocuments :\n{contexte[:4000]}\n\n"
                "Ces documents contiennent-ils des informations utiles pour répondre ? Réponds oui ou non.")])
            return "generer_reponse" if note.pertinent == "oui" else "reecrire_question"
        except Exception:
            return "generer_reponse"

    def reecrire_question(etat: EtatRAG):
        """Reformule la question pour une meilleure recherche."""
        nouvelle = llm.invoke([HumanMessage(
            f"Reformule cette question pour améliorer une recherche documentaire (mots-clés précis, "
            f"une seule phrase, sans explication) : {etat['question']}")]).content.strip()
        return {"messages": [HumanMessage(nouvelle)], "question": nouvelle,
                "reecritures": etat.get("reecritures", 0) + 1}

    def generer_reponse(etat: EtatRAG):
        """Génère la réponse finale à partir du contexte récupéré."""
        contexte = etat["messages"][-1].content
        reponse = llm.invoke([
            SystemMessage("Réponds en français UNIQUEMENT à partir du contexte. Donne des étapes numérotées si "
                          "c'est une procédure. Termine par « Sources : » (document et page). Si le contexte ne "
                          "suffit pas, dis-le."),
            HumanMessage(f"Contexte :\n{contexte}\n\nQuestion : {etat['question']}")])
        return {"messages": [reponse], "question": "", "reecritures": 0}

    g = StateGraph(EtatRAG)
    g.add_node("generer_requete_ou_repondre", generer_requete_ou_repondre)
    g.add_node("recuperer", ToolNode([rechercher_documents]))
    g.add_node("reecrire_question", reecrire_question)
    g.add_node("generer_reponse", generer_reponse)
    g.add_edge(START, "generer_requete_ou_repondre")
    g.add_conditional_edges("generer_requete_ou_repondre", tools_condition, {"tools": "recuperer", END: END})
    g.add_conditional_edges("recuperer", evaluer_documents)
    g.add_edge("reecrire_question", "generer_requete_ou_repondre")
    g.add_edge("generer_reponse", END)
    return g.compile(checkpointer=checkpointer)


def _derniere_question(etat) -> str:
    for m in reversed(etat["messages"]):
        if isinstance(m, HumanMessage):
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


# Graphe exporté pour LangGraph Studio (persistance fournie par la plateforme : pas de checkpointer ici)
graph = construire_graphe()
