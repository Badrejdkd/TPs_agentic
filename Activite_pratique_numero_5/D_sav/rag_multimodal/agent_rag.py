"""Agent RAG multimodal : recherche des passages et des figures dans les manuels, puis répond de façon sourcée.

C'est cet agent qui tourne DERRIÈRE l'outil MCP `rag_multimodal`.
- outil `rechercher_passages` : passages de texte (CLIP texte -> fragments, puis texte complet de la page) ;
- outil `rechercher_figures`  : figures du manuel par description OU par similarité avec la photo du client ;
- le LLM multimodal (Qwen3.5) voit aussi directement la photo du client.
"""
from __future__ import annotations

import base64
import json

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from .. import config
from . import index

PROMPT_AGENT_RAG = """Tu es l'agent RAG documentaire d'un service après-vente d'appareils électroniques.
Tu réponds UNIQUEMENT à partir des manuels, via tes outils :
- `rechercher_passages` : passages de texte des manuels (requêtes courtes, de préférence en anglais ou en mots-clés français précis) ;
- `rechercher_figures` : figures/pictogrammes des manuels ; avec utiliser_photo=true, compare la photo du client aux figures.
Méthode :
1. Si une photo est jointe, regarde-la, puis appelle `rechercher_figures(utiliser_photo=true)` pour identifier la figure correspondante.
2. Appelle `rechercher_passages` avec les termes trouvés (nom du pictogramme, couleur, état) pour obtenir la signification et la procédure.
3. Réponds en français : diagnostic, signification, étapes numérotées, précautions de sécurité.
4. Termine par une section « Sources » listant les pages et figures utilisées (ex. « manuel_px200.pdf, page 2, Figure 2 »).
N'invente rien : si les manuels ne contiennent pas l'information, dis-le."""


def _data_uri(path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def repondre(question: str, image_ref: str = "", llm=None) -> dict:
    """Point d'entrée de l'outil MCP. Renvoie {reponse, sources, figures, image_ref_resolue}."""
    photo = index.resoudre_image(image_ref)
    sources: dict[str, dict] = {}

    def _note(r):
        cle = f"{r['pdf']}|p{r['page']}|{r.get('legende') or r['type']}"
        sources.setdefault(cle, {"pdf": r["pdf"], "page": r["page"], "type": r["type"],
                                 "legende": r.get("legende", ""), "chemin": r.get("chemin", "")})

    @tool
    def rechercher_passages(requete: str, k: int = 4) -> str:
        """Recherche des passages de texte dans les manuels (signification d'un voyant, procédure, garantie...).
        Renvoie, pour chaque page pertinente, le texte de la page avec sa référence."""
        resultats = index.rechercher(texte=requete, type_resultat="texte", k=k * 2)
        pages, sortie = [], []
        for r in resultats:
            if (r["pdf"], r["page"]) in pages:
                continue
            pages.append((r["pdf"], r["page"]))
            _note(r)
            sortie.append(f"[{r['pdf']} – page {r['page']} – similarité {r['similarite']}]\n"
                          f"{index.texte_page(r['pdf'], r['page'])}")
            if len(pages) >= k:
                break
        return "\n\n---\n\n".join(sortie) or "Aucun passage trouvé."

    @tool
    def rechercher_figures(requete: str = "", utiliser_photo: bool = False, k: int = 3) -> str:
        """Recherche des figures/pictogrammes dans les manuels.
        - utiliser_photo=true : compare la photo jointe par le client aux figures (similarité visuelle CLIP) ;
        - sinon : recherche par description textuelle (ex. 'paper jam pictogram')."""
        if utiliser_photo:
            if photo is None:
                return "Aucune photo jointe ou référence d'image inconnue."
            resultats = index.rechercher(image=photo, type_resultat="image", k=k)
        elif requete:
            resultats = index.rechercher(texte=requete, type_resultat="image", k=k)
        else:
            return "Fournir une requête ou utiliser_photo=true."
        for r in resultats:
            _note(r)
        return "\n".join(f"[{r['pdf']} – page {r['page']} – similarité {r['similarite']}] "
                         f"{r['legende'] or r['contenu']} (fichier : {r['chemin']})" for r in resultats)

    agent = create_agent(llm or config.get_llm(), [rechercher_figures, rechercher_passages],
                         system_prompt=PROMPT_AGENT_RAG)
    texte = f"Question du client : {question}"
    contenu = [{"type": "text", "text": texte}]
    if photo is not None:
        contenu[0]["text"] += f"\nUne photo de l'appareil est jointe (référence {image_ref})."
        contenu.append({"type": "image_url", "image_url": _data_uri(photo)})
    elif image_ref:
        contenu[0]["text"] += f"\n(Référence d'image « {image_ref} » introuvable.)"

    resultat = agent.invoke({"messages": [HumanMessage(content=contenu)]}, {"recursion_limit": 16})
    reponse = resultat["messages"][-1].content
    return {
        "reponse": reponse if isinstance(reponse, str) else json.dumps(reponse, ensure_ascii=False),
        "sources": list(sources.values()),
        "figures": [s["chemin"] for s in sources.values() if s["type"] == "image"],
        "image_ref_resolue": str(photo) if photo else None,
    }
