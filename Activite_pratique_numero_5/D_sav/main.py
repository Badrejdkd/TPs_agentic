"""Démonstration du SAV multi-agents sur les deux exemples du sujet.

Prérequis :
    1) Ollama démarré avec qwen3.5:9b
    2) Serveur MCP lancé dans un autre terminal :  python -m D_sav.serveur_mcp_docs
Lancer :
    python -m D_sav.main
"""
import asyncio

from agentic_ai_tp.D_sav.orchestrateur import construire_graphe, traiter_demande

EXEMPLES = [
    {"titre": "Exemple 1 — Assistance documentaire",
     "demande": "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?",
     "image_ref": "img_px200_01", "categorie": "documentation", "agent": "agent_documentaire"},
    {"titre": "Exemple 2 — Vérification de garantie",
     "demande": "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.",
     "image_ref": None, "categorie": "garantie", "agent": "agent_garantie"},
]


async def main():
    graphe = construire_graphe()
    for ex in EXEMPLES:
        print("\n" + "=" * 100 + f"\n{ex['titre']}\nClient : {ex['demande']}"
              + (f"\nPhoto : {ex['image_ref']}" if ex["image_ref"] else "") + "\n" + "-" * 100)
        etat = await traiter_demande(graphe, ex["demande"], ex["image_ref"])
        ok = etat.get("categorie") == ex["categorie"] and etat.get("agent") == ex["agent"]
        print("-" * 100)
        print(f"Parcours : {' → '.join(etat['parcours'])} → FIN")
        print(f"Catégorie : {etat.get('categorie')} (attendue : {ex['categorie']}) · "
              f"Agent : {etat.get('agent')} (attendu : {ex['agent']})  {'✅' if ok else '❌'}")
        print(f"\nRÉPONSE FINALE :\n{etat.get('reponse_finale')}")


if __name__ == "__main__":
    asyncio.run(main())
