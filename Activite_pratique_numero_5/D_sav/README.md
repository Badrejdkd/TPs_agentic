# Partie D – Synthèse : SAV multi-agents (LangGraph + MCP + RAG multimodal)

```
                       ┌──────────────────────────── LangGraph ────────────────────────────┐
 demande (+ image_ref) │  START ─► orchestrateur ─┬─► agent_documentaire ──┐               │
 ─────────────────────►│              ▲  │        │    (client MCP)        │               │
                       │              │  │        └─► agent_garantie ──────┤               │
                       │              └──┼─────────────(outil local)───────┘               │
                       │                 └─► END (dès que reponse_finale existe)            │
                       └──────────┬──────────────────────────────────┬─────────────────────┘
                     streamable-http                         lecture seule (SQLite mode=ro)
                                  ▼                                  ▼
            serveur_mcp_docs.py : outil rag_multimodal       registre_garantie.db
              └─ agent RAG (Qwen3.5 multimodal)
                   ├─ rechercher_figures  (CLIP image↔image / texte→image)
                   └─ rechercher_passages (CLIP texte → ChromaDB)
```

| Élément | Fichier |
|---|---|
| Orchestrateur, agents, état, graphe | `orchestrateur.py` |
| Outil distant `rag_multimodal` (serveur MCP) | `serveur_mcp_docs.py` |
| Agent RAG derrière l'outil | `rag_multimodal/agent_rag.py` |
| Index multimodal CLIP + ChromaDB (SHA-256) | `rag_multimodal/index.py` |
| Outil local `consulter_garantie` (lecture seule) | `outils_garantie.py` |
| Données fictives (manuel PX-200, photo, registre) | `data/` (régénérables avec `data/generer_donnees.py`) |
| Démo des 2 exemples du sujet | `main.py` |

## Lancer (depuis la racine du dépôt)
```powershell
# Terminal 1 : serveur MCP documentaire (indexe les manuels au démarrage)
python -m D_sav.serveur_mcp_docs

# Terminal 2 : les deux exemples du sujet
python -m D_sav.main
```
Résultat attendu :
- **Exemple 1** : parcours `orchestrateur → agent_documentaire → orchestrateur → FIN`, catégorie `documentation`. La réponse identifie le pictogramme (1), **bourrage papier**, et donne la procédure avec ses sources (pages et figures).
- **Exemple 2** : parcours `orchestrateur → agent_garantie → orchestrateur → FIN`, catégorie `garantie`. PX200-0042 a été acheté le 15/03/2025 avec une garantie de 24 mois : il est **sous garantie jusqu'au 15/03/2027**.

Autres numéros du registre pour tester : `PX200-0007` (garantie expirée), `PX200-0100` (prolongée de 12 mois), `PX200-9999` (absent du registre).

## Tester le serveur MCP seul
```powershell
npx @modelcontextprotocol/inspector
```
Choisis **Streamable HTTP** avec l'URL `http://localhost:8001/mcp`. Appelle l'outil `rag_multimodal` avec `question = "Que signifie ce pictogramme ?"` et `image_ref = "img_px200_01"`.

## LangGraph Studio
```powershell
cd D_sav
langgraph dev
```
Entrée du graphe `sav_orchestrateur` : `{"demande": "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042."}`. Le serveur MCP doit être lancé pour les demandes documentaires.
