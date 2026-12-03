# Agentic AI – LangChain, LangGraph, MCP et projet de synthèse SAV

LLM local : **Qwen3.5 9B** via **Ollama** (multimodal, avec appels d'outils). Thème commun : le SAV de l'imprimante
**fictive** PrintNova **PX-200** (manuel dans `docs/`).

| Partie | Contenu | Où |
|---|---|---|
| **A – LangChain** | agent simple, mémoire, tools, DuckDuckGo / Tavily / PythonREPL, middlewares (dynamic_model, dynamic_prompt, erreurs d'outils, guardrails, HITL), chatbot RAG agentique | `A_langchain/A_langchain_agents.ipynb` |
| **B.1 – Bases LangGraph** | state, nœuds, arêtes, reducers, conditions, boucles, ReAct à la main, mémoire, streaming, interrupt, Command, sous-graphes | `B_langgraph/01_langgraph_bases.ipynb` |
| **B.2 – Agentic RAG** | graphe décider → récupérer → évaluer → réécrire → générer, LangGraph Studio, Streamlit | `B_langgraph/` |
| **C – MCP** | serveur MCP à 2 tools (streamable-http), MCP Inspector, agent LangChain client, agent n8n | `C_mcp/` |
| **D – Synthèse SAV** | orchestrateur LangGraph, agent documentaire (outil MCP `rag_multimodal` → agent RAG CLIP + Chroma), agent garantie (registre en lecture seule) | `D_sav/` |

## Installation (Windows, PowerShell, à la racine)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
copy .env.example .env

ollama pull qwen3.5:9b
ollama pull nomic-embed-text
```
Facultatif :
- une clé **Tavily** dans `.env` pour la partie A ;
- **Node.js** pour MCP Inspector (`npx`) ;
- **Docker** pour n8n.

## Lancement rapide
| Partie | Commande |
|---|---|
| A | ouvrir `A_langchain/A_langchain_agents.ipynb` (kernel `.venv`) |
| B.1 | ouvrir `B_langgraph/01_langgraph_bases.ipynb` |
| B.2 Studio | `cd B_langgraph` puis `langgraph dev` |
| B.2 Web | `cd B_langgraph` puis `streamlit run app_streamlit.py` |
| C serveur | `python C_mcp/mcp_server.py`, puis `npx @modelcontextprotocol/inspector` |
| C agent | `python C_mcp/agent_mcp.py` (voir `C_mcp/README.md` pour n8n) |
| D | terminal 1 : `python -m D_sav.serveur_mcp_docs` · terminal 2 : `python -m D_sav.main` |

Chaque partie a son propre README avec les détails (`B_langgraph/`, `C_mcp/`, `D_sav/`).

## Données fictives
Le manuel PX-200, la photo `img_px200_01` et le registre de garanties sont **inventés** pour le TP. Pour les régénérer :
`python D_sav/data/generer_donnees.py`.
Tu peux ajouter tes propres PDF dans `docs/` (parties A et B) ou dans `D_sav/data/manuels/` (partie D).
