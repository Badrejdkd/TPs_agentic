# Partie B – LangGraph

## B.1 Bases de LangGraph
Notebook `01_langgraph_bases.ipynb`. Il couvre les concepts suivants :
- l'état, les nœuds et les arêtes ;
- les reducers et le parallélisme ;
- les arêtes conditionnelles et les boucles ;
- un chatbot, puis un agent ReAct construit « à la main » ;
- la mémoire et le time-travel ;
- le streaming ;
- `interrupt` et `Command` ;
- les sous-graphes.

## B.2 Chatbot Agentic RAG
```
START ─► generer_requete_ou_repondre ──(réponse directe)──► END
              ▲          │ appel de l'outil
              │          ▼
   reecrire_question ◄─ recuperer ─► [évaluer : pertinent ?] ─► generer_reponse ─► END
```
- `agentic_rag/rag_index.py` : indexe les PDF de `../docs` (Chroma + embeddings `nomic-embed-text`).
- `agentic_rag/graph.py` : le graphe. La variable `graph` est exportée pour Studio, et `construire_graphe(checkpointer=...)` sert à l'application.

### Tester avec LangGraph Studio
```powershell
cd B_langgraph
langgraph dev
```
Studio s'ouvre dans le navigateur (`https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`), avec une connexion à un compte LangSmith gratuit. Choisis le graphe **agentic_rag**, puis envoie un message, par exemple `{"messages": [{"role": "user", "content": "Que signifie le pictogramme orange clignotant de la PX-200 ?"}]}`. Tu peux ensuite suivre l'exécution nœud par nœud, inspecter l'état et relancer depuis une étape.
Sous Safari ou Brave, si Studio n'arrive pas à se connecter au serveur local, utilise `langgraph dev --tunnel`.

### Interface Streamlit
```powershell
cd B_langgraph
streamlit run app_streamlit.py
```
