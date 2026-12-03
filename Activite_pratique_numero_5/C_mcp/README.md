# Partie C – MCP (Model Context Protocol)

```
             streamable-http (http://localhost:8000/mcp)
┌──────────────────┐   ┌───────────────────────────────┐
│ MCP Inspector    │──►│                               │
├──────────────────┤   │  mcp_server.py (FastMCP)      │
│ agent_mcp.py     │──►│   • obtenir_info_employe(nom) │
│ (LangChain)      │   │   • lister_employes(dept)     │
├──────────────────┤   │                               │
│ Agent n8n        │──►│                               │
└──────────────────┘   └───────────────────────────────┘
```

## 1. Lancer le serveur MCP
```powershell
python C_mcp/mcp_server.py
```

## 2. Tester avec MCP Inspector (nécessite Node.js)
```powershell
npx @modelcontextprotocol/inspector
```
1. Le navigateur s'ouvre sur http://localhost:6274. S'il demande un jeton, utilise l'URL complète affichée dans le terminal, qui contient `MCP_PROXY_AUTH_TOKEN`.
2. Règle **Transport Type** sur `Streamable HTTP` et **URL** sur `http://localhost:8000/mcp`, puis clique sur **Connect**.
3. Onglet **Tools**, puis **List Tools** : les 2 tools apparaissent. Choisis `obtenir_info_employe`, saisis `nom = Salma`, puis clique sur **Run Tool**.

## 3. Agent LangChain client MCP
```powershell
python C_mcp/agent_mcp.py
```
Exemples de questions : « Quel est le poste de Hassan ? », « Liste les employés du département Data & IA et donne leur salaire ».
Pour la deuxième, l'agent enchaîne `lister_employes`, puis `obtenir_info_employe` pour chaque personne.

## 4. Agent n8n client MCP
1. Lance n8n :
   ```powershell
   docker run -it --rm --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
   ```
   Ouvre ensuite http://localhost:5678.
2. **Workflows → Import from File**, puis choisis `n8n_workflow_mcp.json`.
3. Nœud **Ollama Chat Model** : crée un identifiant Ollama avec l'URL `http://host.docker.internal:11434`.
4. Nœud **MCP Client** : vérifie les réglages suivants :
   - Endpoint `http://host.docker.internal:8000/mcp`. Depuis Docker, `localhost` désigne le conteneur lui-même, pas ton PC.
   - Server Transport `HTTP Streamable`.
5. Clique sur **Open chat** et pose une question.

> Si l'import signale une version de nœud inconnue, recrée les 5 nœuds à la main (Chat Trigger → AI Agent, avec Ollama Chat Model, Simple Memory et MCP Client Tool branchés sur l'agent) en reprenant les mêmes paramètres.
