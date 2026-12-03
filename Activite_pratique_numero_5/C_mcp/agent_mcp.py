"""Agent LangChain (create_agent, basé sur LangGraph) qui utilise le serveur MCP via streamable-http.

Prérequis : serveur lancé (python C_mcp/mcp_server.py) et Ollama démarré.
Lancer :
    python C_mcp/agent_mcp.py
"""
import asyncio
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
MCP_URL = os.getenv("MCP_DEMO_URL", "http://localhost:8000/mcp")


async def main():
    # 1) Client MCP : découverte des tools exposés par le serveur
    client = MultiServerMCPClient({"employes": {"url": MCP_URL, "transport": "streamable_http"}})
    tools = await client.get_tools()
    print("Tools MCP découverts :")
    for t in tools:
        print(f"  • {t.name} : {t.description.splitlines()[0]}")

    # 2) Agent : LLM local + tools MCP + mémoire
    llm = ChatOllama(model=os.getenv("LLM_MODEL", "qwen3.5:9b"), temperature=0, reasoning=False)
    agent = create_agent(llm, tools, checkpointer=InMemorySaver(), system_prompt=(
        "Tu es l'assistant RH. Utilise les tools MCP pour répondre aux questions sur les employés. "
        "Réponds en français. N'invente aucune donnée."))
    config = {"configurable": {"thread_id": "rh-1"}}

    print("\nPosez vos questions (ex. 'Quel est le salaire de Salma ?', 'Qui travaille en Data & IA ?'). 'q' pour quitter.")
    while True:
        question = input("\n👤 > ").strip()
        if question.lower() in {"q", "quit", "exit"}:
            break
        etat = await agent.aget_state(config)
        avant = len(etat.values.get("messages", [])) if etat.values else 0
        res = await agent.ainvoke({"messages": [{"role": "user", "content": question}]}, config)
        for m in res["messages"][avant:]:      # uniquement les messages de ce tour
            if isinstance(m, AIMessage) and m.tool_calls:
                for tc in m.tool_calls:
                    print(f"   🔧 appel MCP : {tc['name']}({tc['args']})")
            elif isinstance(m, ToolMessage):
                print(f"   👁️ résultat : {str(m.content)[:200]}")
        print(f"🤖 {res['messages'][-1].content}")


if __name__ == "__main__":
    asyncio.run(main())
