"""Interface web Streamlit du chatbot Agentic RAG (LangGraph).

Lancer (depuis B_langgraph/) :  streamlit run app_streamlit.py
"""
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from agentic_ai_tp.B_langgraph.agentic_rag.graph import construire_graphe

st.set_page_config(page_title="Chatbot Agentic RAG", page_icon="🤖", layout="centered")


@st.cache_resource(show_spinner="Chargement du graphe et de l'index…")
def charger_graphe():
    return construire_graphe(checkpointer=InMemorySaver())   # mémoire de conversation par thread_id


graphe = charger_graphe()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.historique = []

with st.sidebar:
    st.title("🤖 Agentic RAG")
    st.caption("LangGraph · Ollama · Chroma")
    st.markdown("**Graphe :** décider → récupérer → évaluer → (réécrire) → générer")
    if st.button("🗑️ Nouvelle conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.historique = []
        st.rerun()
    st.caption(f"thread_id : `{st.session_state.thread_id[:8]}`")
    try:
        st.image(graphe.get_graph().draw_mermaid_png(), caption="Graphe compilé")
    except Exception:
        pass

st.header("Chatbot documentaire (Agentic RAG)")
for role, texte, trace in st.session_state.historique:
    with st.chat_message(role):
        st.markdown(texte)
        if trace:
            with st.expander("🔍 Parcours de l'agent"):
                st.markdown("\n".join(trace))

question = st.chat_input("Ex. : Que signifie le pictogramme orange clignotant de la PX-200 ?")
if question:
    st.session_state.historique.append(("user", question, None))
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        trace, reponse = [], ""
        statut = st.status("L'agent réfléchit…", expanded=False)
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        for maj in graphe.stream({"messages": [HumanMessage(question)]}, config, stream_mode="updates"):
            for noeud, valeurs in maj.items():
                statut.write(f"**{noeud}**")
                for m in (valeurs or {}).get("messages", []):
                    if isinstance(m, AIMessage) and m.tool_calls:
                        trace.append(f"- **{noeud}** → appel `{m.tool_calls[0]['name']}({m.tool_calls[0]['args']})`")
                    elif isinstance(m, ToolMessage):
                        trace.append(f"- **{noeud}** → {len(m.content)} caractères récupérés")
                    elif isinstance(m, HumanMessage):
                        trace.append(f"- **{noeud}** → question réécrite : _{m.content}_")
                    elif isinstance(m, AIMessage):
                        reponse = m.content
                        trace.append(f"- **{noeud}** → réponse")
        statut.update(label="Terminé", state="complete")
        st.markdown(reponse)
        with st.expander("🔍 Parcours de l'agent"):
            st.markdown("\n".join(trace))
    st.session_state.historique.append(("assistant", reponse, trace))
