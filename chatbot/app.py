# app.py
import streamlit as st
from haystack.dataclasses import ChatMessage
from pipeline import create_chat_pipeline, generate_response

st.set_page_config(page_title="Chatbot Haystack", page_icon="🖥️")

#Título e descrição
st.title(":blue[Chatbot com Haystack]")
st.caption("Atividade 1 - Q&A simples com memória")
st.divider()
# Inicializa o histórico de mensagens
if "messages" not in st.session_state:
    st.session_state.messages = []
# Inicializa o pipeline uma vez
if "pipeline" not in st.session_state:
    with st.spinner("Carregando modelo..."):
        st.session_state.pipeline = create_chat_pipeline("google/flan-t5-large")
#Sistema de prompt e resposta com integração à IA
prompt = st.chat_input("Faça uma pergunta")
if prompt:
    user_message = ChatMessage.from_user(prompt)
    st.session_state.messages.append(user_message)
    st.chat_message("user").write(prompt)
    try:
        with st.spinner("Pensando..."):
            response = generate_response(st.session_state.pipeline, st.session_state.messages)
            ai_message = ChatMessage.from_assistant(response)
            st.session_state.messages.append(ai_message)
            st.chat_message("ai").write(response)
    except Exception as e:
        st.error(f"Erro ao gerar resposta: {e}")
msg = ChatMessage
#Sidebar com histórico de conversa
with st.sidebar:
    st.markdown("### **Histórico de conversa**")
    for msg in st.session_state.messages:
        if msg.is_from(ChatMessage.from_user):
            role = "user"
        else:
            role = "ai"
        st.chat_message(role).write(msg.text)
    
