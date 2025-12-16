import streamlit as st
from rag_pipeline import ask_question

st.title("📄 Company RAG Chatbot")

query = st.text_input("Ask your question")

if query:
    with st.spinner("Retrieving information..."):
        response = ask_question(query)
    st.success("Answer")
    st.write(response)
