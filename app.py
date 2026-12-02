import os
import streamlit as st
import tempfile
from langchain_core.messages import HumanMessage, AIMessage

from rag_engine import RAGEngine

st.set_page_config(page_title="RAG Portfolio", layout="wide")

# --- INITIAL SETUP ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# This session's own index (None = use the shared default knowledge base).
# It lives in session_state, not on the cached engine, so uploads are never
# visible to other visitors.
if "user_db" not in st.session_state:
    st.session_state.user_db = None

# Track a key for the file uploader to allow resetting it
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

@st.cache_resource
def get_engine():
    return RAGEngine()

@st.cache_resource
def get_graph():
    return get_engine().build_graph()

engine = get_engine()
graph = get_graph()

# --- SIDEBAR ---
with st.sidebar:
    st.header("🗂️ Knowledge Base")
    
    uploaded_files = st.file_uploader(
        "Upload PDF(s)", 
        type="pdf", 
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}"
    )
    
    if uploaded_files:
        if st.button("Process Documents"):
            with st.spinner("Indexing documents..."):
                files_to_process = []
                try:
                    for uploaded_file in uploaded_files:
                        # PyPDFLoader needs a path on disk
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(uploaded_file.getvalue())
                            files_to_process.append((tmp.name, uploaded_file.name))

                    st.session_state.user_db, num_chunks = engine.index_user_files(
                        files_to_process, st.session_state.user_db
                    )
                finally:
                    for path, _ in files_to_process:
                        os.remove(path)

                st.session_state.chat_history = [] 
                st.success(f"Added {len(files_to_process)} files ({num_chunks} chunks)!")
    
    # Clear Button
    if st.button("Clear User Context / Reset"):
        st.info("Reset to default knowledge base.")
        # 1. Free this session's index
        engine.drop_user_index(st.session_state.user_db)
        st.session_state.user_db = None
        # 2. Reset Chat History
        st.session_state.chat_history = []
        # 3. Reset Uploader Widget (by changing its key)
        st.session_state.uploader_key += 1
        # 4. Force Rerun to update UI immediately
        st.rerun()


# --- MAIN UI ---
st.title("📘 RAG Technical Assistant")

# Context Indicator
if st.session_state.user_db is None:
    st.info("ℹ️ **Demo Mode:** Answering based on six open-access papers on computational pathology (see data/SOURCES.md).")
else:
    st.warning("⚠️ **Custom Mode:** Answering based on your uploaded document.")

# Chat Display
for msg in st.session_state.chat_history:
    type_str = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(type_str):
        st.markdown(msg.content)

# Input Area
user_input = st.chat_input("Ask a question...")

if user_input:
    st.session_state.chat_history.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            inputs = {
                "question": user_input,
                "chat_history": st.session_state.chat_history[:-1]
            }
            
            result = graph.invoke(
                inputs, config={"configurable": {"db": st.session_state.user_db}}
            )
            answer = result["answer"]
            source_docs = result["documents"]
            
            st.markdown(answer)
            
            # Sources Expander
            if source_docs: # In case the Grader eliminated all sources, don't display sources
                with st.expander("📚 View Sources"):
                    for i, doc in enumerate(source_docs):
                        page = doc.metadata.get("page", "Unknown")
                        source = os.path.basename(doc.metadata.get("source", "Uploaded File"))
                        st.markdown(f"**Ref {i+1}:** {source} (Page {page})")
                        st.caption(doc.page_content[:200] + "...")
                
            st.session_state.chat_history.append(AIMessage(content=answer))