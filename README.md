# 🧠 Agentic RAG Assistant with LangGraph & Llama 3.1 

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://rag-agent-01.streamlit.app/)


![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-orange?style=for-the-badge)
![Llama 3](https://img.shields.io/badge/Model-Llama_3.1--8B-blueviolet?style=for-the-badge)

A production-grade Retrieval-Augmented Generation (RAG) assistant designed to answer technical questions from PDF documentation. 

Instead of a naive "Retrieve-Then-Generate" chain, this project implements a **Stateful Agentic Workflow** using **LangGraph**. It features active self-correction, query transformation, and strict data isolation for multi-document sessions.

## 🛜​ Live Demo & Usage
You can test the full functionality immediately in your browser. No API key or installation required.
👉 **[Click here to open the Live App](https://rag-agent-01.streamlit.app)**

*(Note: The demo runs on Groq's Free Tier. If you encounter a rate limit error, please wait a minute and try again.)*

## 🚀 Key Architectural Features

*   **⚡ LangGraph State Machine:** Moves beyond rigid chains to a cyclic graph architecture, allowing for decision-making steps (e.g., "Is this document relevant?").
*   **🔄 Query Transformation:** Implements a "Rewriter Node" that reformulates user questions based on chat history (resolving coreferences like "it" or "that") before retrieval.
*   **✅ Self-Reflection (Relevance Grading):** A dedicated evaluation step filters out irrelevant retrieved chunks (e.g., bibliography noise) to prevent hallucinations.
*   **🛡️ Strict Context Isolation:** Uses unique session IDs to ensure user-uploaded documents are kept effectively in-memory and isolated from the default knowledge base.
*   **📚 Precise Citations:** Delivers transparent answers with direct references to source files and page numbers.

## 🛠️ Technical Stack

*   **Orchestration:** LangGraph, LangChain
*   **LLM:** Llama 3.1 (llama-3.1-8b-instant) (via Groq LPU for low latency)
*   **Vector Database:** ChromaDB (Persisted & In-Memory)
*   **Embedding Model:** HuggingFace `all-MiniLM-L6-v2`
*   **Preprocessing:** Custom Regex cleaning for PDF artifact removal (hyphenation repair).
*   **Interface:** Streamlit

## 📂 Repository Structure

```bash
├── app.py              # Frontend application (Streamlit)
├── rag_engine.py       # Core Logic (Graph definition, Nodes, Retrieval)
├── data/               # Default knowledge base (Source PDFs)
├── requirements.txt    # Python dependencies
├── Dockerfile          # Containerization for deployment
└── vectorstore/        # (Generated) Local vector index artifacts
```

## 🔧 Installation & Usage
**Prerequisite:** You need a [Groq API Key.](https://console.groq.com/keys) It has a very generous free tier. 
### Option 1: Docker (Recommended)
```bash
docker build -t rag-agent .
docker run -p 8501:8501 -e GROQ_API_KEY="your_api_key_here" rag-agent
```

Then visit `http://localhost:8501`

### Option 2: Local Development
1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/mcafier/rag-agent.git
    cd rag-agent
    ```

2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configure API Key:**
    Create a file named `.env` in the root folder and add your Groq API key:
    ```text
    GROQ_API_KEY=gsk_your_key_here
    ```

4.  **Run the Application:**
    ```bash
    streamlit run app.py
    ```