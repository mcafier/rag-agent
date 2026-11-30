import logging
import os
import uuid
from pathlib import Path
from typing import TypedDict, List
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field # Needed for structured output
from langchain_core.output_parsers import JsonOutputParser

from indexing import EMBEDDING_MODEL, build_index, load_chunks


load_dotenv()
logger = logging.getLogger(__name__)

# --- CONFIG ---
LLM_MODEL = "openai/gpt-oss-20b"
DEFAULT_DB_PATH = "./vectorstore"
DEFAULT_DATA_DIR = "data"

# --- STATE DEFINITION ---
class AgentState(TypedDict):
    question: str
    chat_history: List[BaseMessage]
    documents: List[Document]
    answer: str
    grader_errors: int  # grader calls that failed; those documents were kept

# --- ENGINE CLASS ---
class RAGEngine:
    def __init__(self, default_db_path: str = DEFAULT_DB_PATH):
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.llm = ChatGroq(model=LLM_MODEL)

        # The default index is shared by all sessions and never modified.
        # On a fresh deployment the vectorstore/ folder is absent (it is
        # gitignored), so rebuild it from the PDFs in data/.
        if os.path.exists(default_db_path):
            self.default_db = Chroma(
                persist_directory=default_db_path,
                embedding_function=self.embeddings,
            )
        else:
            pdfs = sorted(str(p) for p in Path(DEFAULT_DATA_DIR).glob("*.pdf"))
            self.default_db = (
                build_index(pdfs, default_db_path, self.embeddings) if pdfs else None
            )

    def index_user_files(self, files_info: List[tuple], db: Chroma | None = None):
        """Index (path, original_name) PDFs into a per-session store.

        Pass the session's existing store to append to it; otherwise a new
        in-memory collection is created. Returns (store, number_of_chunks).
        """
        chunks = [
            chunk
            for path, name in files_info
            for chunk in load_chunks(path, source_name=name)
        ]
        if db is None:
            db = Chroma(
                collection_name=f"user_session_{uuid.uuid4()}",
                embedding_function=self.embeddings,
            )
        db.add_documents(chunks)
        return db, len(chunks)

    def drop_user_index(self, db: Chroma | None):
        """Free a session's in-memory collection."""
        if db is not None:
            db.delete_collection()

    # --- NODES ---
    def retrieve_node(self, state: AgentState, config: RunnableConfig):
        # The store is chosen per call: the session's own, else the default.
        db = config["configurable"].get("db") or self.default_db
        if db is None:
            raise ValueError("No vector store available.")
        documents = db.as_retriever(search_kwargs={"k": 4}).invoke(state["question"])
        return {"documents": documents}
    
    # --- NEW NODE: QUERY TRANSFORMATION ---
    def transform_query_node(self, state: AgentState):
        """
        Rewrites the user's question to be standalone based on chat history.
        If history is empty, it just passes the original question.
        """
        question = state["question"]
        history = state.get("chat_history", [])

        # Optimization: If no history, no need to rewrite!
        if not history:
            return {"question": question}

        # Prompt to rewrite the question
        template = """Given a chat history and the latest user question 
        which might reference context in the chat history, 
        formulate a standalone question which can be understood 
        without the chat history. 
        
        Do NOT answer the question, just reformulate it if needed 
        and otherwise return it as is.
        
        Chat History:
        {history}
        
        User Question: {question}
        
        Standalone Question:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | self.llm | StrOutputParser()
        
        history_str = "\n".join([f"{msg.type}: {msg.content}" for msg in history])
        
        rewritten_question = chain.invoke({
            "history": history_str,
            "question": question
        })
        
        # Determine if the rewrite was successful/necessary
        # Sometimes LLMs get chatty, but StrOutputParser usually handles this well
        return {"question": rewritten_question}
    
     # --- NEW: Relevance Grader Logic ---
    def grade_documents_node(self, state: AgentState):
        """
        Determines whether the retrieved documents are relevant to the question.
        Filters out irrelevant documents.
        """
        question = state["question"]
        documents = state["documents"]
        
        # 1. Define the structure for the output
        class Grade(BaseModel):
            binary_score: str = Field(description="Relevance score 'yes' or 'no'")

        # 2. Setup the Parser (Standard JSON parsing)
        parser = JsonOutputParser(pydantic_object=Grade)

        # 3. Define the Prompt
        # We explicitly ask for JSON and inject the format instructions
        prompt = ChatPromptTemplate.from_template(
            """You are a grader assessing relevance of a retrieved document to a user question. 
            
            Retrieved document: 
            {document}
            
            User Question: 
            {question}
            
            If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. 
            
            You must return a valid JSON object with a single key 'binary_score' set to 'yes' or 'no'.
            Do not add any explanation or preamble.
            
            {format_instructions}"""
        )

        # 4. Build the Chain
        # We feed the format instructions into the prompt automatically
        chain = prompt | self.llm | parser

        filtered_docs = []
        grader_errors = 0
        for doc in documents:
            try:
                # Run the grader on each document
                score_object = chain.invoke({
                    "question": question, 
                    "document": doc.page_content,
                    "format_instructions": parser.get_format_instructions()
                })
                
                grade = score_object["binary_score"]
                
                if grade.lower() == "yes":
                    filtered_docs.append(doc)
                else:
                    continue # Discard irrelevant docs
            except Exception as e:
                # Fail open: keep the document so a rate limit or a malformed
                # reply doesn't empty the context. The count is returned so
                # evaluation runs can detect a grader that silently did nothing.
                logger.warning("Grader call failed, keeping document: %s", e)
                grader_errors += 1
                filtered_docs.append(doc)

        return {"documents": filtered_docs, "grader_errors": grader_errors}


    def generate_node(self, state: AgentState):
        question = state["question"]
        documents = state["documents"]
        history = state.get("chat_history", [])
        
        # --- Fallback if Grader killed everything ---
        if not documents:
            return {
                "answer": "I could not find any relevant information in the provided document to answer your question."
            }

        context_text = "\n\n".join([doc.page_content for doc in documents])
        
        template = """You are a technical assistant. Use the context below to answer.
        If the answer is not in the context, say that you don't know.

        IMPORTANT: Ignore the bibliography/references section if retrieved. 
        Focus on the main text (Abstract, Introduction, Methods, Conclusion).
        
        Context:
        {context}
        
        Chat History:
        {history}
        
        Question: {question}
        
        Answer:"""
        
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | self.llm | StrOutputParser()
        
        history_str = "\n".join([f"{msg.type}: {msg.content}" for msg in history])
        
        response = chain.invoke({
            "context": context_text,
            "history": history_str,
            "question": question
        })
        
        return {"answer": response}

    def build_graph(self):
        workflow = StateGraph(AgentState)
        
        workflow.add_node("transform_query", self.transform_query_node)
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("grade_documents", self.grade_documents_node)
        workflow.add_node("generate", self.generate_node)
        
        workflow.set_entry_point("transform_query") # Start by rewriting
        workflow.add_edge("transform_query", "retrieve")
        workflow.add_edge("retrieve", "grade_documents") # Check relevance
        workflow.add_edge("grade_documents", "generate")
        workflow.add_edge("generate", END)
        
        return workflow.compile()