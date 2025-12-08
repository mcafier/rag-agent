import os
from typing import TypedDict, List
from dotenv import load_dotenv
import uuid
import re

from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langgraph.graph import StateGraph, END
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field # Needed for structured output
from langchain_core.output_parsers import JsonOutputParser


load_dotenv()

# --- CONFIG ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "llama-3.1-8b-instant"
DEFAULT_DB_PATH = "./vectorstore"

# --- STATE DEFINITION ---
class AgentState(TypedDict):
    question: str
    chat_history: List[BaseMessage]
    documents: List[Document] 
    answer: str

# --- ENGINE CLASS ---
class RAGEngine:
    def __init__(self, default_db_path: str = DEFAULT_DB_PATH):
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.llm = ChatGroq(model=LLM_MODEL)
        
        # 1. Load or Build Default Knowledge Base
        # This is CRITICAL for deployment. If the folder is missing (on the cloud), 
        # we rebuild it on the fly.
        if not os.path.exists(default_db_path):
            print("Default DB missing. Rebuilding...")
            if os.path.exists("data/cpumemory.pdf"): 
                from langchain_community.document_loaders import PyPDFLoader
                loader = PyPDFLoader("data/cpumemory.pdf")
                docs = loader.load()
                for doc in docs: 
                    doc.page_content = self._clean_text(doc.page_content)
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                splits = text_splitter.split_documents(docs)
                self.default_db = Chroma.from_documents(
                    documents=splits, 
                    embedding=self.embeddings, 
                    persist_directory=default_db_path
                )
            else:
                self.default_db = None
        else:
            self.default_db = Chroma(
                persist_directory=default_db_path, 
                embedding_function=self.embeddings
            )
            
        self.current_db = self.default_db

    def _clean_text(self, text: str) -> str:
        """
        Cleans PDF extraction artifacts.
        1. Joins hyphenated words split across lines (e.g., "moth-\nerboard" -> "motherboard")
        """
        # Fix hyphenated words at line breaks
        text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
        
        return text.strip()
    
    

    def process_user_files(self, files_info: List[tuple]) -> int:
        """
        Processes a LIST of user files (path, original_name).
        """
        all_splits = []
        
        for file_path, original_name in files_info:
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            
            for doc in docs:
                doc.page_content = self._clean_text(doc.page_content)
                doc.metadata["source"] = original_name
                
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, 
                chunk_overlap=200,
                separators=["\n\n", "\n", " ", ""]
            )
            all_splits.extend(text_splitter.split_documents(docs))
        
        # Logic: 
        # If we are currently using the default DB, start a NEW fresh session.
        # If we are already using a custom DB (user added files previously), append to it.
        if self.current_db == self.default_db:
            # This forces Chroma to create a brand new empty bucket
            new_collection_name = f"user_session_{uuid.uuid4()}"
            self.current_db = Chroma.from_documents(
                documents=all_splits,
                embedding=self.embeddings, 
                collection_name=new_collection_name
            )
        else:
            self.current_db.add_documents(all_splits)
            
        return len(all_splits)

    def clear_user_context(self):
        """Resets to default without reloading the page."""
        self.current_db = self.default_db

    def get_retriever(self):
        if not self.current_db:
            raise ValueError("No Vector Store initialized.")
        return self.current_db.as_retriever(search_kwargs={"k": 4})

    # --- NODES ---
    def retrieve_node(self, state: AgentState):
        question = state["question"]
        retriever = self.get_retriever()
        documents = retriever.invoke(question)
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
                # Fallback: If JSON parsing fails (rare), assume relevant to be safe
                # or print error for debugging.
                print(f"Grading error: {e}")
                filtered_docs.append(doc)
        
        return {"documents": filtered_docs}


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