# app.py
# ------------------------------------------------------------
# AI Agentic Pipeline: Weather + PDF RAG
# LangChain | LangGraph | LangSmith | Qdrant | Streamlit
# ------------------------------------------------------------

import os
import re
import requests
from uuid import uuid4
from typing import TypedDict

import streamlit as st
from dotenv import load_dotenv

# LangChain Core
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# LLM
from langchain_openai import ChatOpenAI

# FREE Local Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

# PDF handling
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vector DB
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

# LangGraph
from langgraph.graph import StateGraph, END

# ------------------------------------------------------------
# ENV
# ------------------------------------------------------------
load_dotenv()

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

# LangSmith tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "ai-agent-assignment"

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
PDF_PATH = "document.pdf"
LLM_MODEL = "gpt-4o-mini"

PDF_COLLECTION = "pdf_docs"
MEMORY_COLLECTION = "memory_docs"

# ------------------------------------------------------------
# MODELS
# ------------------------------------------------------------
llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ------------------------------------------------------------
# VECTOR STORES
# ------------------------------------------------------------
def build_pdf_vectorstore(pdf_path: str):
    if not os.path.exists(pdf_path):
        st.error("❌ PDF file not found.")
        st.stop()

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(docs)

    client = QdrantClient(":memory:")

    client.create_collection(
        collection_name=PDF_COLLECTION,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE)
    )

    store = QdrantVectorStore(
        client=client,
        collection_name=PDF_COLLECTION,
        embedding=embeddings
    )

    store.add_documents(chunks)
    return store

pdf_store = build_pdf_vectorstore(PDF_PATH)
pdf_retriever = pdf_store.as_retriever(search_kwargs={"k": 4})

# Memory store
memory_client = QdrantClient(":memory:")
memory_client.create_collection(
    collection_name=MEMORY_COLLECTION,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)

memory_store = QdrantVectorStore(
    client=memory_client,
    collection_name=MEMORY_COLLECTION,
    embedding=embeddings
)

# ------------------------------------------------------------
# LANGGRAPH STATE
# ------------------------------------------------------------
class AgentState(TypedDict):
    query: str
    route: str
    data: str
    response: str

# ------------------------------------------------------------
# NODES
# ------------------------------------------------------------
def decision_node(state: AgentState):
    prompt = ChatPromptTemplate.from_template(
        """Classify the query strictly as:
        - weather
        - pdf

        Query: {query}
        Answer:"""
    )
    chain = prompt | llm | StrOutputParser()
    route = chain.invoke({"query": state["query"]}).lower()
    return {"route": "weather" if "weather" in route else "pdf"}

def weather_node(state: AgentState):
    # READ ENV AT RUNTIME (important for tests)
    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return {"data": "Weather API key missing."}

    query = state["query"].lower()
    city = "London"

    match = re.search(r"weather\s+(in\s+)?([a-zA-Z\s]+)", query)
    if match:
        city = match.group(2).strip().title()

    url = (
        "https://api.openweathermap.org/data/2.5/weather"
        f"?q={city}&appid={api_key}&units=metric"
    )

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        w = response.json()

        data = (
            f"🌍 **Weather in {w['name']}**\n"
            f"- 🌡 Temperature: {w['main']['temp']}°C\n"
            f"- ☁ Condition: {w['weather'][0]['description'].title()}\n"
            f"- 💧 Humidity: {w['main']['humidity']}%\n"
            f"- 🌬 Wind Speed: {w['wind']['speed']} m/s"
        )
    except Exception:
        data = f"Unable to fetch weather for '{city}'."

    return {"data": data}


def pdf_node(state: AgentState):
    docs = pdf_retriever.invoke(state["query"])
    if not docs:
        return {"data": "No relevant information found in the PDF."}
    return {"data": "\n\n".join(d.page_content for d in docs)}

def llm_node(state: AgentState):
    prompt = ChatPromptTemplate.from_template(
        """Answer the question using ONLY the data below.

        Question: {query}
        Data:
        {data}

        Answer:"""
    )
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke(state)
    return {"response": response}

def store_node(state: AgentState):
    doc = Document(
        page_content=state["response"],
        metadata={"query": state["query"], "route": state["route"]}
    )
    memory_store.add_documents([doc], ids=[str(uuid4())])
    return state

# ------------------------------------------------------------
# GRAPH
# ------------------------------------------------------------
graph = StateGraph(AgentState)

graph.add_node("decide", decision_node)
graph.add_node("weather", weather_node)
graph.add_node("pdf", pdf_node)
graph.add_node("llm", llm_node)
graph.add_node("store", store_node)

graph.set_entry_point("decide")

graph.add_conditional_edges(
    "decide",
    lambda s: "weather" if s["route"] == "weather" else "pdf",
    {"weather": "weather", "pdf": "pdf"}
)

graph.add_edge("weather", "llm")
graph.add_edge("pdf", "llm")
graph.add_edge("llm", "store")
graph.add_edge("store", END)

agent = graph.compile()

# ------------------------------------------------------------
# STREAMLIT UI
# ------------------------------------------------------------
st.set_page_config(page_title="AI Agent Assignment", layout="centered")
st.title("🤖 AI Agent: Weather + PDF RAG")

if prompt := st.chat_input("Ask about weather or the PDF"):
    with st.spinner("Thinking..."):
        result = agent.invoke({"query": prompt})
        st.markdown(result["response"])
