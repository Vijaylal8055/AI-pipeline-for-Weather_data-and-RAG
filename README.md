🤖 AI Agentic Pipeline – Weather + PDF RAG

This project implements a simple yet complete AI agentic pipeline using LangChain, LangGraph, LangSmith, Qdrant, and Streamlit.
It demonstrates agent routing, Retrieval-Augmented Generation (RAG), embeddings, vector databases, unit testing, and LLM observability.

📌 Objective

Develop an AI pipeline that:

Fetches real-time weather data using the OpenWeatherMap API

Answers questions from a PDF document using RAG

Uses LangGraph to implement agentic decision-making

Generates and stores embeddings in a vector database (Qdrant)

Implements RAG-based retrieval over stored information

Evaluates LLM responses using LangSmith

Provides a Streamlit chat interface

Includes unit tests with results

🧠 System Architecture
User (Streamlit Chat UI)
        |
        v
LangGraph Decision Node
        |
        +----------------------+
        |                      |
 Weather API Node         PDF RAG Node
 (OpenWeatherMap)        (Qdrant Vector DB)
        |                      |
        +----------+-----------+
                   |
             LLM Processing
                   |
        Store Response Embeddings
                   |
              Qdrant Vector DB
                   |
           RAG on Stored Answers
                   |
           LangSmith Evaluation

🛠 Tech Stack
Component	Technology
Agent Framework	LangGraph
LLM Orchestration	LangChain
Evaluation & Tracing	LangSmith
Vector Database	Qdrant
Embeddings	HuggingFace (local, free)
Weather API	OpenWeatherMap
UI	Streamlit
Language	Python
📂 Project Structure
.
├── app.py                 # Main application
├── document.pdf           # Knowledge source for RAG
├── requirements.txt
├── .env                   # API keys (not committed)
├── README.md
└── tests/
    ├── conftest.py
    ├── test_weather.py
    ├── test_rag.py
    └── test_llm.py

⚙️ Setup Instructions
1️⃣ Clone the Repository
git clone <repo-url>
cd ai-agent-assignment

2️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate   # Windows

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Configure Environment Variables

Create a .env file:

OPENAI_API_KEY=sk-xxxx
OPENWEATHER_API_KEY=xxxx
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=ai-agent-assignment
LANGCHAIN_API_KEY=ls-xxxx


⚠️ The .env file is excluded via .gitignore

5️⃣ Run the Application
streamlit run app.py

💬 Example Queries
Weather

What’s the weather in Bangalore?

Tell me the weather in Delhi

PDF RAG

Explain artificial intelligence from the document

What does the PDF say about RAG?

🧩 Implementation Details
🔹 Agentic Routing (LangGraph)

A decision node classifies user queries as weather or pdf

Conditional edges route execution accordingly

🔹 Weather API Node

Fetches real-time data from OpenWeatherMap

Robust city extraction using regex

Graceful error handling and fallback responses

🔹 PDF RAG Pipeline

PDF loaded via PyPDFLoader

Text split using RecursiveCharacterTextSplitter

Embedded using local HuggingFace embeddings

Stored and retrieved via Qdrant

🔹 Embeddings & Vector Store

Model: sentence-transformers/all-MiniLM-L6-v2

Vector size: 384

Two collections:

PDF knowledge

Stored LLM responses (memory)

🔹 LLM Processing

Uses GPT-4o-mini via LangChain

Answers are strictly grounded in retrieved context

🔍 LangSmith Evaluation

LangSmith tracing is enabled using environment variables.

What Is Evaluated

Agent routing decisions

Prompt → response flow

Token usage and latency

LLM response quality

How to View Logs

Visit https://smith.langchain.com

Select project: ai-agent-assignment

Inspect individual traces for each query

📸 Screenshots (to be attached in submission)

Agent decision trace

LLM response evaluation view

Token usage & latency view

🧪 Unit Tests

Unit tests validate:

Weather API handling and error cases

PDF retrieval logic

LLM response generation

Run Tests
pytest tests/

✅ Test Results (Actual Output)
================================================= test session starts =================================================
platform win32 -- Python 3.12.2
collected 3 items

tests/test_llm.py .                               [33%]
tests/test_rag.py .                               [66%]
tests/test_weather.py .                           [100%]

3 passed, 3 warnings in 14.43s

Notes on Warnings

Warnings are related to LangChain and protobuf deprecations

They do not affect application correctness or test validity

The implementation remains stable and assignment-safe

✅ Assignment Requirements Mapping
Requirement	Status
Agentic pipeline with LangGraph	✅
Weather API integration	✅
PDF RAG	✅
Embeddings & Vector DB	✅
RAG-based retrieval	✅
LangSmith evaluation	✅
Unit tests with results	✅
Streamlit UI	✅
Clean modular code	✅
🏁 Conclusion

This project demonstrates a production-style AI agent pipeline with:

Clear agent routing

Robust RAG implementation

Observability via LangSmith

Clean, testable architecture

It aligns with real-world GenAI system design practices and fulfills all assignment requirements.

👤 Author

Vijaylal