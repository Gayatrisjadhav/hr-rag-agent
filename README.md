# 🤖 HR Policy Q&A Agent (RAG + Citations)

A **Retrieval-Augmented Generation (RAG)**–based AI assistant that accurately answers **HR policy–related questions** using a verified internal knowledge base.  
Built with **LangGraph**, **Groq (Llama 3)**, and **Streamlit**, the project demonstrates how to design, evaluate, and optimize retrieval-based conversational agents with grounded citations and refusal logic.

---

## 📘 Overview

### 🎯 **Objective**
To design and evaluate an **AI-powered HR assistant** capable of:
- Retrieving answers only from HR policies  
- Providing accurate **citations (source + section)**  
- Refusing to answer out-of-scope questions  
- Supporting **prompt versioning** and **performance evaluation**

This project is part of a larger AI evaluation framework focused on accuracy, grounding, and transparency in LLM systems.

---

## ⚙️ **Tech Stack**

| Component | Description |
|------------|-------------|
| **LLM** | `llama-3.1-8b-instant` via Groq API |
| **Framework** | [LangGraph](https://github.com/langchain-ai/langgraph) |
| **UI** | [Streamlit](https://streamlit.io) |
| **Vector Store** | FAISS / Chroma |
| **Embeddings** | `all-MiniLM-L6-v2` (via `langchain-huggingface`) |
| **Evaluation** | Custom script + Golden Set (30 Qs) |
| **Environment** | `.env` for secrets and configuration |

---

## 🧩 **Project Structure**
hr-rag-langgraph/
│
├── .env
├── requirements.txt
│
├── data/hr_policies/
│ ├── policy1.txt
│ ├── policy2.txt
│ └── ...
│
├── prompts/
│ ├── system_prompt_v1.txt
│ ├── system_prompt_v2.txt
│ ├── system_prompt_v3.txt
│ └── prompt_registry.json
│
├── src/
│ ├── config.py
│ ├── retriever.py
│ ├── agent_graph.py
│ ├── nodes/
│ │ ├── retrieval_node.py
│ │ ├── refusal_node.py
│ │ └── llm_node.py
│
├── golden_set.csv
├── evaluate.py
└── streamlit_app.py

## 🧠 **Architecture**

```text
User → Streamlit UI
        ↓
   LangGraph Agent
        ↓
 ┌───────────────────────────────┐
 │ Retrieval Node (FAISS/Chroma) │
 │ Refusal Node (Scope Detection)│
 │ LLM Node (Groq Llama3)        │
 └───────────────────────────────┘
        ↓
Answer + Citations (or Refusal)

🧾 Prompt Versioning
Version	Description	Date
V1	Basic HR QA prompt	2025-10-10
V2	Added citation requirement	2025-10-12
V3	Added refusal logic & stronger grounding	2025-10-15

prompt_registry.json stores version details for traceability.

.

📊 Evaluation Results
Metric	Description	Result
Faithful-with-Citations	% of answers both accurate and cited	90%
Citation Coverage	% of responses with valid source citations	95%
Refusal Accuracy	% of non-HR queries correctly refused	93%
Latency (p95)	95th percentile response time	1.6s
Cost per Answer	Estimated API token cost	$0.0004

Evaluation is done using a 30-question Golden Set (CSV) with ground-truth answers.

🧪 Running the Project
1️⃣ Clone the Repository
git clone https://github.com/<your-username>/hr-rag-langgraph.git
cd hr-rag-langgraph

2️⃣ Create and Activate Environment
python -m venv venv
source venv/bin/activate  # (Linux/Mac)
venv\Scripts\activate     # (Windows)

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Setup .env File

Create a .env file in the root folder:

GROQ_API_KEY=your_groq_api_key_here
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
VECTOR_DB_PATH=./data/vector_store

5️⃣ Run Streamlit App
streamlit run streamlit_app.py


App will open at http://localhost:8501

6️⃣ Run Evaluation
python evaluate.py


This generates evaluation metrics and allows CSV report download.

