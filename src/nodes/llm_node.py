from langchain_groq import ChatGroq
from src.config import GROQ_API_KEY
import os

llm = ChatGroq(model="llama-3.1-8b-instant", api_key=GROQ_API_KEY)

def llm_node(state):
    if state.get("refuse"):
        return state

    question = state["question"]
    context = state.get("context", "")
    prompt = f"""
    You are an HR policy assistant.
    Use only the context below to answer accurately and include citations like (Policy Name, Section).

    Context:
    {context}

    Question: {question}

    Answer:
    """
    try:
        response = llm.invoke([{"role": "user", "content": prompt}])
        state["answer"] = response.content
    except Exception as e:
        state["answer"] = f"⚠️ Error from model: {e}"

    return state
