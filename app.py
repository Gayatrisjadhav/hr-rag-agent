from fastapi import FastAPI
from pydantic import BaseModel
from src.agent_graph import build_hr_graph

app = FastAPI(
    title="HR Policy Q&A Agent",
    description="RAG-based HR Policy assistant using LangGraph + Groq + FastAPI",
    version="1.0"
)

graph = build_hr_graph()

class QueryRequest(BaseModel):
    question: str

@app.post("/ask")
async def ask_question(req: QueryRequest):
    output = graph.run({"question": req.question})
    return {
        "question": req.question,
        "answer": output.get("answer"),
        "refused": output.get("refused"),
        "retrieved_docs": [r[0] for r in output.get("retrieved", [])],
        "scores": [r[1] for r in output.get("retrieved", [])],
    }

@app.get("/")
def root():
    return {"message": "HR Policy Q&A Agent is running 🚀"}
