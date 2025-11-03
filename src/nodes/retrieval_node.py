from src.retriever import Retriever

retriever = Retriever()

def retrieval_node(state):
    question = state["question"]
    results = retriever.retrieve(question)
    context = "\n".join([r.page_content for r in results])
    state["context"] = context
    state["refuse"] = False
    return state
