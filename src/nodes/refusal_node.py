def refusal_node(state):
    question = state["question"].lower()
    # Simple refusal rule
    if any(k in question for k in ["weather", "sports", "movie", "news", "ai model"]):
        state["refuse"] = True
        state["answer"] = "❌ Sorry, I can only answer HR policy–related questions."
    return state
