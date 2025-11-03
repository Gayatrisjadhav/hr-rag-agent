import streamlit as st
import pandas as pd
import json
from src.agent_graph import build_hr_graph

st.set_page_config(page_title="HR Policy Q&A RAG", layout="wide")
st.title("🤖 HR Policy Assistant (RAG + LangGraph + Groq)")

# Sidebar settings
st.sidebar.header("⚙️ Settings")
debug_mode = st.sidebar.toggle("Enable Debug Mode", value=False)

# Tabs for navigation
tabs = st.tabs(["💬 Chat", "📊 Evaluate", "🧠 Prompt Versions"])

# ---------------------------------------------------------------------
# TAB 1: Chat Interface
# ---------------------------------------------------------------------
with tabs[0]:
    st.subheader("💬 Ask HR Policy Questions")

    question = st.text_input("Enter your HR-related question:")

    if st.button("Ask"):
        if not question.strip():
            st.warning("Please enter a valid question.")
        else:
            with st.spinner("Fetching answer..."):
                try:
                    graph = build_hr_graph(debug=debug_mode)
                    response = graph.invoke({"question": question})
                    answer = response.get("answer")

                    if answer:
                        st.success("### 🧠 Answer")
                        st.write(answer)
                    else:
                        st.error("❌ Sorry, this question seems out of scope or returned no result.")

                    if debug_mode:
                        st.divider()
                        st.write("### 🧩 Debug Info (Full Response State)")
                        st.json(response)

                except Exception as e:
                    st.error(f"Error while generating response: {e}")

# ---------------------------------------------------------------------
# TAB 2: Evaluation Interface
# ---------------------------------------------------------------------
with tabs[1]:
    st.subheader("📊 Evaluate Model Performance")

    st.write("Upload your golden set of test questions (CSV format).")
    uploaded_file = st.file_uploader("Upload golden set CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.dataframe(df.head())
        st.info("✅ Custom golden set uploaded.")
        file_path = "evaluate/temp.csv"
        df.to_csv(file_path, index=False)
    else:
        st.warning("⚠️ No file uploaded — default golden set will be used.")
        file_path = "evaluate/golden_set.csv"

    if st.button("Run Evaluation"):
        with st.spinner("Running evaluation... this may take a few minutes ⏳"):
            try:
                from evaluate.eval import evaluate_rag, summarize_results

                results = evaluate_rag(file_path)
                faithful, citation, latency = summarize_results(results)

                st.success("✅ Evaluation Complete!")

                col1, col2, col3 = st.columns(3)
                col1.metric("Faithful-with-Citations %", f"{faithful:.1f}")
                col2.metric("Citation Coverage %", f"{citation:.1f}")
                col3.metric("Latency (p95)", f"{latency:.2f}s")

                st.dataframe(pd.DataFrame(results))

            except Exception as e:
                st.error(f"Evaluation error: {e}")

# ---------------------------------------------------------------------
# TAB 3: Prompt Versions Viewer
# ---------------------------------------------------------------------
with tabs[2]:
    st.subheader("🧠 Prompt Version Registry")

    try:
        with open("prompts/prompt_registry.json", "r", encoding="utf-8") as f:
            prompts = json.load(f)

        # Case 1: proper list of dicts
        if isinstance(prompts, list) and all(isinstance(p, dict) for p in prompts):
            for p in prompts:
                version = p.get("version", "N/A")
                desc = p.get("description", "No description provided")
                text = p.get("prompt", "")

                with st.expander(f"Version {version} — {desc}"):
                    st.code(text, language="markdown")

        # Case 2: fallback if list of strings
        elif isinstance(prompts, list) and all(isinstance(p, str) for p in prompts):
            st.warning("⚠️ Detected list of strings instead of structured prompts.")
            for i, p in enumerate(prompts, start=1):
                with st.expander(f"Prompt {i}"):
                    st.code(p, language="markdown")

        # Case 3: invalid format
        else:
            st.error("Invalid prompt registry format. Expected a list of dictionaries or strings.")

    except FileNotFoundError:
        st.error("🚫 prompt_registry.json not found in /prompts folder.")
    except json.JSONDecodeError as e:
        st.error(f"Invalid JSON format in prompt_registry.json: {e}")
