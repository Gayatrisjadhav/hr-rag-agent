import csv
import time
from src.agent_graph import build_hr_graph

def evaluate_rag(golden_file="evaluate/golden_set.csv"):
    graph = build_hr_graph()
    results = []
    with open(golden_file, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            question = row["question"]
            expected_source = row["expected_source"]
            start = time.time()
            output = graph.invoke({"question": question})
            latency = time.time() - start

            answer = output.get("answer", "")
            faithful = expected_source in answer
            citation_covered = "[" in answer and "]" in answer

            results.append({
                "question": question,
                "answer": answer,
                "expected_source": expected_source,
                "faithful": faithful,
                "citation_covered": citation_covered,
                "latency": round(latency, 2)
            })

    return results

def summarize_results(results):
    total = len(results)
    faithful_pct = sum(r["faithful"] for r in results) / total * 100
    citation_pct = sum(r["citation_covered"] for r in results) / total * 100
    p95_latency = sorted([r["latency"] for r in results])[int(0.95 * total) - 1]
    return faithful_pct, citation_pct, p95_latency
