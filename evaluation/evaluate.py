"""
evaluate.py
-----------
Evaluates the RAG pipeline using RAGAS metrics:
  - faithfulness: does the answer stay grounded in retrieved context?
  - answer_relevancy: does the answer address the question?
  - context_precision: are the retrieved chunks actually relevant?
  - context_recall: did retrieval find the chunks needed to answer correctly?

Usage:
    python evaluation/evaluate.py --index_dir faiss_index/ --testset evaluation/testset.json
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from src.rag_chain import load_vector_store, build_rag_chain, ask


def run_pipeline_on_testset(testset, index_dir):
    """Run each test question through the RAG chain and collect results."""
    vector_store = load_vector_store(index_dir)
    chain = build_rag_chain(vector_store)

    records = []
    for item in testset:
        result = ask(chain, item["question"])
        records.append({
            "question": item["question"],
            "answer": result["answer"],
            "contexts": [doc.page_content for doc in result["source_documents"]],
            "ground_truth": item["ground_truth"],
        })
    return records


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline with RAGAS.")
    parser.add_argument("--index_dir", type=str, default="faiss_index/")
    parser.add_argument("--testset", type=str, default="evaluation/testset.json")
    parser.add_argument("--output", type=str, default="evaluation/results.json")
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise EnvironmentError("Set OPENAI_API_KEY environment variable before running.")

    with open(args.testset, "r") as f:
        testset = json.load(f)

    print(f"Running pipeline on {len(testset)} test questions...")
    records = run_pipeline_on_testset(testset, args.index_dir)

    dataset = Dataset.from_list(records)

    print("Running RAGAS evaluation...")
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )

    print("\n=== RAGAS Evaluation Results ===")
    print(result)

    df = result.to_pandas()
    df.to_csv(args.output.replace(".json", ".csv"), index=False)
    with open(args.output, "w") as f:
        json.dump(result, f, default=str, indent=2)

    print(f"\nSaved detailed results to {args.output} and {args.output.replace('.json', '.csv')}")


if __name__ == "__main__":
    main()
