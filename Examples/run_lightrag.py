"""
Runner script for indexing shipping corpus and running QA with LightRAG.

Usage:
    pip install lightrag-hku openai
    export OPENAI_API_KEY=your_key_here
    python run_lightrag.py --mode index    # Build the knowledge graph
    python run_lightrag.py --mode query    # Run all questions
    python run_lightrag.py --mode both     # Index then query
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

# ── Config ─────────────────────────────────────────────────────────────
CORPUS_PATH = Path(__file__).parent.parent / "Datasets" / "Corpus" / "shipping_corpus.json"
QUESTIONS_PATH = Path(__file__).parent.parent / "Datasets" / "Questions" / "shipping_questions.json"
WORKDIR = Path(__file__).parent / "lightrag_workdir"
OUTPUT_PATH = Path(__file__).parent / "lightrag_results.json"

# LLM settings — override with env vars if needed
LLM_MODEL = os.getenv("LIGHTRAG_LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("LIGHTRAG_EMBEDDING_MODEL", "text-embedding-3-small")


def load_corpus() -> list[dict]:
    with open(CORPUS_PATH, "r") as f:
        return json.load(f)


def load_questions() -> list[dict]:
    with open(QUESTIONS_PATH, "r") as f:
        return json.load(f)


async def build_index(corpus: list[dict]):
    """Index all corpus documents into a LightRAG knowledge graph."""
    try:
        from lightrag import LightRAG, QueryParam
        from lightrag.llm import openai_complete_if_cache, openai_embedding
    except ImportError:
        print("ERROR: lightrag not installed. Run: pip install lightrag-hku")
        sys.exit(1)

    WORKDIR.mkdir(parents=True, exist_ok=True)

    rag = LightRAG(
        working_dir=str(WORKDIR),
        llm_model_func=openai_complete_if_cache,
        llm_model_name=LLM_MODEL,
        embedding_func=openai_embedding,
        embedding_model_name=EMBEDDING_MODEL,
        chunk_token_size=1200,
        chunk_overlap_token_size=100,
    )

    print(f"Indexing {len(corpus)} corpus documents...")
    for i, doc in enumerate(corpus):
        name = doc["corpus_name"]
        text = doc["context"]
        print(f"  [{i+1}/{len(corpus)}] Indexing: {name} ({len(text)} chars)")
        await rag.ainsert(text)

    print("Indexing complete.")
    return rag


async def run_queries(questions: list[dict], rag=None):
    """Run all questions against the LightRAG index."""
    try:
        from lightrag import LightRAG, QueryParam
        from lightrag.llm import openai_complete_if_cache, openai_embedding
    except ImportError:
        print("ERROR: lightrag not installed. Run: pip install lightrag-hku")
        sys.exit(1)

    if rag is None:
        if not WORKDIR.exists():
            print(f"ERROR: No index found at {WORKDIR}. Run with --mode index first.")
            sys.exit(1)

        rag = LightRAG(
            working_dir=str(WORKDIR),
            llm_model_func=openai_complete_if_cache,
            llm_model_name=LLM_MODEL,
            embedding_func=openai_embedding,
            embedding_model_name=EMBEDDING_MODEL,
        )

    results = []
    query_modes = ["hybrid"]  # LightRAG supports: naive, local, global, hybrid

    print(f"Running {len(questions)} questions...")
    for i, q in enumerate(questions):
        qid = q["id"]
        question = q["question"]
        print(f"  [{i+1}/{len(questions)}] {qid}: {question[:80]}...")

        for mode in query_modes:
            try:
                response = await rag.aquery(
                    question,
                    param=QueryParam(mode=mode),
                )
                # LightRAG returns the answer as a string; context retrieval
                # requires source-code modification (see GraphRAG-Benchmark docs).
                # For now, we capture the generated answer.
                result = {
                    "id": qid,
                    "question": question,
                    "source": q.get("source", ""),
                    "context": [],  # Would need LightRAG modification to capture
                    "evidence": q.get("evidence", ""),
                    "evidence_triple": q.get("evidence_triple", ""),
                    "question_type": q.get("question_type", ""),
                    "generated_answer": response,
                    "ground_truth": q.get("answer", ""),
                    "query_mode": mode,
                }
                results.append(result)
            except Exception as e:
                print(f"    ERROR on {qid} (mode={mode}): {e}")
                results.append({
                    "id": qid,
                    "question": question,
                    "source": q.get("source", ""),
                    "context": [],
                    "evidence": q.get("evidence", ""),
                    "evidence_triple": q.get("evidence_triple", ""),
                    "question_type": q.get("question_type", ""),
                    "generated_answer": f"ERROR: {e}",
                    "ground_truth": q.get("answer", ""),
                    "query_mode": mode,
                })

    # Save results
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {OUTPUT_PATH}")
    return results


async def main():
    parser = argparse.ArgumentParser(description="Run LightRAG on shipping corpus")
    parser.add_argument(
        "--mode",
        choices=["index", "query", "both"],
        default="both",
        help="index = build KG, query = run questions, both = index then query",
    )
    args = parser.parse_args()

    corpus = load_corpus()
    questions = load_questions()

    print(f"Corpus: {len(corpus)} documents")
    print(f"Questions: {len(questions)} total")
    for qt in ["Fact Retrieval", "Complex Reasoning", "Contextual Summarization", "Creative Generation"]:
        count = sum(1 for q in questions if q["question_type"] == qt)
        if count > 0:
            print(f"  - {qt}: {count}")
    print()

    rag = None
    if args.mode in ("index", "both"):
        t0 = time.time()
        rag = await build_index(corpus)
        print(f"Indexing took {time.time() - t0:.1f}s\n")

    if args.mode in ("query", "both"):
        t0 = time.time()
        results = await run_queries(questions, rag=rag)
        print(f"Querying took {time.time() - t0:.1f}s")

        # Quick summary
        print("\n── Result Summary ──")
        for qt in ["Fact Retrieval", "Complex Reasoning", "Contextual Summarization", "Creative Generation"]:
            qt_results = [r for r in results if r["question_type"] == qt]
            if qt_results:
                errors = sum(1 for r in qt_results if r["generated_answer"].startswith("ERROR"))
                print(f"  {qt}: {len(qt_results)} answered, {errors} errors")


if __name__ == "__main__":
    asyncio.run(main())
