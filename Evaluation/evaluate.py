"""
Evaluation harness for shipping GraphRAG benchmark.
Adapted from GraphRAG-Benchmark (https://github.com/GraphRAG-Bench/GraphRAG-Benchmark).

Evaluates generated answers against ground truth using:
  - ROUGE-L (lexical overlap)
  - Answer Correctness (factuality + semantic similarity)
  - Evidence Recall (how much ground-truth evidence is covered)

Usage:
    pip install rouge-score sentence-transformers openai
    python evaluate.py --results ../Examples/lightrag_results.json
    python evaluate.py --results ../Examples/lightrag_results.json --metrics rouge answer_correctness
"""

import argparse
import json
import os
import sys
from pathlib import Path

# ── ROUGE-L ────────────────────────────────────────────────────────────

def compute_rouge_l(prediction: str, reference: str) -> dict:
    """Compute ROUGE-L F-measure between prediction and reference."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        print("WARNING: rouge_score not installed. Run: pip install rouge-score")
        return {"rouge_l_f": 0.0, "rouge_l_p": 0.0, "rouge_l_r": 0.0}

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(reference, prediction)
    return {
        "rouge_l_f": scores["rougeL"].fmeasure,
        "rouge_l_p": scores["rougeL"].precision,
        "rouge_l_r": scores["rougeL"].recall,
    }


# ── Answer Correctness (LLM-based) ────────────────────────────────────

FACTUALITY_PROMPT = """You are an evaluation assistant. Given a ground truth answer and a generated answer, extract atomic factual statements from each and classify them.

Ground Truth Answer:
{ground_truth}

Generated Answer:
{generated_answer}

Instructions:
1. Extract atomic factual statements from both answers.
2. Classify each statement from the generated answer as:
   - TP (True Positive): Present in both generated and ground truth
   - FP (False Positive): In generated answer but NOT in ground truth (or contradicts it)
3. Classify each statement from ground truth as:
   - FN (False Negative): In ground truth but NOT covered in generated answer

Return your analysis as JSON:
{{
  "TP": [list of true positive statements],
  "FP": [list of false positive statements],
  "FN": [list of false negative statements]
}}

Return ONLY the JSON, no other text."""


def compute_answer_correctness_llm(prediction: str, reference: str) -> dict:
    """
    Compute answer correctness using LLM-based factuality decomposition.
    Returns F-beta score (beta=1) for factuality.
    """
    try:
        from openai import OpenAI
    except ImportError:
        print("WARNING: openai not installed. Run: pip install openai")
        return {"answer_correctness": 0.0, "factuality_f1": 0.0, "tp": 0, "fp": 0, "fn": 0}

    client = OpenAI()
    prompt = FACTUALITY_PROMPT.format(ground_truth=reference, generated_answer=prediction)

    try:
        response = client.chat.completions.create(
            model=os.getenv("EVAL_LLM_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        result = json.loads(content)
        tp = len(result.get("TP", []))
        fp = len(result.get("FP", []))
        fn = len(result.get("FN", []))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "answer_correctness": f1,
            "factuality_f1": f1,
            "factuality_precision": precision,
            "factuality_recall": recall,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    except Exception as e:
        print(f"  WARNING: LLM evaluation failed: {e}")
        return {"answer_correctness": 0.0, "factuality_f1": 0.0, "tp": 0, "fp": 0, "fn": 0}


# ── Evidence Recall (LLM-based) ───────────────────────────────────────

EVIDENCE_RECALL_PROMPT = """You are an evaluation assistant. Given ground-truth evidence statements and a generated answer, determine what fraction of the evidence is covered by the answer.

Ground-Truth Evidence:
{evidence}

Generated Answer:
{generated_answer}

For each evidence statement, determine if it is COVERED (the generated answer includes or paraphrases this fact) or MISSING (the generated answer does not include this fact).

Return your analysis as JSON:
{{
  "covered": [list of covered evidence statements],
  "missing": [list of missing evidence statements]
}}

Return ONLY the JSON, no other text."""


def compute_evidence_recall_llm(prediction: str, evidence: str) -> dict:
    """Compute evidence recall: what fraction of ground-truth evidence is in the answer."""
    if not evidence:
        return {"evidence_recall": 1.0, "covered": 0, "missing": 0}

    try:
        from openai import OpenAI
    except ImportError:
        return {"evidence_recall": 0.0, "covered": 0, "missing": 0}

    client = OpenAI()
    prompt = EVIDENCE_RECALL_PROMPT.format(evidence=evidence, generated_answer=prediction)

    try:
        response = client.chat.completions.create(
            model=os.getenv("EVAL_LLM_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        result = json.loads(content)
        covered = len(result.get("covered", []))
        missing = len(result.get("missing", []))
        total = covered + missing
        recall = covered / total if total > 0 else 0.0

        return {
            "evidence_recall": recall,
            "evidence_covered": covered,
            "evidence_missing": missing,
        }
    except Exception as e:
        print(f"  WARNING: Evidence recall evaluation failed: {e}")
        return {"evidence_recall": 0.0, "evidence_covered": 0, "evidence_missing": 0}


# ── Hop Count Analysis ─────────────────────────────────────────────────

def count_hops(evidence_triple: str) -> int:
    """Count the number of evidence triples (approximates hop count)."""
    if not evidence_triple:
        return 0
    triples = [t.strip() for t in evidence_triple.split(";") if t.strip()]
    return len(triples)


# ── Main Evaluation Pipeline ──────────────────────────────────────────

METRIC_FUNCTIONS = {
    "rouge": compute_rouge_l,
    "answer_correctness": compute_answer_correctness_llm,
    "evidence_recall": compute_evidence_recall_llm,
}

# Which metrics apply to which question types
METRICS_BY_TYPE = {
    "Fact Retrieval": ["rouge", "answer_correctness"],
    "Complex Reasoning": ["rouge", "answer_correctness", "evidence_recall"],
    "Contextual Summarization": ["answer_correctness", "evidence_recall"],
    "Creative Generation": ["answer_correctness", "evidence_recall"],
}


from typing import Optional, List

def evaluate(results: list, metrics: Optional[List[str]] = None) -> dict:
    """
    Evaluate all results and return per-question and aggregate scores.
    """
    evaluated = []

    for i, r in enumerate(results):
        qid = r["id"]
        qtype = r["question_type"]
        prediction = r["generated_answer"]
        reference = r["ground_truth"]
        evidence = r.get("evidence", "")
        evidence_triple = r.get("evidence_triple", "")

        if prediction.startswith("ERROR"):
            print(f"  Skipping {qid}: generation error")
            continue

        # Determine which metrics to run
        applicable = METRICS_BY_TYPE.get(qtype, ["rouge", "answer_correctness"])
        if metrics:
            applicable = [m for m in applicable if m in metrics]

        print(f"  [{i+1}/{len(results)}] Evaluating {qid} ({qtype}) with {applicable}")

        scores = {
            "id": qid,
            "question_type": qtype,
            "question": r["question"],
            "hop_count": count_hops(evidence_triple),
        }

        for metric_name in applicable:
            if metric_name == "rouge":
                scores.update(compute_rouge_l(prediction, reference))
            elif metric_name == "answer_correctness":
                scores.update(compute_answer_correctness_llm(prediction, reference))
            elif metric_name == "evidence_recall":
                scores.update(compute_evidence_recall_llm(prediction, evidence))

        evaluated.append(scores)

    # ── Aggregate by question type ──
    aggregates = {}
    for qtype in set(r["question_type"] for r in evaluated):
        type_results = [r for r in evaluated if r["question_type"] == qtype]
        agg = {"count": len(type_results)}
        for key in ["rouge_l_f", "answer_correctness", "evidence_recall"]:
            values = [r[key] for r in type_results if key in r]
            if values:
                agg[f"avg_{key}"] = sum(values) / len(values)
                agg[f"min_{key}"] = min(values)
                agg[f"max_{key}"] = max(values)
        aggregates[qtype] = agg

    # ── Aggregate by hop count (for Complex Reasoning) ──
    hop_aggregates = {}
    cr_results = [r for r in evaluated if r["question_type"] == "Complex Reasoning"]
    for r in cr_results:
        hops = r["hop_count"]
        bucket = f"{hops}-hop"
        if bucket not in hop_aggregates:
            hop_aggregates[bucket] = []
        hop_aggregates[bucket].append(r)

    hop_summary = {}
    for bucket, items in sorted(hop_aggregates.items()):
        hop_summary[bucket] = {
            "count": len(items),
            "avg_answer_correctness": sum(r.get("answer_correctness", 0) for r in items) / len(items),
            "avg_evidence_recall": sum(r.get("evidence_recall", 0) for r in items) / len(items),
        }

    return {
        "per_question": evaluated,
        "by_question_type": aggregates,
        "by_hop_count": hop_summary,
    }


def print_summary(evaluation: dict):
    """Print a human-readable evaluation summary."""
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)

    print("\n── By Question Type ──")
    for qtype, agg in evaluation["by_question_type"].items():
        print(f"\n  {qtype} (n={agg['count']}):")
        for key, value in agg.items():
            if key == "count":
                continue
            print(f"    {key}: {value:.4f}")

    if evaluation["by_hop_count"]:
        print("\n── By Hop Count (Complex Reasoning only) ──")
        for bucket, stats in evaluation["by_hop_count"].items():
            print(f"\n  {bucket} (n={stats['count']}):")
            print(f"    avg_answer_correctness: {stats['avg_answer_correctness']:.4f}")
            print(f"    avg_evidence_recall:    {stats['avg_evidence_recall']:.4f}")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Evaluate shipping GraphRAG results")
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Path to results JSON from run_lightrag.py",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=["rouge", "answer_correctness", "evidence_recall"],
        default=None,
        help="Which metrics to run (default: all applicable per question type)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save evaluation results JSON (default: <results>_eval.json)",
    )
    args = parser.parse_args()

    # Load results
    results_path = Path(args.results)
    if not results_path.exists():
        print(f"ERROR: Results file not found: {results_path}")
        sys.exit(1)

    with open(results_path) as f:
        results = json.load(f)

    print(f"Loaded {len(results)} results from {results_path}")

    # Evaluate
    evaluation = evaluate(results, metrics=args.metrics)

    # Print summary
    print_summary(evaluation)

    # Save
    output_path = args.output or str(results_path).replace(".json", "_eval.json")
    with open(output_path, "w") as f:
        json.dump(evaluation, f, indent=2)
    print(f"\nFull evaluation saved to {output_path}")


if __name__ == "__main__":
    main()
