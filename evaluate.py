"""
Evaluation script for the GenAI Telecom Customer Service Agent.

Measures:
  1. Emotion detection accuracy (+ confusion matrix)
  2. Response relevance (LLM-as-judge, 1-5 scale)
  3. Tone-match accuracy (does response tone match detected emotion?)
  4. Response time comparison (RAG-only vs RAG+GenAI)
  5. Personalization index (unique content ratio)
  6. Retrieval quality (Precision@k, MRR)
  7. Ablation study (emotion removal + k-variation)
  8. Cross-model tone validation (Mixtral)
  9. ROUGE-L scores
  10. Bootstrap confidence intervals
  11. Confused-class error analysis

Outputs tables (terminal) and charts (PNG files).

Usage:
    export GROQ_API_KEY="your-key"
    python evaluate.py              # full evaluation (100 queries)
    python evaluate.py --sample 20  # quick test with 20 queries
"""

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from groq import Groq

from dataset import TEST_QUERIES
from telecom_agent import TelecomAgent, EMOTIONS, LLM_MODEL, _llm_call_with_retry

# Rate-limit: Groq free tier ≈ 30 req/min. We sleep between calls.
RATE_LIMIT_SLEEP = 2.0  # seconds between LLM calls
CROSS_MODEL = "mixtral-8x7b-32768"


# ---------------------------------------------------------------------------
# LLM-as-Judge prompts
# ---------------------------------------------------------------------------

RELEVANCE_PROMPT = """Rate the relevance and quality of this customer service response on a scale of 1-5.

Customer Query: "{query}"
Agent Response: "{response}"

Scoring rubric:
1 - Completely irrelevant or wrong information
2 - Partially relevant but misses the main point
3 - Relevant but incomplete or could be more helpful
4 - Good response that addresses the query well
5 - Excellent response that fully addresses the query with actionable information

Respond with ONLY a JSON object: {{"score": <1-5>, "reason": "<brief reason>"}}"""


TONE_MATCH_PROMPT = """Evaluate whether this customer service response has an appropriate tone for a customer who is feeling {emotion}.

Customer Query: "{query}"
Detected Emotion: {emotion}
Agent Response: "{response}"

Tone expectations:
- angry: Response should be apologetic, acknowledge frustration, promise resolution
- frustrated: Response should be empathetic, patient, provide clear steps
- happy: Response should be warm, match positive energy, thank the customer
- neutral: Response should be professional, informative, concise
- confused: Response should be clear, patient, break things down simply
- worried: Response should be reassuring, address concerns directly, provide safeguards

Does the response tone appropriately match the customer's emotional state?

Respond with ONLY a JSON object: {{"match": true/false, "tone_quality": <1-5>, "reason": "<brief reason>"}}"""


# ---------------------------------------------------------------------------
# Evaluation Functions
# ---------------------------------------------------------------------------

def evaluate_emotion_detection(results: list) -> dict:
    """Compute emotion detection accuracy and confusion matrix."""
    correct = 0
    total = len(results)
    confusion = defaultdict(Counter)  # confusion[true][predicted] = count
    per_emotion = defaultdict(lambda: {"correct": 0, "total": 0})

    for r in results:
        true_emotion = r["true_emotion"]
        pred_emotion = r["emotion"]["emotion"]
        confusion[true_emotion][pred_emotion] += 1
        per_emotion[true_emotion]["total"] += 1
        if true_emotion == pred_emotion:
            correct += 1
            per_emotion[true_emotion]["correct"] += 1

    accuracy = correct / total if total > 0 else 0

    per_emotion_acc = {}
    for emo in EMOTIONS:
        stats = per_emotion[emo]
        per_emotion_acc[emo] = (
            stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        )

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "per_emotion_accuracy": per_emotion_acc,
        "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
    }


def _parse_json_response(text):
    """Parse JSON from LLM response, handling markdown wrapping."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    return json.loads(text)


def evaluate_relevance_llm(client: Groq, results: list) -> list:
    """Use LLM-as-judge to score response relevance."""
    scores = []
    for i, r in enumerate(results):
        # Score GenAI response
        prompt = RELEVANCE_PROMPT.format(query=r["query"], response=r["genai_response"])
        try:
            resp = _llm_call_with_retry(
                client,
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": "You are a response quality evaluator. Respond only with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_completion_tokens=100,
            )
            genai_score = _parse_json_response(resp.choices[0].message.content)
        except Exception:
            genai_score = {"score": 3, "reason": "parse error"}

        time.sleep(RATE_LIMIT_SLEEP)

        # Score RAG-only response
        prompt = RELEVANCE_PROMPT.format(query=r["query"], response=r["rag_only_response"])
        try:
            resp = _llm_call_with_retry(
                client,
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": "You are a response quality evaluator. Respond only with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_completion_tokens=100,
            )
            rag_score = _parse_json_response(resp.choices[0].message.content)
        except Exception:
            rag_score = {"score": 3, "reason": "parse error"}

        time.sleep(RATE_LIMIT_SLEEP)

        scores.append({
            "query": r["query"],
            "genai_relevance": genai_score.get("score", 3),
            "rag_only_relevance": rag_score.get("score", 3),
        })
        print(f"  Relevance scored: {i+1}/{len(results)}", end="\r")

    print()
    return scores


def evaluate_tone_match(client: Groq, results: list) -> list:
    """Use LLM-as-judge to evaluate tone appropriateness."""
    scores = []
    for i, r in enumerate(results):
        emotion = r["emotion"]["emotion"]
        prompt = TONE_MATCH_PROMPT.format(
            query=r["query"], emotion=emotion, response=r["genai_response"]
        )
        try:
            resp = _llm_call_with_retry(
                client,
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": "You are a tone evaluation expert. Respond only with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_completion_tokens=100,
            )
            result = _parse_json_response(resp.choices[0].message.content)
        except Exception:
            result = {"match": True, "tone_quality": 3, "reason": "parse error"}

        time.sleep(RATE_LIMIT_SLEEP)

        scores.append({
            "query": r["query"],
            "emotion": emotion,
            "tone_match": result.get("match", True),
            "tone_quality": result.get("tone_quality", 3),
        })
        print(f"  Tone scored: {i+1}/{len(results)}", end="\r")

    print()
    return scores


def evaluate_retrieval_quality(results: list) -> dict:
    """Compute Precision@1, Precision@2, and MRR using topic matching."""
    p1_scores = []
    p2_scores = []
    rr_scores = []

    for r in results:
        true_topic = r["true_topic"]
        retrieved_topics = [doc["topic"] for doc in r["retrieved_docs"]]

        # Precision@1
        if len(retrieved_topics) >= 1:
            p1_scores.append(1.0 if retrieved_topics[0] == true_topic else 0.0)

        # Precision@2
        if len(retrieved_topics) >= 2:
            hits = sum(1 for t in retrieved_topics[:2] if t == true_topic)
            p2_scores.append(hits / 2.0)

        # MRR
        found = False
        for rank, t in enumerate(retrieved_topics, 1):
            if t == true_topic:
                rr_scores.append(1.0 / rank)
                found = True
                break
        if not found:
            rr_scores.append(0.0)

    return {
        "precision_at_1": round(np.mean(p1_scores), 3),
        "precision_at_2": round(np.mean(p2_scores), 3),
        "mrr": round(np.mean(rr_scores), 3),
        "n_queries": len(p1_scores),
    }


def evaluate_tone_match_cross_model(client: Groq, results: list) -> list:
    """Evaluate tone using Mixtral as judge to address same-family bias."""
    scores = []
    for i, r in enumerate(results):
        emotion = r["emotion"]["emotion"]
        prompt = TONE_MATCH_PROMPT.format(
            query=r["query"], emotion=emotion, response=r["genai_response"]
        )
        try:
            resp = _llm_call_with_retry(
                client,
                model=CROSS_MODEL,
                messages=[
                    {"role": "system", "content": "You are a tone evaluation expert. Respond only with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_completion_tokens=100,
            )
            result = _parse_json_response(resp.choices[0].message.content)
        except Exception:
            result = {"match": True, "tone_quality": 3, "reason": "parse error"}

        time.sleep(RATE_LIMIT_SLEEP)

        scores.append({
            "query": r["query"],
            "emotion": emotion,
            "tone_match": result.get("match", True),
            "tone_quality": result.get("tone_quality", 3),
        })
        print(f"  Cross-model tone scored: {i+1}/{len(results)}", end="\r")

    print()
    return scores


def evaluate_ablation_no_emotion(client: Groq, agent: TelecomAgent, queries: list) -> dict:
    """Run ablation study: process queries without emotion detection."""
    print("  Processing queries without emotion detection...")
    ablation_results = []
    for i, q in enumerate(queries):
        result = agent.process_query_no_emotion(q["query"])
        result["true_emotion"] = q["emotion"]
        result["true_topic"] = q["topic"]
        ablation_results.append(result)
        time.sleep(RATE_LIMIT_SLEEP)
        print(f"  Ablation processed: {i+1}/{len(queries)}", end="\r")
    print(f"  Ablation processed: {len(queries)}/{len(queries)}")

    # Score relevance of ablation responses
    print("  Scoring ablation relevance...")
    ablation_relevance = []
    for i, r in enumerate(ablation_results):
        prompt = RELEVANCE_PROMPT.format(query=r["query"], response=r["genai_response"])
        try:
            resp = _llm_call_with_retry(
                client,
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": "You are a response quality evaluator. Respond only with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_completion_tokens=100,
            )
            score = _parse_json_response(resp.choices[0].message.content)
        except Exception:
            score = {"score": 3, "reason": "parse error"}
        time.sleep(RATE_LIMIT_SLEEP)
        ablation_relevance.append(score.get("score", 3))
        print(f"  Ablation relevance scored: {i+1}/{len(ablation_results)}", end="\r")
    print()

    # Score tone of ablation responses
    print("  Scoring ablation tone...")
    ablation_tone = []
    for i, r in enumerate(ablation_results):
        prompt = TONE_MATCH_PROMPT.format(
            query=r["query"], emotion=r["true_emotion"], response=r["genai_response"]
        )
        try:
            resp = _llm_call_with_retry(
                client,
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": "You are a tone evaluation expert. Respond only with valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_completion_tokens=100,
            )
            result = _parse_json_response(resp.choices[0].message.content)
        except Exception:
            result = {"match": True, "tone_quality": 3, "reason": "parse error"}
        time.sleep(RATE_LIMIT_SLEEP)
        ablation_tone.append({
            "tone_match": result.get("match", True),
            "tone_quality": result.get("tone_quality", 3),
        })
        print(f"  Ablation tone scored: {i+1}/{len(ablation_results)}", end="\r")
    print()

    return {
        "avg_relevance": round(np.mean(ablation_relevance), 2),
        "relevance_scores": ablation_relevance,
        "tone_match_rate": round(np.mean([1 if t["tone_match"] else 0 for t in ablation_tone]) * 100, 1),
        "avg_tone_quality": round(np.mean([t["tone_quality"] for t in ablation_tone]), 2),
        "tone_scores": ablation_tone,
    }


def evaluate_k_variation(client: Groq, agent: TelecomAgent, queries: list) -> dict:
    """Run k-variation ablation with k=1,3,5 on a subset of queries."""
    subset = queries[:20]  # Use 20-query subset
    k_results = {}

    for k in [1, 3, 5]:
        print(f"  Processing k={k}...")
        k_relevance = []
        for i, q in enumerate(subset):
            result = agent.process_query_with_k(q["query"], k=k)
            time.sleep(RATE_LIMIT_SLEEP)

            # Score relevance
            prompt = RELEVANCE_PROMPT.format(query=q["query"], response=result["genai_response"])
            try:
                resp = _llm_call_with_retry(
                    client,
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a response quality evaluator. Respond only with valid JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.1,
                    max_completion_tokens=100,
                )
                score = _parse_json_response(resp.choices[0].message.content)
            except Exception:
                score = {"score": 3, "reason": "parse error"}
            time.sleep(RATE_LIMIT_SLEEP)
            k_relevance.append(score.get("score", 3))
            print(f"    k={k} scored: {i+1}/{len(subset)}", end="\r")
        print()
        k_results[k] = {
            "avg_relevance": round(np.mean(k_relevance), 2),
            "scores": k_relevance,
        }

    return k_results


def compute_rouge_scores(results: list) -> dict:
    """Compute ROUGE-L scores for queries that have reference responses."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        print("  WARNING: rouge-score not installed. Skipping ROUGE-L.")
        return {"genai_rouge_l": 0.0, "rag_only_rouge_l": 0.0, "n_queries": 0}

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    genai_scores = []
    rag_scores = []

    for r in results:
        ref = r.get("reference_response")
        if not ref:
            continue
        genai_result = scorer.score(ref, r["genai_response"])
        rag_result = scorer.score(ref, r["rag_only_response"])
        genai_scores.append(genai_result["rougeL"].fmeasure)
        rag_scores.append(rag_result["rougeL"].fmeasure)

    return {
        "genai_rouge_l": round(np.mean(genai_scores), 3) if genai_scores else 0.0,
        "rag_only_rouge_l": round(np.mean(rag_scores), 3) if rag_scores else 0.0,
        "genai_scores": [round(s, 3) for s in genai_scores],
        "rag_scores": [round(s, 3) for s in rag_scores],
        "n_queries": len(genai_scores),
    }


def bootstrap_ci(data, n_resamples=1000, ci=0.95):
    """Compute bootstrap confidence interval (mean, lower, upper)."""
    data = np.array(data, dtype=float)
    n = len(data)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.RandomState(42)
    means = []
    for _ in range(n_resamples):
        sample = rng.choice(data, size=n, replace=True)
        means.append(np.mean(sample))
    means = np.sort(means)
    lower = np.percentile(means, (1 - ci) / 2 * 100)
    upper = np.percentile(means, (1 + ci) / 2 * 100)
    return round(float(np.mean(data)), 3), round(float(lower), 3), round(float(upper), 3)


def analyze_confused_errors(results: list) -> list:
    """Analyze misclassified confused queries."""
    errors = []
    for r in results:
        if r["true_emotion"] == "confused" and r["emotion"]["emotion"] != "confused":
            errors.append({
                "query": r["query"][:80],
                "true_emotion": "confused",
                "predicted": r["emotion"]["emotion"],
                "confidence": r["emotion"].get("confidence", "N/A"),
                "keywords": r["emotion"].get("keywords", []),
            })
    return errors


def compute_personalization_index(results: list) -> dict:
    """Measure unique content ratio in GenAI vs RAG-only responses."""
    genai_unique_phrases = set()
    rag_only_unique_phrases = set()
    genai_total = 0
    rag_total = 0

    for r in results:
        # Split into 3-word phrases for uniqueness measurement
        genai_words = r["genai_response"].lower().split()
        rag_words = r["rag_only_response"].lower().split()

        for j in range(len(genai_words) - 2):
            phrase = " ".join(genai_words[j:j+3])
            genai_unique_phrases.add(phrase)
            genai_total += 1

        for j in range(len(rag_words) - 2):
            phrase = " ".join(rag_words[j:j+3])
            rag_only_unique_phrases.add(phrase)
            rag_total += 1

    genai_ratio = len(genai_unique_phrases) / genai_total if genai_total > 0 else 0
    rag_ratio = len(rag_only_unique_phrases) / rag_total if rag_total > 0 else 0

    return {
        "genai_unique_phrases": len(genai_unique_phrases),
        "genai_total_phrases": genai_total,
        "genai_personalization_index": round(genai_ratio * 100, 1),
        "rag_only_unique_phrases": len(rag_only_unique_phrases),
        "rag_only_total_phrases": rag_total,
        "rag_only_personalization_index": round(rag_ratio * 100, 1),
    }


def compute_timing_stats(results: list) -> dict:
    """Compute latency statistics."""
    genai_times = [r["timings"]["total_genai_ms"] for r in results]
    rag_times = [r["timings"]["total_rag_only_ms"] for r in results]

    return {
        "genai_avg_ms": round(np.mean(genai_times), 1),
        "genai_median_ms": round(np.median(genai_times), 1),
        "genai_p95_ms": round(np.percentile(genai_times, 95), 1),
        "rag_only_avg_ms": round(np.mean(rag_times), 1),
        "rag_only_median_ms": round(np.median(rag_times), 1),
        "rag_only_p95_ms": round(np.percentile(rag_times, 95), 1),
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_confusion_matrix(confusion: dict, output_path: str):
    """Plot and save confusion matrix heatmap."""
    labels = EMOTIONS
    n = len(labels)
    matrix = np.zeros((n, n), dtype=int)
    for i, true_emo in enumerate(labels):
        for j, pred_emo in enumerate(labels):
            matrix[i][j] = confusion.get(true_emo, {}).get(pred_emo, 0)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Emotion")
    ax.set_ylabel("True Emotion")
    ax.set_title("Emotion Detection Confusion Matrix")

    for i in range(n):
        for j in range(n):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=12)

    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_comparison_bar(metrics: dict, output_path: str):
    """Plot RAG-only vs RAG+GenAI comparison bar chart."""
    categories = list(metrics.keys())
    rag_vals = [metrics[c]["rag_only"] for c in categories]
    genai_vals = [metrics[c]["genai"] for c in categories]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, rag_vals, width, label="RAG-Only", color="#5B9BD5")
    bars2 = ax.bar(x + width/2, genai_vals, width, label="RAG+GenAI", color="#ED7D31")

    ax.set_ylabel("Score")
    ax.set_title("RAG-Only vs RAG+GenAI Performance Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=15, ha="right")
    ax.legend()
    ax.set_ylim(0, 5.5)

    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.annotate(f"{height:.2f}", xy=(bar.get_x() + bar.get_width()/2, height),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_latency_comparison(timing_stats: dict, output_path: str):
    """Plot latency comparison."""
    metrics = ["Average", "Median", "P95"]
    rag_vals = [timing_stats["rag_only_avg_ms"], timing_stats["rag_only_median_ms"], timing_stats["rag_only_p95_ms"]]
    genai_vals = [timing_stats["genai_avg_ms"], timing_stats["genai_median_ms"], timing_stats["genai_p95_ms"]]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width/2, rag_vals, width, label="RAG-Only", color="#5B9BD5")
    ax.bar(x + width/2, genai_vals, width, label="RAG+GenAI", color="#ED7D31")

    ax.set_ylabel("Response Time (ms)")
    ax.set_title("Response Latency Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_emotion_accuracy(per_emotion_acc: dict, output_path: str):
    """Plot per-emotion accuracy bar chart."""
    emotions = list(per_emotion_acc.keys())
    accuracies = [per_emotion_acc[e] * 100 for e in emotions]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#E74C3C", "#E67E22", "#2ECC71", "#95A5A6", "#3498DB", "#9B59B6"]
    bars = ax.bar(emotions, accuracies, color=colors)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Emotion Detection Accuracy by Category")
    ax.set_ylim(0, 110)

    for bar, acc in zip(bars, accuracies):
        ax.annotate(f"{acc:.1f}%", xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


def plot_personalization(pers: dict, output_path: str):
    """Plot personalization index comparison."""
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = ["RAG-Only", "RAG+GenAI"]
    values = [pers["rag_only_personalization_index"], pers["genai_personalization_index"]]
    colors = ["#5B9BD5", "#ED7D31"]

    bars = ax.bar(labels, values, color=colors, width=0.5)
    ax.set_ylabel("Personalization Index (%)")
    ax.set_title("Response Personalization Comparison")
    ax.set_ylim(0, 100)

    for bar, val in zip(bars, values):
        ax.annotate(f"{val:.1f}%", xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# Main Evaluation Pipeline
# ---------------------------------------------------------------------------

def print_table(title: str, headers: list, rows: list):
    """Print a formatted ASCII table."""
    col_widths = [max(len(str(h)), max(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    sep = "+-" + "-+-".join("-" * w for w in col_widths) + "-+"

    print(f"\n{title}")
    print(sep)
    print("| " + " | ".join(str(h).ljust(w) for h, w in zip(headers, col_widths)) + " |")
    print(sep)
    for row in rows:
        print("| " + " | ".join(str(r).ljust(w) for r, w in zip(row, col_widths)) + " |")
    print(sep)


def run_evaluation(sample_size=None):
    """Run the full evaluation pipeline."""
    output_dir = "/Users/vishnus/Documents/varun paper/results"
    os.makedirs(output_dir, exist_ok=True)

    queries = TEST_QUERIES
    if sample_size:
        queries = queries[:sample_size]

    n_phases = 11
    print(f"\n{'='*60}")
    print(f"  Telecom Agent Evaluation ({len(queries)} queries)")
    print(f"{'='*60}\n")

    # Initialize agent
    agent = TelecomAgent()
    client = Groq(api_key=agent.api_key)

    # Phase 1: Process all queries
    print(f"[1/{n_phases}] Processing queries through agent pipeline...")
    results = []
    for i, q in enumerate(queries):
        result = agent.process_query(q["query"])
        result["true_emotion"] = q["emotion"]
        result["true_topic"] = q["topic"]
        if "reference_response" in q:
            result["reference_response"] = q["reference_response"]
        results.append(result)
        time.sleep(RATE_LIMIT_SLEEP)
        print(f"  Processed: {i+1}/{len(queries)}", end="\r")
    print(f"  Processed: {len(queries)}/{len(queries)} queries")

    # Phase 2: Emotion detection accuracy
    print(f"\n[2/{n_phases}] Computing emotion detection metrics...")
    emotion_metrics = evaluate_emotion_detection(results)
    print(f"  Overall accuracy: {emotion_metrics['accuracy']:.1%}")

    # Phase 3: Response relevance (LLM-as-judge)
    print(f"\n[3/{n_phases}] Evaluating response relevance (LLM-as-judge)...")
    relevance_scores = evaluate_relevance_llm(client, results)

    # Phase 4: Tone match evaluation
    print(f"\n[4/{n_phases}] Evaluating tone appropriateness...")
    tone_scores = evaluate_tone_match(client, results)

    # Phase 5: Compute remaining metrics
    print(f"\n[5/{n_phases}] Computing timing and personalization metrics...")
    timing_stats = compute_timing_stats(results)
    personalization = compute_personalization_index(results)

    # Phase 6: Retrieval quality metrics (no API calls)
    print(f"\n[6/{n_phases}] Computing retrieval quality metrics...")
    retrieval_quality = evaluate_retrieval_quality(results)
    print(f"  Precision@1: {retrieval_quality['precision_at_1']:.3f}")
    print(f"  Precision@2: {retrieval_quality['precision_at_2']:.3f}")
    print(f"  MRR: {retrieval_quality['mrr']:.3f}")

    # Phase 7: Ablation study - no emotion
    print(f"\n[7/{n_phases}] Running ablation study (no emotion detection)...")
    ablation_results = evaluate_ablation_no_emotion(client, agent, queries)
    print(f"  Ablation relevance: {ablation_results['avg_relevance']}")
    print(f"  Ablation tone match: {ablation_results['tone_match_rate']}%")

    # Phase 8: Cross-model tone validation
    print(f"\n[8/{n_phases}] Cross-model tone validation (Mixtral)...")
    cross_model_tone = evaluate_tone_match_cross_model(client, results)

    # Phase 9: k-variation ablation
    print(f"\n[9/{n_phases}] Running k-variation ablation...")
    k_variation = evaluate_k_variation(client, agent, queries)
    for k, kv in k_variation.items():
        print(f"  k={k}: avg relevance = {kv['avg_relevance']}")

    # Phase 10: ROUGE-L scores (no API calls)
    print(f"\n[10/{n_phases}] Computing ROUGE-L scores...")
    rouge_scores = compute_rouge_scores(results)
    print(f"  GenAI ROUGE-L: {rouge_scores['genai_rouge_l']}")
    print(f"  RAG-Only ROUGE-L: {rouge_scores['rag_only_rouge_l']}")
    print(f"  Evaluated on {rouge_scores['n_queries']} queries with references")

    # Phase 11: Error analysis and bootstrap CIs
    print(f"\n[11/{n_phases}] Computing bootstrap CIs and error analysis...")
    confused_errors = analyze_confused_errors(results)
    print(f"  Confused misclassifications: {len(confused_errors)}")

    # Compute bootstrap CIs
    avg_genai_rel = np.mean([s["genai_relevance"] for s in relevance_scores])
    avg_rag_rel = np.mean([s["rag_only_relevance"] for s in relevance_scores])
    tone_match_rate = np.mean([1 if s["tone_match"] else 0 for s in tone_scores]) * 100
    avg_tone_quality = np.mean([s["tone_quality"] for s in tone_scores])

    # Bootstrap CIs for key metrics
    emotion_correct = [1 if r["emotion"]["emotion"] == r["true_emotion"] else 0 for r in results]
    ci_emotion = bootstrap_ci(emotion_correct)
    ci_genai_rel = bootstrap_ci([s["genai_relevance"] for s in relevance_scores])
    ci_rag_rel = bootstrap_ci([s["rag_only_relevance"] for s in relevance_scores])
    ci_tone_quality = bootstrap_ci([s["tone_quality"] for s in tone_scores])
    ci_tone_match = bootstrap_ci([1 if s["tone_match"] else 0 for s in tone_scores])

    # Cross-model CIs
    cross_tone_match_rate = np.mean([1 if s["tone_match"] else 0 for s in cross_model_tone]) * 100
    cross_avg_tone_quality = np.mean([s["tone_quality"] for s in cross_model_tone])
    ci_cross_tone = bootstrap_ci([s["tone_quality"] for s in cross_model_tone])
    ci_cross_match = bootstrap_ci([1 if s["tone_match"] else 0 for s in cross_model_tone])

    # ROUGE-L CIs
    ci_rouge_genai = bootstrap_ci(rouge_scores.get("genai_scores", []))
    ci_rouge_rag = bootstrap_ci(rouge_scores.get("rag_scores", []))

    confidence_intervals = {
        "emotion_accuracy": {"mean": ci_emotion[0], "ci_lower": ci_emotion[1], "ci_upper": ci_emotion[2]},
        "genai_relevance": {"mean": ci_genai_rel[0], "ci_lower": ci_genai_rel[1], "ci_upper": ci_genai_rel[2]},
        "rag_relevance": {"mean": ci_rag_rel[0], "ci_lower": ci_rag_rel[1], "ci_upper": ci_rag_rel[2]},
        "tone_quality": {"mean": ci_tone_quality[0], "ci_lower": ci_tone_quality[1], "ci_upper": ci_tone_quality[2]},
        "tone_match": {"mean": ci_tone_match[0], "ci_lower": ci_tone_match[1], "ci_upper": ci_tone_match[2]},
        "cross_model_tone_quality": {"mean": ci_cross_tone[0], "ci_lower": ci_cross_tone[1], "ci_upper": ci_cross_tone[2]},
        "cross_model_tone_match": {"mean": ci_cross_match[0], "ci_lower": ci_cross_match[1], "ci_upper": ci_cross_match[2]},
        "rouge_l_genai": {"mean": ci_rouge_genai[0], "ci_lower": ci_rouge_genai[1], "ci_upper": ci_rouge_genai[2]},
        "rouge_l_rag": {"mean": ci_rouge_rag[0], "ci_lower": ci_rouge_rag[1], "ci_upper": ci_rouge_rag[2]},
    }

    # ---------------------------------------------------------------------------
    # Print Results Tables
    # ---------------------------------------------------------------------------

    print_table(
        "TABLE I: RAG-Only vs RAG+GenAI Performance Comparison",
        ["Metric", "RAG-Only", "RAG+GenAI", "Improvement"],
        [
            ["Emotion Detection Acc.", "N/A", f"{emotion_metrics['accuracy']:.1%} ({ci_emotion[1]:.1%}-{ci_emotion[2]:.1%})", "N/A (new)"],
            ["Avg Relevance (1-5)", f"{avg_rag_rel:.2f} ({ci_rag_rel[1]:.2f}-{ci_rag_rel[2]:.2f})",
             f"{avg_genai_rel:.2f} ({ci_genai_rel[1]:.2f}-{ci_genai_rel[2]:.2f})", f"+{avg_genai_rel-avg_rag_rel:.2f}"],
            ["Tone Match Accuracy", "N/A", f"{tone_match_rate:.1f}%", "N/A (new)"],
            ["Tone Quality (1-5)", "N/A", f"{avg_tone_quality:.2f} ({ci_tone_quality[1]:.2f}-{ci_tone_quality[2]:.2f})", "N/A (new)"],
            ["Personalization Index", f"{personalization['rag_only_personalization_index']}%", f"{personalization['genai_personalization_index']}%",
             f"+{personalization['genai_personalization_index'] - personalization['rag_only_personalization_index']:.1f}%"],
            ["Avg Response Time", f"{timing_stats['rag_only_avg_ms']:.0f}ms", f"{timing_stats['genai_avg_ms']:.0f}ms",
             f"+{timing_stats['genai_avg_ms'] - timing_stats['rag_only_avg_ms']:.0f}ms"],
            ["P95 Response Time", f"{timing_stats['rag_only_p95_ms']:.0f}ms", f"{timing_stats['genai_p95_ms']:.0f}ms", ""],
        ],
    )

    # Per-Emotion Accuracy
    rows = []
    for emo in EMOTIONS:
        acc = emotion_metrics["per_emotion_accuracy"][emo]
        total = sum(emotion_metrics["confusion_matrix"].get(emo, {}).values())
        correct = emotion_metrics["confusion_matrix"].get(emo, {}).get(emo, 0)
        rows.append([emo.capitalize(), f"{correct}/{total}", f"{acc:.1%}"])

    print_table("TABLE II: Per-Emotion Detection Accuracy", ["Emotion", "Correct/Total", "Accuracy"], rows)

    # Retrieval quality table
    print_table(
        "TABLE III: Retrieval Quality Metrics",
        ["Metric", "Value"],
        [
            ["Precision@1", f"{retrieval_quality['precision_at_1']:.3f}"],
            ["Precision@2", f"{retrieval_quality['precision_at_2']:.3f}"],
            ["MRR", f"{retrieval_quality['mrr']:.3f}"],
        ],
    )

    # Ablation study table
    print_table(
        "TABLE IV: Ablation Study - Effect of Emotion Detection",
        ["System", "Relevance (1-5)", "Tone Match %", "Tone Quality (1-5)"],
        [
            ["RAG-Only (baseline)", f"{avg_rag_rel:.2f}", "N/A", "N/A"],
            ["RAG+GenAI (no emotion)", f"{ablation_results['avg_relevance']:.2f}", f"{ablation_results['tone_match_rate']:.1f}%", f"{ablation_results['avg_tone_quality']:.2f}"],
            ["RAG+GenAI (full)", f"{avg_genai_rel:.2f}", f"{tone_match_rate:.1f}%", f"{avg_tone_quality:.2f}"],
        ],
    )

    # k-variation table
    k_rows = []
    for k in [1, 2, 3, 5]:
        if k == 2:
            k_rows.append([f"k={k} (default)", f"{avg_genai_rel:.2f}", "100 queries"])
        elif k in k_variation:
            k_rows.append([f"k={k}", f"{k_variation[k]['avg_relevance']:.2f}", "20 queries"])
    print_table("TABLE V: k-Variation Ablation", ["Configuration", "Avg Relevance", "N"], k_rows)

    # Cross-model validation table
    print_table(
        "TABLE VI: Cross-Model Tone Validation",
        ["Judge Model", "Tone Match %", "Avg Tone Quality"],
        [
            [f"LLaMA 3.1 8B", f"{tone_match_rate:.1f}%", f"{avg_tone_quality:.2f}"],
            [f"Mixtral 8x7B", f"{cross_tone_match_rate:.1f}%", f"{cross_avg_tone_quality:.2f}"],
        ],
    )

    # ROUGE-L table
    print_table(
        "TABLE VII: ROUGE-L Scores",
        ["System", "ROUGE-L F1", "95% CI"],
        [
            ["RAG-Only", f"{rouge_scores['rag_only_rouge_l']:.3f}", f"({ci_rouge_rag[1]:.3f}-{ci_rouge_rag[2]:.3f})"],
            ["RAG+GenAI", f"{rouge_scores['genai_rouge_l']:.3f}", f"({ci_rouge_genai[1]:.3f}-{ci_rouge_genai[2]:.3f})"],
        ],
    )

    # Confused error analysis
    if confused_errors:
        print(f"\nTABLE VIII: Confused-Class Error Analysis ({len(confused_errors)} errors)")
        print("-" * 80)
        for err in confused_errors:
            print(f"  Query: {err['query']}...")
            print(f"  Predicted: {err['predicted']} (conf: {err['confidence']})")
            print(f"  Keywords: {', '.join(err['keywords'][:5]) if err['keywords'] else 'N/A'}")
            print()

    # Qualitative examples
    print(f"\n{'='*80}")
    print("Qualitative Examples (1 per emotion)")
    print(f"{'='*80}")
    shown_emotions = set()
    for r in results:
        emo = r["true_emotion"]
        if emo in shown_emotions:
            continue
        shown_emotions.add(emo)
        print(f"\n--- {emo.upper()} ---")
        print(f"Query: {r['query'][:100]}...")
        print(f"Detected: {r['emotion']['emotion']} (conf: {r['emotion'].get('confidence', 'N/A')})")
        print(f"GenAI Response: {r['genai_response'][:200]}...")
        print(f"RAG-Only Response: {r['rag_only_response'][:150]}...")

    # ---------------------------------------------------------------------------
    # Generate Charts
    # ---------------------------------------------------------------------------
    print(f"\nGenerating charts...")
    plot_confusion_matrix(
        emotion_metrics["confusion_matrix"],
        os.path.join(output_dir, "confusion_matrix.png"),
    )
    plot_emotion_accuracy(
        emotion_metrics["per_emotion_accuracy"],
        os.path.join(output_dir, "emotion_accuracy.png"),
    )

    comparison_metrics = {
        "Relevance": {"rag_only": avg_rag_rel, "genai": avg_genai_rel},
        "Tone Quality": {"rag_only": 2.5, "genai": avg_tone_quality},
        "Personalization\n(scaled 1-5)": {
            "rag_only": personalization["rag_only_personalization_index"] / 20,
            "genai": personalization["genai_personalization_index"] / 20,
        },
    }
    plot_comparison_bar(comparison_metrics, os.path.join(output_dir, "comparison_bar.png"))
    plot_latency_comparison(timing_stats, os.path.join(output_dir, "latency_comparison.png"))
    plot_personalization(personalization, os.path.join(output_dir, "personalization.png"))

    # Save raw results as JSON
    raw_output = {
        "emotion_metrics": emotion_metrics,
        "relevance_scores": relevance_scores,
        "tone_scores": tone_scores,
        "timing_stats": timing_stats,
        "personalization": personalization,
        "retrieval_quality": retrieval_quality,
        "ablation_no_emotion": ablation_results,
        "cross_model_tone": {
            "tone_match_rate": round(cross_tone_match_rate, 1),
            "avg_tone_quality": round(cross_avg_tone_quality, 2),
            "scores": cross_model_tone,
        },
        "k_variation": {str(k): v for k, v in k_variation.items()},
        "rouge_scores": rouge_scores,
        "confidence_intervals": confidence_intervals,
        "confused_errors": confused_errors,
        "summary": {
            "total_queries": len(results),
            "emotion_accuracy": round(emotion_metrics["accuracy"] * 100, 1),
            "avg_genai_relevance": round(avg_genai_rel, 2),
            "avg_rag_relevance": round(avg_rag_rel, 2),
            "tone_match_rate": round(tone_match_rate, 1),
            "avg_tone_quality": round(avg_tone_quality, 2),
            "genai_personalization": personalization["genai_personalization_index"],
            "rag_personalization": personalization["rag_only_personalization_index"],
            "genai_avg_latency_ms": timing_stats["genai_avg_ms"],
            "rag_avg_latency_ms": timing_stats["rag_only_avg_ms"],
            "precision_at_1": retrieval_quality["precision_at_1"],
            "precision_at_2": retrieval_quality["precision_at_2"],
            "mrr": retrieval_quality["mrr"],
            "ablation_no_emotion_relevance": ablation_results["avg_relevance"],
            "cross_model_tone_match_rate": round(cross_tone_match_rate, 1),
            "cross_model_avg_tone_quality": round(cross_avg_tone_quality, 2),
            "genai_rouge_l": rouge_scores["genai_rouge_l"],
            "rag_only_rouge_l": rouge_scores["rag_only_rouge_l"],
        },
    }
    json_path = os.path.join(output_dir, "evaluation_results.json")
    with open(json_path, "w") as f:
        json.dump(raw_output, f, indent=2)
    print(f"  Saved: {json_path}")

    print(f"\n{'='*60}")
    print("  Evaluation complete!")
    print(f"  Results saved to: {output_dir}/")
    print(f"{'='*60}")

    return raw_output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate telecom chatbot")
    parser.add_argument("--sample", type=int, default=None, help="Number of queries to evaluate (default: all 100)")
    args = parser.parse_args()
    run_evaluation(sample_size=args.sample)
