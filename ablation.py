"""Task 5: Ablation study on public_test, changing one component at a time from B0 to V5.

Usage:
    python3 ablation.py                  # full run (with DeepSeek API key in .env)
    python3 ablation.py --offline        # retrieval-only dry run (no LLM calls)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

import hw4


def _configure_openrouter_if_needed() -> None:
    """If DEEPSEEK_API_KEY is an OpenRouter key (sk-or-*), route local ablation calls via OpenRouter."""
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key.startswith("sk-or-"):
        def _openrouter_chat(usage, temperature, thinking, max_tokens):
            return ChatDeepSeek(
                model="deepseek/deepseek-v4-flash",
                api_key=key,
                api_base="https://openrouter.ai/api/v1",
                temperature=temperature,
                max_tokens=max_tokens,
                max_retries=3,
                extra_body={"reasoning": {"enabled": bool(thinking)}},
                callbacks=[usage],
            )
        hw4._chat = _openrouter_chat
        hw4._generator = None


# -----------------------------------------------------------------------------
# B0: Naive RAG components (Tutorial 7, Section 2)
# -----------------------------------------------------------------------------

def b0_chunk_document(file_name: str, html: str) -> list[Document]:
    """Naive chunking: BeautifulSoup get_text() + RecursiveCharacterTextSplitter."""
    soup = BeautifulSoup(html, "html.parser")
    meta = hw4._extract_doc_metadata(file_name, soup)
    text = soup.get_text(" ", strip=True)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=hw4.MAX_CHUNK_CHARS,
        chunk_overlap=150,
    )
    return [
        Document(page_content=piece[: hw4.MAX_CHUNK_CHARS], metadata=dict(meta))
        for piece in splitter.split_text(text)
    ]


def b0_build_index(chunks: list[Document]) -> dict[str, Any]:
    """Naive BM25 index with lower-cased whitespace tokens over the whole corpus."""
    tokenized = [c.page_content.lower().split() for c in chunks]
    return {"chunks": chunks, "bm25": BM25Okapi(tokenized)}


def b0_retrieve(index: dict[str, Any], question: str) -> list[Document]:
    """Naive BM25 top-5 over the whole corpus, no query parsing, never []."""
    scores = index["bm25"].get_scores(question.lower().split())
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[: hw4.MAX_RETRIEVED]
    return [index["chunks"][i] for i in top_idx]


# -----------------------------------------------------------------------------
# Incremental variants V1..V5 (each changing ONE component over the previous)
# -----------------------------------------------------------------------------

def v2_retrieve(index: dict[str, Any], question: str) -> list[Document]:
    """V2: V1 + improved tokenizer/synonyms + structural boosts (still whole-corpus, no metadata filter)."""
    chunks = index["chunks"]
    all_idx = list(range(len(chunks)))
    ranked = hw4._score_subset(index, all_idx, question, doc_type="annual_report", fiscal_year=None)
    return [chunks[i] for _, i in ranked[: hw4.MAX_RETRIEVED]]


def v3_retrieve(index: dict[str, Any], question: str) -> list[Document]:
    """V3: V2 + parse_query + metadata filtering + per-company comparison retrieval (no abstention)."""
    parsed = hw4.parse_query(question)
    companies = parsed.get("companies") or []
    fiscal_year = hw4.as_year(parsed.get("fiscal_year")) if parsed.get("fiscal_year") is not None else None
    doc_type = parsed.get("doc_type") or "annual_report"
    chunks = index["chunks"]

    valid_keys = [hw4.company_key(c) for c in companies if hw4.company_key(c) in index["by_company"]]
    if valid_keys:
        if len(valid_keys) == 1:
            subset = hw4._select_candidate_indices(index, valid_keys[0], doc_type, fiscal_year)
            ranked = hw4._score_subset(index, subset, question, doc_type, fiscal_year)
            return [chunks[i] for _, i in ranked[: hw4.MAX_RETRIEVED]]
        per_comp = []
        for ck in valid_keys:
            subset = hw4._select_candidate_indices(index, ck, doc_type, fiscal_year)
            ranked = hw4._score_subset(index, subset, question, doc_type, fiscal_year)
            per_comp.append([chunks[i] for _, i in ranked[:3]])
        out: list[Document] = []
        for r in range(3):
            for lst in per_comp:
                if r < len(lst):
                    out.append(lst[r])
                    if len(out) >= hw4.MAX_RETRIEVED:
                        return out
        return out

    # Never return [] in V3: fall back to global BM25
    return v2_retrieve(index, question)


def v4_retrieve(index: dict[str, Any], question: str) -> list[Document]:
    """V4: V3 + deterministic abstention rules (unknown company & uncovered fiscal year)."""
    parsed = hw4.parse_query(question)
    companies = parsed.get("companies") or []
    fiscal_year = hw4.as_year(parsed.get("fiscal_year")) if parsed.get("fiscal_year") is not None else None
    doc_type = parsed.get("doc_type") or "annual_report"
    chunks = index["chunks"]

    if companies:
        company_keys = [hw4.company_key(c) for c in companies]
        for ck in company_keys:
            if ck not in index["by_company"]:
                return []
        for ck in company_keys:
            if not hw4._year_is_covered(index, ck, doc_type, fiscal_year):
                return []
        if len(company_keys) == 1:
            subset = hw4._select_candidate_indices(index, company_keys[0], doc_type, fiscal_year)
            ranked = hw4._score_subset(index, subset, question, doc_type, fiscal_year)
            return [chunks[i] for _, i in ranked[: hw4.MAX_RETRIEVED]]
        per_comp = []
        for ck in company_keys:
            subset = hw4._select_candidate_indices(index, ck, doc_type, fiscal_year)
            ranked = hw4._score_subset(index, subset, question, doc_type, fiscal_year)
            per_comp.append([chunks[i] for _, i in ranked[:3]])
        out: list[Document] = []
        for r in range(3):
            for lst in per_comp:
                if r < len(lst):
                    out.append(lst[r])
                    if len(out) >= hw4.MAX_RETRIEVED:
                        return out
        return out

    return v2_retrieve(index, question)


def evaluate_variant(
    name: str,
    desc: str,
    corpus: dict[str, str],
    questions: dict[str, str],
    ground_truth: dict[str, dict],
    chunk_fn: Callable[[str, str], list[Document]],
    index_fn: Callable[[list[Document]], Any],
    retrieve_fn: Callable[[Any, str], list[Document]],
    offline: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    all_chunks = [c for f in sorted(corpus) for c in chunk_fn(f, corpus[f])]
    index = index_fn(all_chunks)

    retrieved = {qid: retrieve_fn(index, q)[: hw4.MAX_RETRIEVED] for qid, q in questions.items()}

    if offline:
        answers = {qid: ("NOT_FOUND" if not retrieved[qid] else "") for qid in questions}
    else:
        def _ans(qid: str) -> str:
            try:
                return hw4.generate(questions[qid], retrieved[qid])
            except Exception:
                return ""
        with ThreadPoolExecutor(max_workers=8) as pool:
            answers = dict(zip(questions, pool.map(_ans, questions)))

    elapsed = time.perf_counter() - t0

    ans_qids = [qid for qid in questions if ground_truth[qid]["evidence"]]
    unans_qids = [qid for qid in questions if not ground_truth[qid]["evidence"]]

    recall = sum(hw4.retrieval_hit(retrieved[qid], ground_truth[qid]) for qid in ans_qids) / len(ans_qids)
    kept = sum(bool(retrieved[qid]) for qid in ans_qids) / len(ans_qids)
    rejected = sum(not retrieved[qid] for qid in unans_qids) / len(unans_qids)
    abst_score = hw4.POINTS["3"] * hw4.clip(kept + rejected - 1)

    if offline:
        accuracy = None
        by_cat = {}
    else:
        accuracy = sum(hw4.answer_correct(answers[qid], ground_truth[qid]) for qid in questions) / len(questions)
        by_cat = {}
        for cat in ("fact", "table", "comparison", "unanswerable"):
            qids = [q for q in questions if ground_truth[q]["category"] == cat]
            by_cat[cat] = sum(hw4.answer_correct(answers[q], ground_truth[q]) for q in qids) / len(qids)

    return {
        "name": name,
        "desc": desc,
        "chunks": len(all_chunks),
        "recall": recall,
        "kept": kept,
        "rejected": rejected,
        "abst_points": abst_score,
        "accuracy": accuracy,
        "by_cat": by_cat,
        "seconds": round(elapsed, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 5: Ablation study for FTEC5660 HW4")
    parser.add_argument("--data-folder", default="public_test")
    parser.add_argument("--offline", action="store_true", help="Skip LLM generator calls (retrieval metrics only)")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = hw4.load_corpus(folder / "corpus")
    questions = hw4.load_json(folder / "questions.json")
    ground_truth = hw4.load_json(folder / "ground_truth.json")

    offline = args.offline or not hw4._has_api_key()
    if offline and not args.offline:
        print("NOTE: DEEPSEEK_API_KEY not set; running in --offline mode (retrieval metrics only).")
    elif not offline:
        _configure_openrouter_if_needed()

    variants = [
        ("B0", "Naive RAG (get_text, RecursiveCharacterTextSplitter, raw BM25, no filter/abstention)",
         b0_chunk_document, b0_build_index, b0_retrieve),
        ("V1", "+ table_to_text & section-aware chunking with contextual headers",
         hw4.chunk_document, b0_build_index, b0_retrieve),
        ("V2", "+ improved tokenizer, financial synonyms & structural boosts",
         hw4.chunk_document, hw4.build_index, v2_retrieve),
        ("V3", "+ parse_query, metadata filtering & per-company comparison retrieval",
         hw4.chunk_document, hw4.build_index, v3_retrieve),
        ("V4", "+ deterministic abstention (unknown company & uncovered fiscal year)",
         hw4.chunk_document, hw4.build_index, v4_retrieve),
        ("V5", "+ LLM answerability verifier & reranker (full hw4.py)",
         hw4.chunk_document, hw4.build_index, hw4.retrieve),
    ]

    results = []
    for name, desc, c_fn, i_fn, r_fn in variants:
        res = evaluate_variant(name, desc, corpus, questions, ground_truth, c_fn, i_fn, r_fn, offline=offline)
        results.append(res)
        acc_str = f"{res['accuracy']:.1%}" if res["accuracy"] is not None else "N/A (offline)"
        print(f"{name}: Recall@5={res['recall']:.1%} | Kept={res['kept']:.1%} | Rej={res['rejected']:.1%} | Acc={acc_str} | {res['seconds']}s")

    Path("ablation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Format Markdown table
    lines = [
        "| Variant | Change (relative to row above) | Recall@5 | Kept | Rejected | Task 3 (/10) | Accuracy (Task 4) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        acc_str = f"{r['accuracy']:.1%}" if r["accuracy"] is not None else "TBD (run with API key)"
        lines.append(
            f"| **{r['name']}** | {r['desc']} | {r['recall']:.1%} | {r['kept']:.1%} | {r['rejected']:.1%} | "
            f"{r['abst_points']:.2f} | {acc_str} |"
        )
    md = "\n".join(lines) + "\n"
    Path("ablation_results.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
