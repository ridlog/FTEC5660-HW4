"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

from bs4 import BeautifulSoup, NavigableString, Tag
from rank_bm25 import BM25Okapi

# Global caches populated during a run (reset on new corpus / per question).
_CORPUS_COMPANIES: dict[str, str] = {}
_PARSE_CACHE: dict[str, dict] = {}

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "in", "is", "it", "its",
    "of", "on", "or", "that", "the", "their", "to", "was", "were", "what",
    "which", "who", "with", "usd", "millions", "million", "percent",
}

_SYNONYMS: dict[str, list[str]] = {
    "employees": ["headcount", "staff", "workforce", "people", "function"],
    "employee": ["employees", "headcount", "staff", "people"],
    "headcount": ["employees", "people"],
    "borrowing": ["borrowings", "debt", "loans"],
    "borrowings": ["borrowing", "debt", "loans"],
    "receivable": ["receivables", "trade"],
    "receivables": ["receivable", "trade"],
    "cash": ["equivalents", "balance", "sheet"],
    "cfo": ["chief", "financial", "officer"],
    "ceo": ["chief", "executive", "officer"],
    "audit": ["auditor", "independent", "audited", "llp"],
    "audited": ["auditor", "independent", "audit"],
    "auditor": ["audit", "independent", "audited"],
    "headquartered": ["headquarters", "city"],
    "headquarters": ["headquartered", "city"],
    "repurchase": ["buyback", "programme", "program", "share"],
    "guide": ["guidance", "outlook", "revenue", "growth"],
    "guided": ["guidance", "outlook", "revenue", "growth"],
    "guidance": ["guide", "outlook"],
    "inventories": ["inventory", "balance", "sheet"],
    "inventory": ["inventories", "balance", "sheet"],
    "rating": ["buy", "hold", "reduce", "investment"],
    "target": ["price", "12-month"],
    "forecast": ["estimates", "estimate", "summary", "fy2026e"],
    "segment": ["segments", "revenue"],
    "region": ["regions", "revenue"],
    "operating": ["income", "activities", "cash", "flow"],
    "equity": ["total", "balance", "sheet"],
    "assets": ["total", "balance", "sheet"],
    "gross": ["profit", "income", "statement"],
}


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def _tokenize(text: str, expand: bool = False) -> list[str]:
    """Tokenize text preserving numbers/decimals/tickers, removing stopwords."""
    text = unicodedata.normalize("NFKC", text).lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:[.,][0-9]+)?", text)
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
        # Light plural stripping for English words (length > 4)
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss") and tok.isalpha():
            tokens.append(tok[:-1])
        if expand and tok in _SYNONYMS:
            tokens.extend(_SYNONYMS[tok])
    return tokens


def _has_api_key() -> bool:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    return bool(key) and key != "your_key_here"


def _extract_json_obj(text: str) -> dict | None:
    """Extract the first JSON object from an LLM response."""
    text = text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = BeautifulSoup(table_html, "html.parser")
    table = soup.find("table") or soup

    lines: list[str] = []
    caption_tag = table.find("caption")
    if caption_tag:
        cap = _clean_ws(caption_tag.get_text(" ", strip=True))
        if cap:
            lines.append(cap)

    # Extract column headers from <thead> or the first <tr>.
    headers: list[str] = []
    body_rows: list[Tag] = []
    thead = table.find("thead")
    if thead:
        header_trs = thead.find_all("tr")
        if header_trs:
            # Handle single or multi-row headers by taking the last header row (or joining)
            header_cells = header_trs[-1].find_all(["th", "td"])
            headers = [_clean_ws(c.get_text(" ", strip=True)) for c in header_cells]
        tbody = table.find("tbody")
        if tbody:
            body_rows = tbody.find_all("tr")
        else:
            body_rows = [tr for tr in table.find_all("tr") if tr.find_parent("thead") is None]
    else:
        all_trs = table.find_all("tr")
        if all_trs:
            header_cells = all_trs[0].find_all(["th", "td"])
            headers = [_clean_ws(c.get_text(" ", strip=True)) for c in header_cells]
            body_rows = all_trs[1:]

    max_len = 400  # MAX_LINE_CHARS

    for tr in body_rows:
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        texts = [_clean_ws(c.get_text(" ", strip=True)) for c in cells]
        if not any(texts):
            continue

        # Section header row (e.g. <tr class="section"><th colspan="3">Assets</th></tr>)
        tr_classes = tr.get("class") or []
        if "section" in tr_classes or len(cells) == 1:
            sec_text = " ".join(t for t in texts if t)
            if sec_text:
                lines.append(sec_text[:max_len])
            continue

        row_label = texts[0]
        pairs: list[str] = []
        for idx in range(1, len(texts)):
            val = texts[idx]
            col = headers[idx] if idx < len(headers) else ""
            if col:
                pairs.append(f"{col}: {val}")
            else:
                pairs.append(val)

        if not pairs:
            if row_label:
                lines.append(row_label[:max_len])
            continue

        full_line = f"{row_label} | " + " | ".join(pairs)
        if len(full_line) <= max_len:
            lines.append(full_line)
        else:
            # Pack pairs into multiple lines, each prefixed with row_label, staying <= max_len.
            current = row_label
            for p in pairs:
                candidate = f"{current} | {p}"
                if len(candidate) <= max_len:
                    current = candidate
                else:
                    if current != row_label:
                        lines.append(current)
                    current = f"{row_label} | {p}"
            if current != row_label:
                lines.append(current)

    return "\n".join(lines)


def _extract_doc_metadata(file_name: str, soup: BeautifulSoup) -> dict[str, Any]:
    """Extract source, company, fiscal_year, doc_type from document HTML."""
    title_text = _clean_ws(soup.title.get_text(" ", strip=True)) if soup.title else ""
    h1_tag = soup.find("h1")
    h1_text = _clean_ws(h1_tag.get_text(" ", strip=True)) if h1_tag else ""
    h2_tag = soup.find("h2")
    h2_text = _clean_ws(h2_tag.get_text(" ", strip=True)) if h2_tag else ""
    subtitle_tag = soup.find("p", class_="subtitle")
    subtitle_text = _clean_ws(subtitle_tag.get_text(" ", strip=True)) if subtitle_tag else ""
    broker_tag = soup.find("div", class_="broker")

    head_blob = f"{title_text}\n{h1_text}\n{h2_text}\n{subtitle_text}"
    head_lower = head_blob.lower()

    # 1. doc_type
    if broker_tag is not None or "results review" in head_lower or "equity research" in head_lower:
        doc_type = "research_report"
    elif "earnings conference call" in head_lower or "earnings call" in head_lower:
        doc_type = "earnings_call"
    else:
        doc_type = "annual_report"

    # 2. company: from <h1>, stripping trailing parenthetical ticker e.g. "(TSX: BWE)" or "(SBWR)"
    company = re.sub(r"\s*\([^)]*\)\s*$", "", h1_text).strip()
    if not company:
        company = h1_text

    # 3. fiscal_year
    fiscal_year: int | None = None
    if doc_type == "annual_report":
        for pattern in (
            r"Annual Report\s+(20\d{2})",
            r"fiscal year ended.*?(20\d{2})",
            r"FY\s*(20\d{2})",
            r"\b(20\d{2})\b",
        ):
            m = re.search(pattern, head_blob, flags=re.IGNORECASE)
            if m:
                fiscal_year = int(m.group(1))
                break
    elif doc_type == "earnings_call":
        for pattern in (
            r"Full Year\s+(20\d{2})",
            r"FY\s*(20\d{2})",
            r"Q4\s+(?:and\s+Full\s+Year\s+)?(20\d{2})",
            r"\b(20\d{2})\b",
        ):
            m = re.search(pattern, f"{h2_text}\n{title_text}", flags=re.IGNORECASE)
            if m:
                fiscal_year = int(m.group(1))
                break
    else:  # research_report
        for pattern in (
            r"FY\s*(20\d{2})\s+results\s+review",
            r"FY\s*(20\d{2})",
            r"\b(20\d{2})\b",
        ):
            m = re.search(pattern, f"{h2_text}\n{title_text}", flags=re.IGNORECASE)
            if m:
                fiscal_year = int(m.group(1))
                break

    if fiscal_year is None:
        body_head = _clean_ws(soup.get_text(" ", strip=True))[:1000]
        m = re.search(r"\b(20\d{2})\b", body_head)
        fiscal_year = int(m.group(1)) if m else 2025

    return {
        "source": file_name,
        "company": company,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type,
    }


def _split_text_block(header: str, text: str, max_chars: int = 1500, overlap: int = 120) -> list[str]:
    """Split a long text block into chunks <= max_chars, prefixing each with header."""
    avail = max_chars - len(header)
    if avail <= 100:
        header = header[:120]
        avail = max_chars - len(header)
    if len(text) <= avail:
        return [header + text]

    # Split by paragraphs / lines first, then by sentences / words if a single line is too long.
    pieces: list[str] = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) <= avail:
            pieces.append(para)
        else:
            # Sentence split
            sents = re.split(r"(?<=[.!?])\s+", para)
            for s in sents:
                if len(s) <= avail:
                    pieces.append(s)
                else:
                    # Hard word-boundary split
                    start = 0
                    while start < len(s):
                        end = min(len(s), start + avail)
                        if end < len(s):
                            sp = s.rfind(" ", start, end)
                            if sp > start + avail // 2:
                                end = sp
                        pieces.append(s[start:end].strip())
                        start = end

    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for p in pieces:
        add_len = len(p) + (1 if buf else 0)
        if buf and buf_len + add_len > avail:
            joined = "\n".join(buf)
            chunks.append(header + joined)
            # Keep small trailing overlap from previous chunk if it fits
            if overlap > 0 and len(buf[-1]) <= overlap:
                buf = [buf[-1], p]
                buf_len = len(buf[0]) + 1 + len(p)
            else:
                buf = [p]
                buf_len = len(p)
        else:
            buf.append(p)
            buf_len += add_len
    if buf:
        chunks.append(header + "\n".join(buf))
    return chunks


def _split_table_block(header: str, table_text: str, max_chars: int = 1500) -> list[str]:
    """Split table_to_text output on line boundaries, repeating header and caption on each part."""
    if len(header) + len(table_text) <= max_chars:
        return [header + table_text]

    lines = [ln for ln in table_text.splitlines() if ln.strip()]
    if not lines:
        return []
    caption = lines[0]
    prefix = header + caption + "\n"
    if len(prefix) >= max_chars - 100:
        prefix = header
        data_lines = lines
    else:
        data_lines = lines[1:]

    avail = max_chars - len(prefix)
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for ln in data_lines:
        ln = ln[:avail]
        add_len = len(ln) + (1 if buf else 0)
        if buf and buf_len + add_len > avail:
            chunks.append(prefix + "\n".join(buf))
            buf = [ln]
            buf_len = len(ln)
        else:
            buf.append(ln)
            buf_len += add_len
    if buf:
        chunks.append(prefix + "\n".join(buf))
    return chunks


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    soup = BeautifulSoup(html, "html.parser")
    base_meta = _extract_doc_metadata(file_name, soup)

    # Record company in corpus registry for parse_query / retrieval awareness
    ck = company_key(base_meta["company"])
    if ck:
        _CORPUS_COMPANIES[ck] = base_meta["company"]

    # Remove navigation, styles, scripts
    for tag in soup.find_all(["nav", "style", "script"]):
        tag.decompose()

    root = soup.body or soup
    h2_title = ""
    h3_title = ""

    def current_section() -> str:
        if h2_title and h3_title:
            return f"{h2_title} > {h3_title}"
        return h2_title or h3_title or "Overview"

    # Collect ordered blocks: (kind, section, text)
    blocks: list[tuple[str, str, str]] = []

    def walk(node: Tag) -> None:
        nonlocal h2_title, h3_title
        for child in node.children:
            if isinstance(child, NavigableString):
                txt = _clean_ws(str(child))
                if txt:
                    blocks.append(("text", current_section(), txt))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name.lower()
            if name in ("nav", "style", "script", "head"):
                continue
            if name == "table":
                t_txt = table_to_text(str(child))
                if t_txt:
                    blocks.append(("table", current_section(), t_txt))
            elif name == "h1":
                txt = _clean_ws(child.get_text(" ", strip=True))
                if txt:
                    blocks.append(("text", "Overview", txt))
            elif name == "h2":
                txt = _clean_ws(child.get_text(" ", strip=True))
                if txt:
                    h2_title = txt
                    h3_title = ""
                    blocks.append(("heading", current_section(), txt))
            elif name == "h3":
                txt = _clean_ws(child.get_text(" ", strip=True))
                if txt:
                    h3_title = txt
                    blocks.append(("heading", current_section(), txt))
            elif name == "p":
                txt = _clean_ws(child.get_text(" ", strip=True))
                if txt:
                    blocks.append(("text", current_section(), txt))
            elif name in ("ul", "ol"):
                items = [_clean_ws(li.get_text(" ", strip=True)) for li in child.find_all("li", recursive=False)]
                items = [f"- {it}" for it in items if it]
                if items:
                    blocks.append(("text", current_section(), "\n".join(items)))
            else:
                walk(child)

    walk(root)

    chunks: list[Document] = []
    text_buf: list[str] = []
    buf_section = "Overview"

    def make_header(section: str) -> str:
        dt_label = base_meta["doc_type"].replace("_", " ")
        return f"{base_meta['company']} | {dt_label} FY{base_meta['fiscal_year']} | {section}\n"

    def flush_text() -> None:
        nonlocal text_buf
        if not text_buf:
            return
        combined = "\n".join(text_buf).strip()
        text_buf = []
        if not combined:
            return
        header = make_header(buf_section)
        for piece in _split_text_block(header, combined, max_chars=MAX_CHUNK_CHARS, overlap=120):
            meta = dict(base_meta)
            meta["section"] = buf_section
            meta["is_table"] = False
            chunks.append(Document(page_content=piece[:MAX_CHUNK_CHARS], metadata=meta))

    for kind, section, text in blocks:
        if kind == "table":
            flush_text()
            header = make_header(section)
            for piece in _split_table_block(header, text, max_chars=MAX_CHUNK_CHARS):
                meta = dict(base_meta)
                meta["section"] = section
                meta["is_table"] = True
                chunks.append(Document(page_content=piece[:MAX_CHUNK_CHARS], metadata=meta))
        elif kind == "heading":
            # Keep short top-of-document overview (e.g. broker line + H1) merged with the first section heading
            # so broker name stays attached to rating/target price in research reports.
            if buf_section == "Overview" and sum(len(x) for x in text_buf) < 400:
                buf_section = section
                text_buf.append(text)
            else:
                flush_text()
                buf_section = section
        else:
            if section != buf_section and text_buf:
                flush_text()
                buf_section = section
            else:
                buf_section = section
            text_buf.append(text)

    flush_text()
    return chunks


def _parse_query_rules(question: str) -> dict:
    """Deterministic rule-based parser (also used as fallback/validation)."""
    q_low = question.lower()

    # 1. doc_type
    if any(k in q_low for k in ("earnings call", "conference call", "earnings conference call")):
        doc_type = "earnings_call"
    elif any(k in q_low for k in ("results review", "target price", "investment rating", "rating does", "forecast")):
        doc_type = "research_report"
    else:
        doc_type = "annual_report"

    # 2. fiscal_year
    years = re.findall(r"\b(?:FY\s*)?(20\d{2})\b", question, flags=re.IGNORECASE)
    fiscal_year: int | None = int(years[-1]) if years else None

    # 3. companies
    companies: list[str] = []

    # Pattern A: comparison "... : Company A or Company B?"
    m_cmp = re.search(r":\s*([A-Z][A-Za-z0-9&.\- ]+?)\s+or\s+([A-Z][A-Za-z0-9&.\- ]+?)\??$", question)
    if m_cmp:
        companies = [m_cmp.group(1).strip(), m_cmp.group(2).strip()]
    else:
        # Pattern B: possessive "Company's" or "Company'" (skip broker if followed by "results review")
        # Also handle "did X hold/report/generate/spend/earn", "is X headquartered", "for X", "give X in"
        patterns = [
            r"(?:give|set for|forecast for)\s+([A-Z][A-Za-z0-9&.\- ]+?)(?:'s|'|\s+in\b|,|\?|$)",
            r"\b(?:did|does)\s+([A-Z][A-Za-z0-9&.\- ]+?)\s+(?:hold|report|generate|spend|earn|announce|have)\b",
            r"\bis\s+([A-Z][A-Za-z0-9&.\- ]+?)\s+headquartered\b",
            r"\baudited\s+([A-Z][A-Za-z0-9&.\- ]+?)(?:'s|')\s+financial\b",
            r"\b(?:was|were|of|did)\s+(?:the\s+value\s+of\s+)?([A-Z][A-Za-z0-9&.\- ]+?)(?:'s|')\s+",
        ]
        for pat in patterns:
            m = re.search(pat, question)
            if m:
                cand = m.group(1).strip()
                # Strip trailing possessive if captured
                cand = re.sub(r"(?:'s|')$", "", cand).strip()
                if cand and cand.lower() not in ("its", "the", "a"):
                    companies = [cand]
                    break

    return {
        "companies": companies,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type,
    }


_PARSE_PROMPT = """Extract structured metadata from the following financial question.
Return ONLY a valid JSON object with exactly these three keys:
- "companies": a JSON list of every company the question asks about, exactly as named in the question. Include companies even if they sound unfamiliar or might not exist. Do NOT include brokerage/research firms (e.g. BuyFin Capital, Kowloon Peak Securities, Meridian Equity Research, Harbourline Securities) or audit firms.
- "fiscal_year": the fiscal year the question asks about as an integer (e.g. "FY2024" -> 2024, "31 December 2024" -> 2024, "FY2026" -> 2026), or null if no year is mentioned.
- "doc_type": one of "annual_report", "earnings_call", or "research_report".
  * Use "earnings_call" if the question asks about an earnings call / conference call.
  * Use "research_report" if the question asks about a broker's rating, target price, forecast, or results review.
  * Otherwise use "annual_report".

Question: {question}

JSON:"""


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    if question in _PARSE_CACHE:
        return _PARSE_CACHE[question]

    fallback = _parse_query_rules(question)
    result = fallback

    if _has_api_key():
        try:
            llm = make_llm(temperature=0.0, thinking=False, max_tokens=200)
            resp = str(llm.invoke(_PARSE_PROMPT.format(question=question)).content)
            obj = _extract_json_obj(resp)
            if isinstance(obj, dict):
                comps = obj.get("companies")
                if isinstance(comps, str):
                    comps = [comps]
                if not isinstance(comps, list) or not all(isinstance(c, str) for c in comps):
                    comps = fallback["companies"]
                else:
                    comps = [c.strip() for c in comps if c.strip()]

                fy = obj.get("fiscal_year")
                fy = as_year(fy) if fy is not None else None

                dt = obj.get("doc_type")
                if dt not in DOC_TYPES:
                    dt = fallback["doc_type"]

                result = {"companies": comps, "fiscal_year": fy, "doc_type": dt}
        except Exception:
            result = fallback

    _PARSE_CACHE[question] = result
    return result


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    tokenized = [_tokenize(c.page_content, expand=False) for c in chunks]
    global_bm25 = BM25Okapi(tokenized) if tokenized else None

    # Group chunk indices by company_key, (company_key, doc_type), and track covered years
    by_company: dict[str, list[int]] = {}
    by_company_type: dict[tuple[str, str], list[int]] = {}
    company_years_by_type: dict[tuple[str, str], set[int]] = {}

    for idx, c in enumerate(chunks):
        meta = c.metadata or {}
        ck = company_key(meta.get("company", ""))
        dt = meta.get("doc_type", "")
        fy = as_year(meta.get("fiscal_year"))
        by_company.setdefault(ck, []).append(idx)
        by_company_type.setdefault((ck, dt), []).append(idx)
        if fy is not None:
            company_years_by_type.setdefault((ck, dt), set()).add(fy)

    return {
        "chunks": chunks,
        "tokenized": tokenized,
        "global_bm25": global_bm25,
        "by_company": by_company,
        "by_company_type": by_company_type,
        "company_years_by_type": company_years_by_type,
    }


def _year_is_covered(index: dict, ck: str, doc_type: str, fiscal_year: int | None) -> bool:
    """Check whether fiscal_year can possibly be answered by this company's documents."""
    if fiscal_year is None:
        return True
    years = index["company_years_by_type"].get((ck, doc_type), set())
    if not years:
        # Fallback: check all years of this company
        all_years = set()
        for (c_k, _), ys in index["company_years_by_type"].items():
            if c_k == ck:
                all_years |= ys
        years = all_years
    if not years:
        return False

    if doc_type == "annual_report":
        # Each annual report FY(Y) covers Y and Y-1.
        covered = set()
        for y in years:
            covered.add(y)
            covered.add(y - 1)
        return fiscal_year in covered
    elif doc_type == "earnings_call":
        # Q4 FY(Y) earnings call covers Y, Y-1, and Y+1 (outlook/guidance).
        covered = set()
        for y in years:
            covered.update((y - 1, y, y + 1))
        return fiscal_year in covered
    else:  # research_report
        # FY(Y) results review covers Y-1, Y, Y+1, Y+2 (historical + 2-year estimates).
        covered = set()
        for y in years:
            covered.update((y - 1, y, y + 1, y + 2))
        return fiscal_year in covered


def _select_candidate_indices(index: dict, ck: str, doc_type: str, fiscal_year: int | None) -> list[int]:
    """Filter chunk indices for one company by doc_type and fiscal_year."""
    indices = index["by_company_type"].get((ck, doc_type), [])
    if not indices:
        indices = index["by_company"].get(ck, [])
    if not indices:
        return []

    if doc_type == "annual_report" and fiscal_year is not None:
        chunks = index["chunks"]
        exact = [i for i in indices if as_year(chunks[i].metadata.get("fiscal_year")) == fiscal_year]
        next_yr = [i for i in indices if as_year(chunks[i].metadata.get("fiscal_year")) == fiscal_year + 1]
        if exact:
            # Prefer exact fiscal_year report (has both exact tables and that year's governance/CFO).
            return exact
        if next_yr:
            # Prior-year column (e.g. FY2023 in FY2024 annual report).
            return next_yr
    return indices


def _score_subset(index: dict, subset_indices: list[int], question: str, doc_type: str, fiscal_year: int | None) -> list[tuple[float, int]]:
    """Score a subset of chunk indices with BM25 + structural boosts."""
    if not subset_indices:
        return []
    sub_tokens = [index["tokenized"][i] for i in subset_indices]
    bm25 = BM25Okapi(sub_tokens)
    q_tokens = _tokenize(question, expand=True)
    scores = bm25.get_scores(q_tokens)

    q_low = question.lower()
    wants_number = any(k in q_low for k in (
        "usd", "million", "how much", "how many", "more", "higher", "value of",
        "revenue", "income", "profit", "assets", "cash", "equity", "borrowing",
        "receivable", "inventories", "employees", "segment", "percent",
    ))
    wants_person = any(k in q_low for k in ("who was", "chief financial officer", "chief executive officer", "cfo", "ceo", "audit firm", "audited"))
    wants_hq = "headquartered" in q_low or "headquarters" in q_low

    chunks = index["chunks"]
    ranked: list[tuple[float, int]] = []
    for pos, idx in enumerate(subset_indices):
        c = chunks[idx]
        meta = c.metadata or {}
        sec = (meta.get("section") or "").lower()
        is_table = bool(meta.get("is_table"))
        s = float(scores[pos])

        # Prefer exact tables over rounded narrative (Letter to shareholders) for numerical annual-report queries.
        if doc_type == "annual_report":
            if wants_number:
                if is_table:
                    s += 1.5
                if "letter to shareholders" in sec:
                    s -= 2.0
                if "risk factors" in sec:
                    s -= 1.0
            if wants_person:
                if "corporate governance" in sec:
                    s += 3.0
                if is_table and ("corporate governance" in sec):
                    s += 1.0
            if wants_hq and "overview" in sec:
                s += 3.0
        elif doc_type == "research_report":
            if "forecast" in q_low and is_table:
                s += 1.5
            if any(k in q_low for k in ("rating", "target price")) and "overview" in sec:
                s += 2.0
            # Avoid peer valuation table unless comparing peers
            if "peer valuation" in c.page_content.lower():
                s -= 2.0

        # Small boost if the requested year literally appears in the chunk
        if fiscal_year is not None and str(fiscal_year) in c.page_content:
            s += 0.5

        ranked.append((s, idx))

    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked


_VERIFY_PROMPT = """You are a strict financial document retrieval verifier and reranker.
Given a question and numbered candidate passages from company reports, decide:
1. Does the candidate set ACTUALLY contain the specific fact or figure needed to answer the question (for the exact company, fiscal year, and metric/item asked)?
   - Be strict about undisclosed metrics (e.g. lobbying expenses, carbon offsets, customer churn, largest single customer revenue): if no passage actually states that specific metric, set "answerable": false.
   - For a comparison between two companies, BOTH companies' relevant figures must be present.
   - Do NOT confuse rounded figures in a Letter to Shareholders with exact table figures if a table is available.
2. If answerable is true, select the 1 to {max_k} best passage numbers (most relevant first) that directly contain the answer. For a comparison, include at least one passage for each company.

Return ONLY valid JSON: {{"answerable": true/false, "selected": [1, 2, ...]}}

Question: {question}

Candidate passages:
{passages}

JSON:"""


def _llm_verify_and_rerank(question: str, candidates: list[Document], max_k: int = 5) -> list[Document]:
    """Use the LLM to check answerability (catching undisclosed metrics) and rerank top chunks."""
    if not candidates or not _has_api_key():
        return candidates[:max_k]

    parts = []
    for i, c in enumerate(candidates, 1):
        meta = c.metadata or {}
        hdr = f"source: {meta.get('source')} | company: {meta.get('company')} | fiscal_year: {meta.get('fiscal_year')} | doc_type: {meta.get('doc_type')}"
        parts.append(f"[{i}] {hdr}\n{c.page_content}")
    passages_text = "\n\n".join(parts)

    try:
        llm = make_llm(temperature=0.0, thinking=False, max_tokens=150)
        resp = str(llm.invoke(_VERIFY_PROMPT.format(
            max_k=max_k,
            question=question,
            passages=passages_text,
        )).content)
        obj = _extract_json_obj(resp)
        if isinstance(obj, dict):
            if obj.get("answerable") is False:
                return []
            sel = obj.get("selected")
            if isinstance(sel, list) and sel:
                chosen: list[Document] = []
                seen: set[int] = set()
                for item in sel:
                    if isinstance(item, int) and 1 <= item <= len(candidates) and item not in seen:
                        seen.add(item)
                        chosen.append(candidates[item - 1])
                        if len(chosen) >= max_k:
                            break
                if chosen:
                    return chosen
    except Exception:
        pass
    return candidates[:max_k]


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    if not index or not index.get("chunks"):
        return []

    parsed = parse_query(question)
    companies = parsed.get("companies") or []
    fiscal_year = as_year(parsed.get("fiscal_year")) if parsed.get("fiscal_year") is not None else None
    doc_type = parsed.get("doc_type") or "annual_report"

    chunks: list[Document] = index["chunks"]

    # 1. Abstention check A: if any named company is not in the corpus -> return []
    if companies:
        company_keys = [company_key(c) for c in companies]
        for ck in company_keys:
            if ck not in index["by_company"]:
                return []

        # 2. Abstention check B: if the requested fiscal year is not covered -> return []
        for ck in company_keys:
            if not _year_is_covered(index, ck, doc_type, fiscal_year):
                return []

        # 3. Retrieve per company (handles both single-company and comparison questions cleanly)
        candidates: list[Document] = []
        if len(company_keys) == 1:
            ck = company_keys[0]
            subset = _select_candidate_indices(index, ck, doc_type, fiscal_year)
            ranked = _score_subset(index, subset, question, doc_type, fiscal_year)
            candidates = [chunks[idx] for _, idx in ranked[:8]]
        else:
            # Comparison: interleave top candidates from each company so every company is represented
            per_comp_ranked = []
            for ck in company_keys:
                subset = _select_candidate_indices(index, ck, doc_type, fiscal_year)
                ranked = _score_subset(index, subset, question, doc_type, fiscal_year)
                per_comp_ranked.append([chunks[idx] for _, idx in ranked[:4]])
            # Interleave: rank 0 of each company, then rank 1 of each company, ...
            max_len = max((len(lst) for lst in per_comp_ranked), default=0)
            for r in range(max_len):
                for lst in per_comp_ranked:
                    if r < len(lst):
                        candidates.append(lst[r])

        if not candidates:
            return []

        # 4. Abstention check C (undisclosed metrics) + reranking via LLM
        return _llm_verify_and_rerank(question, candidates, max_k=MAX_RETRIEVED)

    # Fallback if no company was parsed: global BM25
    bm25 = index.get("global_bm25")
    if bm25 is None:
        return []
    scores = bm25.get_scores(_tokenize(question, expand=True))
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:8]
    candidates = [chunks[i] for i in top_idx]
    return _llm_verify_and_rerank(question, candidates, max_k=MAX_RETRIEVED)


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
