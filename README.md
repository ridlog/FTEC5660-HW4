# FTEC5660 Homework 4 — Retrieval for Financial RAG

## Setup & Running

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env

# Run full evaluation (Tasks 1–4)
python3 hw4.py --data-folder public_test

# Run Task 5 ablation study (B0 → V5)
python3 ablation.py --data-folder public_test
```

---

## Homework 4 solution

### Pipeline Architecture

```mermaid
flowchart LR
    HTML["Raw HTML Document"] --> Parse["HTML Parser & table_to_text()"]
    Parse --> Chunk["Section & Table-Aware Chunker<br/>(<=1500 chars + Contextual Header)"]
    Chunk --> Index["BM25 Index + Metadata Maps<br/>(company, doc_type, fiscal_year)"]

    Q["User Question"] --> QP["parse_query()<br/>(LLM JSON + Regex Fallback)"]
    QP --> A1{"Abstention Gate A & B:<br/>Company in Corpus &<br/>Year Covered?"}
    A1 -- "No" --> Empty["Return [] -> NOT_FOUND"]
    A1 -- "Yes" --> Filter["Metadata Filter &<br/>Per-Company Interleaved BM25<br/>(Synonyms + Structural Boosts)"]
    Index --> Filter
    Filter --> A2["Abstention Gate C & Reranker<br/>(_llm_verify_and_rerank)"]
    A2 -- "Undisclosed Metric" --> Empty
    A2 -- "Answerable (Top <=5)" --> Gen["Fixed Generator<br/>(deepseek-v4-flash)"]
```

### Pipeline Description

Our retrieval pipeline preserves document structure end-to-end so that lexical search and the fixed generator never lose entity, temporal, or tabular alignment. In **parsing and chunking** (`table_to_text`, `chunk_document`), we strip navigation boilerplate, extract `source`, `company`, `fiscal_year`, and `doc_type` from the cover/header elements, linearize every HTML `<table>` into `Row Label | Col1: Val1 | Col2: Val2` lines prefixed with the table caption (keeping every line under 400 characters and repeating captions if a large table spans multiple chunks), and prepend a compact contextual header (`company | doc_type FYyear | section`) to every chunk while enforcing the 1,500-character limit. In **indexing** (`build_index`), we build a BM25 index over normalized, stopword-filtered tokens (preserving decimals and light plural stemming) alongside metadata lookup tables mapping `(company_key, doc_type)` to chunk indices and covered fiscal years. At **query time**, `parse_query` extracts target companies (excluding brokers and audit firms), `fiscal_year`, and `doc_type` via `deepseek-v4-flash` JSON extraction with a deterministic regex fallback. Finally, `retrieve` applies a three-stage **abstention and retrieval** flow: (1) reject immediately if any named company is absent from the corpus or if the requested fiscal year lies outside the covered window (e.g., an annual report FY$Y$ covers $Y$ and $Y-1$); (2) filter by `(company, doc_type, fiscal_year)` and run BM25 with financial synonym expansion and structural boosts (preferring exact tables over rounded *Letter to shareholders* prose and governance tables for executive queries), retrieving per company and interleaving results for comparison questions; and (3) run an LLM verifier/reranker over the top candidates to reject undisclosed metrics (such as lobbying expenses or customer churn) and rank the most direct evidence chunks into the top 5.

### Task 5: Ablation Study

Starting from the naive Tutorial 7 baseline (**B0**), each variant changes **one component** relative to the row above it, measured on `public_test` (40 documents, 60 questions: 46 answerable, 14 unanswerable) using `deepseek-v4-flash` (`python3 ablation.py --data-folder public_test`).

| Variant | Change (relative to row above) | Recall@5 | Kept | Rejected | Task 3 (/10) | Accuracy (Task 4) | Fact | Table | Comparison | Unanswerable |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B0** | Naive RAG (`get_text`, `RecursiveCharacterTextSplitter`, raw BM25, no filter/abstention) | 39.1% | 100.0% | 0.0% | 0.00 | 45.0% | 75.0% | 22.7% | 8.3% | 85.7% |
| **V1** | + `table_to_text` & section-aware chunking with contextual headers | 73.9% | 100.0% | 0.0% | 0.00 | 68.3% | 75.0% | 68.2% | 33.3% | 92.9% |
| **V2** | + improved tokenizer, financial synonyms & structural boosts | 91.3% | 100.0% | 0.0% | 0.00 | 88.3% | 100.0% | 100.0% | 50.0% | 92.9% |
| **V3** | + `parse_query`, metadata filtering & per-company comparison retrieval | 100.0% | 100.0% | 0.0% | 0.00 | 88.3% | 100.0% | 100.0% | 50.0% | 92.9% |
| **V4** | + deterministic abstention (unknown company & uncovered fiscal year) | 100.0% | 100.0% | 71.4% | 7.14 | 91.7% | 100.0% | 100.0% | 58.3% | 100.0% |
| **V5** | + LLM answerability verifier & reranker (full `hw4.py`) | **100.0%** | **100.0%** | **100.0%** | **10.00** | **91.7%** *(90.0% in `results.csv`)* | **100.0%** | **100.0%** | **58.3%** *(50.0%)* | **100.0%** |

> **Full `hw4.py` run (`results.csv`)**: Task 1.1 **8.00/8** (100.0%), Task 1.2 **7.00/7** (100.0%), Task 2.1 **5.00/5** (100.0%), Task 2.2 **10.00/10** (100.0%), Task 2.3 **15.00/15** (100.0%), Task 3 **10.00/10** (100.0% kept, 100.0% rejected), Task 4 **18.00/20** (90.0%; 1-question API variance on `comparison` vs. 91.7% in `ablation.py`) — **Total 73.00 / 75** automated points.

#### Component-by-Component Analysis

1. **B0 → V1 (+34.8 pp Recall@5: 39.1% → 73.9%; +23.3 pp Accuracy: 45.0% → 68.3%)**: The single largest jump comes from `table_to_text` and section-aware chunking with contextual headers. In B0, `get_text()` flattens HTML tables into disconnected streams of numbers and arbitrary character splits sever row labels from column headers (`table` accuracy is only 22.7%). Linearizing each row as `Row | Col: Val`, keeping the top-of-document broker line merged with the first heading (so broker names stay attached to ratings/target prices), and prepending `company | doc_type FYyear | section` raises `table` accuracy to 68.2% and `comparison` accuracy from 8.3% to 33.3%.
2. **V1 → V2 (+17.4 pp Recall@5: 73.9% → 91.3%; +20.0 pp Accuracy: 68.3% → 88.3%)**: Raw whitespace tokenization fails on punctuation-attached tokens (e.g., `"revenue,"`, `"FY2025?"`) and vocabulary mismatches (e.g., `"borrowing"` vs. `"borrowings"`, `"headquartered"` vs. `"headquarters"`, `"audit firm"` vs. `"independent auditor"`). Adding number-preserving tokenization, stopword removal, light plural stripping, financial synonym expansion, and structural boosts (preferring exact tables over rounded *Letter to shareholders* prose and favoring *Corporate governance* for officer queries) drives both `fact` and `table` accuracy to **100.0%**.
3. **V2 → V3 (+8.7 pp Recall@5: 91.3% → 100.0%)**: Whole-corpus BM25 still misses multi-company comparisons (where one company can crowd out the other in top-5) and similarly named companies (*Northgate Robotics* vs. *Northgate Payments*; *Brightwater Software* vs. *Brightwater Energy*). Adding `parse_query`, strict `(company_key, doc_type, fiscal_year)` metadata filtering, and per-company interleaved retrieval pushes Recall@5 to **100.0%** (46/46), earning full Task 2.3 points (15/15).
4. **V3 → V4 (+71.4 pp Rejected: 0.0% → 71.4%, Task 3: 0.00 → 7.14; Accuracy: 88.3% → 91.7%)**: Without abstention, BM25 always returns 5 chunks even for non-existent companies (*Halcyon Air Cargo*, *Northgate Robotic Systems*, *Kestrel Microdevices*, *Brightwater Mining*, *Orchid Bay Resorts*) or uncovered years (FY2021, FY2022), occasionally causing the generator to hallucinate a figure from a similarly named company (`unanswerable` accuracy was 92.9%). Deterministic `company_key` membership and dynamic year-coverage checks reject 10 of 14 unanswerable questions at zero LLM cost and raise `unanswerable` accuracy to **100.0%**.
5. **V4 → V5 (+28.6 pp Rejected: 71.4% → 100.0%, Task 3: 7.14 → 10.00)**: Deterministic rules cannot tell whether a real company's FY2025 report discloses an arbitrary metric (*lobbying expenses*, *carbon offset purchases*, *largest single customer revenue*, *customer churn rate*). Adding `_llm_verify_and_rerank` inspects the top candidate passages and rejects all 4 remaining undisclosed-metric questions (`q019`, `q025`, `q033`, `q039`), achieving **100.0% kept and 100.0% rejected** (10.00/10 on Task 3) without sacrificing a single answerable question.

#### Error Analysis

- **All remaining Task 4 errors are in `comparison` (6/12 in `results.csv`: `q013`, `q017`, `q021`, `q023`, `q056`, `q058`)**: Inspection of `results.csv` reveals that retrieval recall is **100.0%** on every single one of these 6 questions, and the fixed generator (`deepseek-v4-flash`, thinking disabled) actually identifies the **exact numeric value** of the winning company (e.g., `369.1` for Brightwater Energy on `q013`, `3,627.6` for Brightwater Energy on `q017`, `215.7` for Northgate Robotics on `q021`, `507.2` for Sablewood Retail on `q023`, `495.3` for Kestrel Semiconductor on `q056`, `3,079.9` for Corvane Pharma on `q058`), but outputs that **number** instead of the **company name** because the fixed `GENERATOR_PROMPT` instructs *"For a number, reply with that one number only"*. Since the generator prompt is fixed, retrieval is already optimal on these questions.
- **Bug fixed during development (`q007`)**: Initially, `chunk_document` flushed the text buffer on every `<h2>`, which placed `<div class="broker">Kowloon Peak Securities ...</div>` in an `Overview` chunk and `Rating: BUY` in the following `<h2>FY2025 results review</h2>` chunk, causing the generator to answer `NOT_FOUND`. Merging short top-of-document overview blocks (< 400 chars) into the first heading resolved this cleanly and lifted `fact` accuracy to **100.0%**.
- **Generalization to the private set**: No file names, company names, or undisclosed-metric keywords are hard-coded; `parse_query` uses the LLM with a regex fallback, year coverage is inferred dynamically from the indexed corpus, and undisclosed metrics are detected semantically by `_llm_verify_and_rerank`.

---

## Task 6: Reflection

*Imagine that ten years from now, everyone has access to powerful personal AI agents capable of writing, programming, conducting research, managing businesses, and making sophisticated decisions.*

- **What kind of person would you want to be in that world?**
  I would want to be someone who remains genuinely curious, grounded, and morally responsible — a person who uses AI to expand understanding and care for others rather than to outsource judgment or disengage from reality. When execution becomes effortless, character, taste, and integrity matter more than ever.

- **Which of your current ambitions would still matter?**
  Ambitions tied to status or simply being "faster at producing output" would fade quickly. What would still matter are ambitions rooted in real human impact: building things that genuinely improve people's lives, deepening my understanding of how complex systems (financial, technological, and social) work, and cultivating meaningful relationships and communities.

- **What would you want to be known for beyond your productivity and professional achievements?**
  I would want to be known for reliability, warmth, clear judgment under uncertainty, and the ability to listen deeply. People remember how you showed up for them when a decision was hard or personal — not how many tasks you closed in a week.

- **What are you willing to struggle for, even when an AI agent could make the struggle unnecessary?**
  I am willing to struggle for deep learning (truly grasping an idea from first principles rather than pasting an answer), physical health and discipline, creative expression that reflects lived experience, and honest, sometimes uncomfortable human conversations. Struggle is often the mechanism by which a skill or relationship becomes genuinely yours.

- **What skills, qualities, or experiences would still make you valuable?**
  Asking the right questions, framing ambiguous problems, exercising accountability when real stakes are involved, building trust across people with competing incentives, and bringing first-hand domain and life experience that grounds abstract models in reality.

- **If your value is no longer determined primarily by what you can do, how will you define who you are?**
  By what I care about, what I choose to take responsibility for, and how I treat the people around me. Identity shifts from *being a tool that produces output* to *being an author of choices, values, and relationships*.

- **What should you start doing differently tomorrow?**
  Spend less time optimizing purely mechanical work and more time sharpening taste, first-principles thinking, and real-world human connections: read primary sources deeply, practice articulating *why* a decision is right (not just *how* to execute it), and invest deliberate, unhurried time in the people and crafts I care about.
