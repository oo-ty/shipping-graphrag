# Shipping GraphRAG Benchmark

A knowledge graph QA benchmark for the container shipping domain, adapted from [GraphRAG-Benchmark](https://github.com/GraphRAG-Bench/GraphRAG-Benchmark) (ICLR 2026).

Focuses on **impact analysis** (forward propagation: disruption event → affected entities) and **root cause analysis** (backward traversal: observed delay → underlying cause) — the two scenario categories where graph-based retrieval demonstrably outperforms vector-only RAG.

## Structure

```
shipping-graphrag/
├── Datasets/
│   ├── Corpus/
│   │   └── shipping_corpus.json       # 7 narrative documents (~18K words)
│   └── Questions/
│       └── shipping_questions.json    # 17 questions across 4 difficulty levels
├── Evaluation/
│   └── evaluate.py                    # Evaluation harness (ROUGE-L, Answer Correctness, Evidence Recall)
├── Examples/
│   └── run_lightrag.py                # Runner for LightRAG framework
├── requirements.txt
└── README.md
```

## Corpus Documents

| Document | Incident Type | Key Entities |
|---|---|---|
| US East Coast Port Strike 2024 | Labor disruption | ILA, Maersk, CMA CGM, MSC, Ports of NY/NJ, Savannah, Houston |
| Red Sea Houthi Disruption 2024 | Geopolitical | Houthi forces, Suez Canal, Cape of Good Hope, Evergreen, ONE |
| Asia-Europe Network Operations | Reference | Alliances, service rotations, transshipment hubs, intermodal |
| Singapore Strait Collision 2024 | Maritime accident | MV Atlas Voyager, Wan Hai, COSCO, TSMC, Volkswagen |
| Typhoon Yagi Vietnam 2024 | Natural disaster | Port of Hai Phong, Yang Ming, Samsung, Nike, Pou Chen |
| Panama Canal Drought 2023-2024 | Climate | Gatun Lake, ACP, Evergreen, Cisco, draft restrictions |
| Baltimore Bridge Collapse 2024 | Infrastructure | MV Dali, Maersk, Port of Baltimore, John Deere, BMW |
| Carrier Alliance Structure 2024 | Reference | 2M, Ocean Alliance, THE Alliance, vessel sharing |

## Question Types

Following the GraphRAG-Benchmark taxonomy:

| Level | Type | Count | Focus |
|---|---|---|---|
| 1 | Fact Retrieval | 2 | Single-hop lookups |
| 2 | **Complex Reasoning** | **13** | **Multi-hop impact/root-cause analysis (3-13 hops)** |
| 3 | Contextual Summarization | 1 | Cross-incident synthesis |
| 4 | Creative Generation | 1 | Insurance claim report |

### Multi-Hop Patterns (Level 2)

The 13 Complex Reasoning questions test these graph traversal patterns:

- **Impact Analysis (forward propagation):** Event → Port → Vessel → Container → Booking → Customer
  - "How did the ILA strike affect BMW's delivery?" (6 hops)
  - "How did a steering gear failure on a bulk carrier delay VW's battery supply?" (13 hops)

- **Root Cause Analysis (backward traversal):** Observed delay → Booking → Container → Vessel → Port → Event
  - "BASF pharmaceutical shipment to Pfizer was delayed. What was the root cause?" (7 hops)
  - "Toyota UK parts were delayed. Trace back to origin." (11 hops)

- **Cascade/Propagation:** Event → multiple downstream entities
  - "What inland networks were disrupted by the port strike?" (7 hops)
  - "After Baltimore bridge collapse, what rerouting was needed?" (12 hops)

- **Cross-source reasoning:** Connecting facts across multiple documents
  - "Explain the full causal chain from Houthi attacks to freight rate spikes" (10 hops)

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API key

```bash
export OPENAI_API_KEY=your_key_here
```

### 3. Build index and run questions

```bash
cd Examples
python run_lightrag.py --mode both
```

### 4. Evaluate results

```bash
cd Evaluation
python evaluate.py --results ../Examples/lightrag_results.json
```

### 5. Run specific metrics only

```bash
python evaluate.py --results ../Examples/lightrag_results.json --metrics rouge answer_correctness
```

## Evaluation Metrics

| Metric | Method | Applied To |
|---|---|---|
| **ROUGE-L** | Lexical overlap (F-measure, stemmed) | Fact Retrieval, Complex Reasoning |
| **Answer Correctness** | LLM-based factuality decomposition (TP/FP/FN → F1) | All types |
| **Evidence Recall** | LLM checks what fraction of ground-truth evidence triples appear in the answer | Complex Reasoning, Summarization, Creative |

Results are aggregated both by question type and by hop count, allowing you to see how performance degrades as reasoning chain length increases.

## Extending

### Add more questions

Edit `Datasets/Questions/shipping_questions.json`. Each question needs:
- `evidence_triple`: The KG triples needed to answer, in `(S, P, O); (S, P, O)` format
- `question_type`: One of `Fact Retrieval`, `Complex Reasoning`, `Contextual Summarization`, `Creative Generation`

### Add more corpus documents

Add entries to `Datasets/Corpus/shipping_corpus.json` with `corpus_name` and `context` fields.

### Use a different GraphRAG framework

The evaluation harness works with any system that produces the standardized output format:

```json
{
  "id": "...",
  "question": "...",
  "question_type": "...",
  "generated_answer": "...",
  "ground_truth": "...",
  "evidence": "...",
  "evidence_triple": "..."
}
```

## Credits

Benchmark design adapted from [GraphRAG-Benchmark](https://github.com/GraphRAG-Bench/GraphRAG-Benchmark) (arXiv:2506.05690, ICLR 2026).
