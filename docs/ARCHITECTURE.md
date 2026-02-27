# MarvelMind — Technical Architecture Deep Dive

> **Lecturer's guide** to every design decision in the system. This document explains not just
> *what* was built, but *why* each approach was chosen, what alternatives were considered,
> and what trade-offs were accepted. Written for the *Custom Generative AI Systems for Enterprises* course.

---

## Table of Contents

1. [The Core Problem: Why LLMs Need External Memory](#1-the-core-problem-why-llms-need-external-memory)
2. [Naive RAG and Its Limits](#2-naive-rag-and-its-limits)
3. [The Knowledge Base: Design Decisions](#3-the-knowledge-base-design-decisions)
4. [Chunking Strategy](#4-chunking-strategy)
5. [Dual Indexing: BM25 + Vectors](#5-dual-indexing-bm25--vectors)
6. [Hybrid Retrieval and Reciprocal Rank Fusion](#6-hybrid-retrieval-and-reciprocal-rank-fusion)
7. [CrossEncoder Reranking](#7-crossencoder-reranking)
8. [Query Rewriting, Multi-Query Expansion, and History-Aware Pronoun Resolution](#8-query-rewriting-and-multi-query-expansion)
9. [Prompt Assembly and Grounding](#9-prompt-assembly-and-grounding)
10. [Evaluation: LLM-as-Judge](#10-evaluation-llm-as-judge)
11. [Why Agentic RAG?](#11-why-agentic-rag)
12. [The ReAct Pattern](#12-the-react-pattern)
13. [Tool Design: Constraints and Decisions](#13-tool-design-constraints-and-decisions)
14. [Multi-Agent Architecture](#14-multi-agent-architecture)
15. [Memory Systems](#15-memory-systems)
16. [Self-Correction Loop](#16-self-correction-loop)
17. [Caching: LRU AgentCache](#17-caching-lru-agentcache)
18. [Observability: Logging and Metrics](#18-observability-logging-and-metrics)
19. [Model Choice: Why llama3.1:8b](#19-model-choice-why-llama318b)
20. [Context Window Management](#20-context-window-management)
21. [Testing Strategy](#21-testing-strategy)
22. [What Was Not Built (and Why)](#22-what-was-not-built-and-why)

---

## 1. The Core Problem: Why LLMs Need External Memory

A Large Language Model is, at its core, a compressed statistical representation of its training data. When you ask `llama3.1:8b` a question, it performs a form of pattern-matched recall — retrieving information encoded as billions of neural network weights during training, which ended in late 2023.

This creates three fundamental limitations:

**1. Temporal blindness.** Anything that happened after the training cutoff simply does not exist in the model's weights. *Captain America: Brave New World* (February 2025) is invisible to the model. It can't hallucinate specific facts about the film because it has no facts. It will either say "I don't know" or, more dangerously, confabulate plausible-sounding but fabricated details.

**2. No private knowledge.** The model was trained on public internet data. An enterprise's internal documents, SOPs, contracts, or product catalogues are entirely absent. This makes pure LLM responses unusable for most enterprise applications.

**3. Static knowledge.** Even for information that existed before the cutoff, the model only knows what was in its training data. Niche, specialised, or rapidly evolving topics are often underrepresented or stale.

**RAG solves all three** by decoupling the model's reasoning capability from its factual knowledge. Instead of asking the model to recall facts from its weights, we *retrieve* relevant documents from an external, updatable knowledge base and ask the model to *reason over* those documents.

The model becomes a reader, not a memoriser.

---

## 2. Naive RAG and Its Limits

The simplest possible RAG system:
1. Embed the user query with an embedding model
2. Find the nearest `k` vectors in a pre-embedded document store
3. Concatenate those documents into a prompt
4. Ask the LLM to answer

This works. For simple, single-concept factual queries, naive RAG is perfectly adequate. But enterprise-grade RAG systems need to handle harder queries, and naive RAG breaks in predictable ways:

**Failure 1: The keyword-semantic gap.** A user asks "Who is the Red Hulk in Brave New World?" The phrase "Red Hulk" as a semantic concept might not be nearest-neighbour-close to the vectors that contain the literal text "Red Hulk" or "Thaddeus Ross" — especially if most vector space around "Hulk" is dominated by Bruce Banner content. BM25 catches this; pure vector search often misses it.

**Failure 2: Multi-hop reasoning.** "What happened between the Snap and the time heist?" requires retrieving documents about two separate events and reasoning about their relationship. A single vector query tends to retrieve documents about whichever event dominates the embedding space, missing the other.

**Failure 3: Query-document vocabulary mismatch.** Users phrase questions colloquially ("How did Tony die?"). Knowledge base documents use formal language ("Anthony Stark made the ultimate sacrifice in Avengers: Endgame"). The semantic distance between these phrasings is larger than it should be. Query rewriting reduces this gap.

**Failure 4: Fixed retrieval count.** Naive RAG retrieves `k` documents regardless of whether those documents are actually relevant. CrossEncoder reranking allows selective filtering — only returning chunks that are genuinely relevant, not just nearest neighbours.

**Failure 5: No quality check.** Naive RAG generates an answer and stops. There's no verification that the answer is actually grounded in the retrieved content. Hallucinations can still occur if the retrieved chunks don't contain enough information and the model fills the gap from its weights.

Advanced RAG addresses each of these failures explicitly.

---

## 3. The Knowledge Base: Design Decisions

### Why three data sources?

**Wikipedia** provides encyclopaedic, structured overviews. Good for plot summaries, character biographies, and timeline facts. Well-structured, clean text, but sometimes shallow on lore details.

**MCU Fandom Wiki** provides deep, fan-maintained lore. Character power sets, relationship graphs, event timelines, object descriptions — the granular details that Wikipedia omits. Higher density of MCU-specific entities.

**HuggingFace datasets** provide diverse formats. `Manvith/Marvel_dataset` contains factual Q&A pairs that are already retrieval-optimised. `ismaildlml/Jarvis-MCU-Dialogues` provides conversational content with different linguistic patterns, improving coverage for dialogue-style queries.

### Why not just one source?

Retrieval diversity reduces single-source failure modes. If Fandom doesn't have a specific detail (perhaps a very recent post-cutoff character), Wikipedia or the HF dataset might. RRF handles the fusion of multi-source results naturally.

### Why rebuild from scratch (no committed data)?

The knowledge base is regenerated from source at ingestion time (`scripts/ingest.py`). This is intentional:
- Students run ingest themselves, experiencing the full pipeline
- Ingestion can be extended with new sources (PDF upload via Home.py works live)
- Git repos shouldn't contain hundreds of MB of binary vector data
- ChromaDB and BM25 pickle files are not portable across Python versions

---

## 4. Chunking Strategy

### Why chunk at all?

LLMs have context window limits. More critically: embedding an entire Wikipedia article produces one vector that averages the semantic content of thousands of words. Retrieval at the article level is imprecise — you might retrieve a 3000-word article because one paragraph is relevant, and the LLM is forced to process 2950 words of noise.

Chunking creates fine-grained retrieval units. Each chunk is small enough to be specifically relevant to a narrow query, but large enough to contain complete thoughts.

### Why 512 tokens with 64-token overlap?

**512 tokens** (~380 words) is empirically well-validated for factual Q&A RAG. It's large enough to contain complete sentences and paragraph-level context, small enough to be topically focused. Larger chunks (1024+) tend to average out semantically, reducing retrieval precision. Smaller chunks (128) lose contextual coherence — retrieved snippets lack the surrounding information needed to understand them.

**64-token overlap** prevents information loss at chunk boundaries. A sentence that straddles a chunk boundary appears in both chunks, ensuring it can be retrieved by queries that target either the beginning or end of that sentence's context.

These aren't magic numbers — they're the pragmatic result of community experience with Q&A RAG. For different use cases (legal documents, code), different values would be appropriate.

### How chunking works mechanically

The system uses two different chunking strategies depending on the source document format, routed by `_chunk_documents()` in `vector_store.py`. The routing key is `document.metadata["source"]`.

**Strategy 1 — MarkdownNodeParser + overflow fallback** (Wikipedia and Fandom Wiki)

Wikipedia and Fandom pages are fetched as Markdown-structured text with `##` and `###` headings. The pipeline is a **two-stage process**:

**Stage A — Heading-boundary split:**
LlamaIndex's `MarkdownNodeParser` splits the full document into nodes at every heading boundary. Each heading section becomes one candidate node, regardless of length:

```
## Biography                    → candidate node (may be 100 tokens or 2000 tokens)
## Powers and Abilities         → candidate node
## Appearances                  → candidate node
```

**Stage B — Overflow check per node:**
Each node's character length is compared to `_max_chars = CHUNK_SIZE * 4` (512 × 4 = **2048 characters**, roughly 512 tokens):

```
if len(node.get_content()) > 2048 characters:
    # Section is too large for a useful embedding
    # Re-wrap as Document, sub-split with SentenceSplitter(512 tok, 64 overlap)
    oversized_docs.append(Document(text=node.text, metadata=node.metadata))
else:
    # Section fits — keep it as one chunk (even if it's only 50 tokens)
    all_nodes.append(node)
```

So the actual chunking outcomes look like this:

```
## Biography (2400 chars — OVERSIZED)
   → re-split by SentenceSplitter →
   → chunk 1: sentences  0–512 tok  (metadata: heading="Biography")
   → chunk 2: sentences 448–960 tok (64-token overlap, same heading metadata)

## Powers and Abilities (900 chars — fits)
   → kept as ONE chunk: entire section text (metadata: heading="Powers and Abilities")

## Trivia (120 chars — fits)
   → kept as ONE chunk: entire section text (metadata: heading="Trivia")
```

**Key implication:** Unlike a pure sliding-window approach, sections that fit within ~512 tokens are **never split** — the entire section is one chunk. Only genuinely oversized sections (long plot summaries, extensive biographies) are sub-split. This preserves more semantic coherence per chunk.

**Why `CHUNK_SIZE * 4` as the overflow threshold?**
Token count is expensive to compute exactly (requires a tokeniser call). Character count is an O(1) approximation. 4 chars/token is a conservative estimate for English prose — `512 × 4 = 2048 chars` ensures that any section triggering the fallback genuinely exceeds the embedding model's useful context, even accounting for tokeniser variance.

**Strategy 2 — SentenceSplitter** (used for HuggingFace dataset entries and PDFs)

These sources have no heading structure. LlamaIndex's `SentenceSplitter` detects sentence boundaries and builds chunks by accumulating complete sentences up to the 512-token limit. When the limit is reached, the last 64 tokens are carried forward as the overlap prefix of the next chunk:

```
Sentence 1 (40 tok) → Sentence 2 (60 tok) → ... → Sentence N (limit reached at 512 tok)
                               ↓
Next chunk begins at the sentence containing the 448th token of the previous chunk
```

This preserves sentence integrity — chunks never split mid-sentence, preventing truncated, unreadable fragments.

**What each chunk contains after splitting:**

Every chunk is stored as a Python dict:
```python
{
    "text": "Tony Stark revealed his Iron Man identity at a press conference...",
    "metadata": {
        "source":  "Wikipedia",          # or "Fandom", "HuggingFace", "PDF"
        "title":   "Iron Man",           # article/document title
        "section": "Biography",          # heading (if MarkdownNodeParser)
        "chunk_id": "abc123...",         # UUID for deduplication
    }
}
```

**Where the chunks go:**

After splitting, each chunk is processed in two parallel pipelines:
1. **Vector index** — the chunk text is embedded (see Section 5) and stored in ChromaDB with its metadata
2. **BM25 index** — all chunks are collected into a flat list and used to build the BM25 inverted index (see Section 5)

Both indices are built from the same chunk list in `scripts/ingest.py`, guaranteeing they are always in sync.

---

## 5. Dual Indexing: BM25 + Vectors

### Why maintain two separate indices?

BM25 and vector search are complementary by design. Their failure modes are different, and their strengths are different. Running both and fusing results captures the best of each.

**BM25 (Best Matching 25)**

BM25 is a probabilistic keyword retrieval model. The mathematical formula:

```
BM25(D, Q) = Σ IDF(qᵢ) × (f(qᵢ, D) × (k₁ + 1)) / (f(qᵢ, D) + k₁ × (1 - b + b × |D|/avgdl))
```

Where:
- `f(qᵢ, D)` = frequency of term `qᵢ` in document `D`
- `|D|` = document length, `avgdl` = average document length
- `k₁ = 1.5` (term frequency saturation), `b = 0.75` (length normalisation)
- `IDF(qᵢ)` = inverse document frequency (rarer terms get higher weight)

BM25 is exact: if the query contains "Red Hulk", BM25 will find every document containing the exact tokens "Red" and "Hulk". It's robust to semantic distance but blind to synonyms ("Hulk" and "green giant" are unrelated to BM25).

**Vector search**

Vector search encodes semantic meaning. `nomic-embed-text` produces 768-dimensional dense vectors. The cosine similarity between "Tony Stark's sacrifice" and "Iron Man died in Endgame" is high despite no shared vocabulary. Vector search captures conceptual relationships that BM25 misses entirely.

**The tradeoff in practice:**

| Query type | Better retriever |
|------------|-----------------|
| "Who is the Red Hulk?" | BM25 (exact entity match) |
| "How did the genius playboy philanthropist die?" | Vector (semantic similarity) |
| "Phase 3 timeline events" | Both (keyword + concept) |
| "Describe Tony's emotional journey" | Vector (conceptual, no keywords) |

Neither retriever dominates. Both are needed.

### Why a custom BM25 tokeniser?

The default tokeniser splits on whitespace and punctuation, which destroys important MCU entity names:
- `Spider-Man` → `["Spider", "Man"]` (two common words, loses hyphenated identity)
- `T'Challa` → `["T", "Challa"]` (apostrophe split, "T" becomes noise)
- `S.H.I.E.L.D.` → `["S", "H", "I", "E", "L", "D"]` (acronym destroyed)

The custom tokeniser uses a regex that preserves hyphenated compounds and apostrophised names as single tokens. This is a small but important domain-specific adaptation.

### How the BM25 index is built (step by step)

```
1. Collect all chunk dicts from ChromaDB after ingestion
   Each chunk: {"text": "...", "metadata": {"source": "Wikipedia", "title": "...", ...}}

2. Tokenise every chunk text with the custom tokeniser:
   "Spider-Man swings through New York" → ["spider-man", "swings", "through", "new", "york"]

3. Build the BM25 index by calling:
   self._bm25 = BM25Okapi(tokenised)   ← rank_bm25 library

   BM25Okapi internally:
   - Builds an inverted index (term → list of (doc_id, frequency) pairs):
     "spider-man" → [(chunk_0042, 3), (chunk_1107, 1), ...]
     "endgame"    → [(chunk_0300, 2), (chunk_8801, 5), ...]
   - Pre-computes IDF weights:
     IDF(t) = log((N - n_t + 0.5) / (n_t + 0.5) + 1)
     where N = total documents, n_t = documents containing term t
     Rare terms ("vibranium") get high IDF; common terms ("the") get near-zero IDF

4. Serialise to data/bm25_index.pkl via pickle:
   pickle.dump({"bm25": self._bm25, "chunks": self._chunks}, f)
   where _chunks is the full list of {text, metadata} dicts — the raw corpus kept
   alongside the index so search results can return the original chunk text
```

At query time:
```
Query: "Red Hulk powers"
  → tokenise → ["red", "hulk", "powers"]
  → BM25Okapi.get_scores(tokens) → raw score for every chunk in corpus
  → sort by score, take top_k indices
  → normalise: score = raw_score / max_raw_score  (puts all scores in [0, 1])
  → drop results with raw_score ≤ 0 (no matching tokens)
  → return top_k (default: 10) as list of chunk dicts with normalised scores
```

The entire BM25 index lives in RAM (~200MB for 50K chunks). Lookup is O(|query tokens| × avg_postings_per_term) — typically < 5ms.

### How vector embedding works (step by step)

`nomic-embed-text` is a transformer-based embedding model. It converts text into a fixed-size dense vector that encodes semantic meaning.

**At ingestion time (building the index):**
```
1. Each chunk text is sent to Ollama's embedding API:
   POST /api/embeddings { model: "nomic-embed-text", prompt: chunk_text }

2. Ollama runs the transformer forward pass:
   - Tokenise text into subword tokens (BPE tokenisation)
   - Pass tokens through 12 transformer layers
   - Apply mean pooling across all token representations
   - L2-normalise the result → 768-dimensional unit vector

3. The vector is stored in ChromaDB alongside the chunk text and metadata:
   collection.add(
       documents=[chunk_text],
       embeddings=[768-dim vector],
       metadatas=[chunk_metadata],
       ids=[chunk_id]
   )
```

**At query time:**
```
1. Query text is embedded the same way → query_vector (768-dim)

2. ChromaDB performs approximate nearest-neighbour (ANN) search:
   - Default: HNSW (Hierarchical Navigable Small World) graph index
   - Uses L2 (Euclidean) distance as the internal similarity metric
   - Finds the top_k vectors with the smallest L2 distance to query_vector

3. Our code converts the raw L2 distance into a [0, 1] score:
   score = 1 / (1 + L2_distance)
   (monotonically decreasing: distance 0 → score 1.0; distance 2 → score 0.33)

4. Returns top_k (default: 10) chunks with their converted scores
```

**Note on L2 vs cosine:** Since all vectors are L2-normalised (unit vectors), ranking by L2 distance gives the same ordering as ranking by cosine similarity. The scores differ numerically (`1/(1+dist)` vs `cos(a,b)`), but the top-k results are identical. ChromaDB's default metric is L2, so that is what the code actually uses.

**What 768 dimensions means in practice:**

Each dimension captures a learnt feature of the text's meaning. You can't interpret individual dimensions, but the geometry of the space is meaningful:
- Vectors for "Thor" and "Asgardian god of thunder" are nearby (high cosine similarity)
- Vectors for "Thor" and "quantum physics" are far apart (low cosine similarity)
- Vector arithmetic works: embedding("King") - embedding("Man") + embedding("Woman") ≈ embedding("Queen")

The 768-dim space was chosen by the model architecture (similar to BERT-base). Larger models use 1536 or 4096 dimensions for finer-grained semantic resolution.

---

## 6. Hybrid Retrieval and Reciprocal Rank Fusion

### The score normalisation problem

When combining BM25 and vector results, you can't simply average scores. BM25 outputs normalised term frequency scores in [0, 1]. Vector search outputs `1/(1+L2_distance)` scores also in (0, 1]. But the *distributions* of these scores are completely different — BM25 scores cluster near 0 for most documents with a few high outliers; vector scores cluster in a narrower band for retrieved documents. Averaging them would let the score distribution of one method dominate.

**Reciprocal Rank Fusion** solves this by ignoring scores entirely and using only **rank positions**.

### How RRF works

For each document `d` retrieved in any list `Lᵢ`:

```
RRF_score(d) = Σᵢ  1 / (k + rank(d, Lᵢ))
```

Where `k = 60` is a damping constant that reduces the advantage of the top-ranked document. Documents not appearing in a list contribute 0 from that list.

**Why k = 60?** It's the empirically validated default from the original RRF paper (Cormack et al., 2009). It prevents a document ranked #1 in one list from completely dominating when it ranks #100 in another. Values between 30 and 100 give similar results; 60 is the community standard.

**Intuition:** A document that ranks #3 in BM25 and #3 in vector search scores `1/63 + 1/63 ≈ 0.032`. A document that ranks #1 in BM25 but #50 in vector search scores `1/61 + 1/110 ≈ 0.025`. The jointly-agreed document wins. This is the right behaviour — consensus between retrieval methods is a strong signal.

### Multi-query: independent hybrid searches + rerank-score merge

With 3 query variants (original + 2 rewritten), **each variant runs its own complete `hybrid_retrieve()` call** in `_multi_query_retrieve()` (pipeline.py). RRF operates *within* each call (merging that call's BM25 and vector lists). The cross-variant merge is a separate, simpler step: a deduplication dict sorted by CrossEncoder rerank score.

### How the full hybrid retrieval merge works (concrete example)

Query: `"What are Thor's powers?"`
Variants: `"Thor abilities and powers"`, `"Asgardian god of thunder abilities"`

```
Step 1 — Run hybrid_retrieve() independently for each of the 3 queries.
          Each call internally does: BM25(top 10) + Vector(top 10) → RRF → CrossEncoder → top 5

  hybrid_retrieve("What are Thor's powers?")
    BM25 top 10 + Vec top 10 → 2-list RRF → up to 20 candidates → CrossEncoder → 5 chunks
    result_1: [chunk_A (4.2), chunk_B (3.8), chunk_G (3.1), chunk_F (2.7), chunk_H (2.3)]

  hybrid_retrieve("Thor abilities and powers")
    BM25 top 10 + Vec top 10 → 2-list RRF → up to 20 candidates → CrossEncoder → 5 chunks
    result_2: [chunk_A (4.5), chunk_D (3.6), chunk_B (3.2), chunk_I (2.8), chunk_J (2.1)]

  hybrid_retrieve("Asgardian god of thunder abilities")
    BM25 top 10 + Vec top 10 → 2-list RRF → up to 20 candidates → CrossEncoder → 5 chunks
    result_3: [chunk_A (4.1), chunk_B (3.9), chunk_K (3.0), chunk_L (2.5), chunk_M (2.0)]

Step 2 — Merge across variants (_multi_query_retrieve() in pipeline.py):
          Build a dedup dict keyed by text[:200], keeping the entry with the highest rerank_score:

  chunk_A: in all 3 results → keep score 4.5 (highest across variants)
  chunk_B: in all 3 results → keep score 3.9
  chunk_D: in result_2 only → score 3.6
  chunk_G: in result_1 only → score 3.1
  chunk_I: in result_2 only → score 2.8
  ... (up to 15 unique chunks from 3 × 5 results)

Step 3 — Sort by rerank_score, return top RERANK_TOP_K (5):

  Final: [chunk_A (4.5), chunk_B (3.9), chunk_D (3.6), chunk_G (3.1), chunk_I (2.8)]
```

The deduplication within each `hybrid_retrieve()` call (preventing the same passage from appearing twice in a single call's merged list) is done inline in `_reciprocal_rank_fusion()` using `key = hit["text"][:200]`. A separate `_deduplicate_chunks()` function in `react_agent.py` serves a different purpose: it deduplicates chunks accumulated across multiple ReAct tool-call iterations.

**Why sort by rerank_score across variants, not RRF again?** CrossEncoder scores are already highly calibrated — they reflect genuine query-document relevance. A chunk that scores 4.5 from the CrossEncoder on any variant is genuinely relevant. Using the max rerank_score across variants (rather than an average or RRF) ensures the best-evidenced chunks surface at the top.

---

## 7. CrossEncoder Reranking

### Bi-encoder vs cross-encoder

Standard vector search uses a **bi-encoder**: query and document are encoded independently into vectors, and similarity is computed as dot product or cosine distance. This is fast (compute embeddings once, store them, retrieve by ANN search) but less accurate — the encoder doesn't know about the other side when encoding.

A **CrossEncoder** takes the query and document *together* as a single input:
```
CrossEncoder(query + [SEP] + document) → relevance score
```

The full transformer attention mechanism can attend from every word in the query to every word in the document and vice versa. This captures precise lexical overlap, entity co-reference, and fine-grained semantic alignment that bi-encoder dot product misses.

**Why not use CrossEncoder for retrieval?** Because you can't precompute query-document pairs. At query time you'd need to score every document in the knowledge base (50K chunks × CrossEncoder inference = minutes per query). CrossEncoder is used only for **reranking a small candidate set** (top 20 from RRF → top 5 after reranking), where the latency is acceptable (< 1 second for 20 pairs).

### Model choice: `cross-encoder/ms-marco-MiniLM-L-6-v2`

MS MARCO is a Microsoft dataset of real web search queries with human relevance labels — exactly the right training signal for retrieval relevance. MiniLM-L-6 is a small, fast distilled model (22M parameters) that achieves ~85% of a full BERT model's performance in ~10% of the inference time. It downloads automatically on first run via HuggingFace Hub.

### How CrossEncoder scoring works step by step

```
Input: query + top-20 candidates from RRF

Step 1 — Build input pairs:
  [("What are Thor's powers?", chunk_A_text),
   ("What are Thor's powers?", chunk_B_text),
   ...  × 20 pairs]

Step 2 — Tokenise each pair into a single input sequence:
  [CLS] what are thor ' s powers ? [SEP] thor , the asgardian god of thunder ,
  possesses superhuman strength that rivals... [SEP]
  ↑ query tokens                    ↑ document tokens

Step 3 — Run forward pass through MiniLM-L-6 (6 transformer layers, 22M params):
  - Self-attention allows every query token to attend to every document token
  - "powers?" attends to "strength", "lightning", "mjolnir" in the document
  - The [CLS] token accumulates a representation of the full (query, doc) pair

Step 4 — Linear classification head on [CLS] → single relevance logit:
  logit = W · hidden_state[CLS] + b
  Higher logit = more relevant

Step 5 — Sort the 20 candidates by logit score, return top 5:
  chunk_A (logit 4.2)  → rank #1  ✓ included
  chunk_B (logit 3.8)  → rank #2  ✓ included
  chunk_G (logit 3.1)  → rank #3  ✓ included
  chunk_F (logit 2.7)  → rank #4  ✓ included
  chunk_H (logit 2.3)  → rank #5  ✓ included
  chunk_D (logit 0.4)  → rank #6  ✗ filtered out (low relevance despite high RRF)
  ...
```

The key difference from vector search: when MiniLM scores `("What are Thor's powers?", chunk_text)`, the words "powers" and "strength" in the document are directly attended to by the word "powers" in the query. The model learns *which words matter for relevance* — not just whether the two texts are semantically near in embedding space. This is why CrossEncoder consistently outperforms bi-encoder similarity for precise relevance ranking.

---

## 8. Query Rewriting, Multi-Query Expansion, and History-Aware Pronoun Resolution

### Why rewrite?

User queries are often ambiguous, colloquial, or underspecified. "How did Tony die?" is literally asking about a character named Tony who died — but the retrieval system needs to match against text like "Anthony Stark made the ultimate sacrifice during the Battle of Earth." Query rewriting makes the query more precise and retrieval-friendly.

The rewriter is instructed to:
- Expand abbreviations and nicknames ("Tony" → "Tony Stark / Iron Man")
- Make implicit context explicit ("the snap" → "Thanos's snap / the Decimation in Avengers: Infinity War")
- Preserve proper nouns in quotes (preventing over-rewriting that changes the entity being searched)

### How conversation history is injected for pronoun resolution

Conversational queries introduce a new class of ambiguity: **pronoun coreference**. After asking "Who is Thor?", a follow-up "Does he have a girlfriend?" cannot be rewritten without knowing that "he" refers to Thor. Vector search for "Does he have a girlfriend?" will return content about whichever character is most frequent in the knowledge base, not Thor.

The rewrite prompt template includes a `{history_block}` slot:

```
{history_block}

Rewrite the following question to be more specific and retrieval-friendly.
Rules:
  1. Preserve proper nouns exactly (character names, film titles) in quotes
  2. Make implicit references explicit
  3. If history is provided, resolve pronouns (he/she/they/it) to the named entity
     the conversation is about

Question: {query}
Rewritten question:
```

`_format_history()` converts the last N `{role, content}` exchanges from the `ConversationBuffer` into a compact block:

```
Recent conversation:
User: Who is Thor?
Assistant: Thor is the Asgardian god of thunder...
```

This block is injected into both `QUERY_REWRITE_TEMPLATE` and `MULTI_QUERY_EXPANSION_TEMPLATE`. When history is empty the slot renders as `""` and the prompt is functionally identical to its original form — fully backward-compatible.

The call signature:

```python
# pipeline.py
q_rewritten = rewrite_query(query, history=history)   # history: list[{role, content}] | None
variants    = expand_queries(q_rewritten, history=history)
```

The same `history_block` is also injected into `QA_TEMPLATE` so the LLM's answer generation knows about the prior exchange context (not only the retrieval step).

### Why multi-query?

Even with rewriting, a single query string is a single point of failure. Different phrasings of the same question retrieve different relevant documents — because knowledge base chunks were written from different angles. "What makes Thor powerful?" retrieves different chunks than "Thor's abilities and powers" or "the strength of the Asgardian god Thor." All three might be relevant.

Generating 2 additional variants and running all three through retrieval, then fusing with RRF, substantially improves recall with minimal latency overhead (the 2 extra LLM calls are fast; Ollama processes short prompts in ~0.5s each).

**The recall-precision tradeoff:** Multi-query expands the candidate pool, which increases recall (you find more relevant chunks) but potentially adds noise. Each variant's CrossEncoder independently scores up to 20 candidates (BM25 top 10 + vector top 10) and returns its best 5. The three variants' top-5 results (up to 15 unique chunks after deduplication) are merged by rerank score, returning the best 5 overall. Recall is expanded at retrieval; precision is enforced at reranking.

---

## 9. Prompt Assembly and Grounding

### The grounding contract

The prompt template establishes a strict contract with the LLM:

```
You are an MCU expert assistant. Answer ONLY using the provided context.
If the answer is not in the context, say "I don't have enough information."
Cite your sources by mentioning the document title or section.

Context:
[CHUNK 1: source metadata]
[text]

[CHUNK 2: source metadata]
[text]
...

Question: {question}
```

This "context-only" instruction is the RAG contract. The LLM is explicitly told not to use its parametric memory. Faithfulness evaluation then checks whether the answer respects this contract.

### Why source metadata matters

Each chunk includes its source (Wikipedia article name, Fandom page title, HF dataset name, page number). The LLM can cite these in its answer, making the output verifiable. A student reading the answer can look at the cited chunk and confirm the claim. This transparency is central to the educational value of the system.

### Mode-specific prompts

Different pages use different prompt templates:
- **QA Chat**: Conversational, grounded, cite sources
- **Character Dive**: Structured profile format (origin, powers, films, relationships)
- **Quiz Mode**: Generate a specific-format question with one correct answer and three distractors
- **Timeline Explorer**: Extract and order events chronologically

The same retrieved chunks feed different generation styles. Separating retrieval from generation allows both to be optimised independently.

---

## 10. Evaluation: LLM-as-Judge

### The evaluation challenge

Traditional NLP evaluation metrics (BLEU, ROUGE) measure n-gram overlap between the generated answer and a reference answer. They don't work for open-ended RAG: there's no single "correct" answer, and a correct answer using different phrasing from the reference scores poorly.

**LLM-as-judge** uses another LLM call to evaluate quality. The judge model reads the question, the context chunks, and the generated answer, then scores on a defined rubric. This is a well-established technique in the RAG evaluation literature (RAGAS, TruLens, etc.).

### Faithfulness (groundedness)

The faithfulness judge uses this rubric:

```
Given the context and the answer, rate how well the answer is supported
by the context on a scale of 1-5:
1 = Answer contains claims not supported by the context (hallucination)
5 = Every claim in the answer is directly supported by the context

Context: {context}
Answer: {answer}
```

The numeric score is normalised to [0, 1]. This score is:
- Displayed in the UI for educational transparency
- Used as the self-correction threshold in the agent (< 0.4 → retry)

**Limitation:** The judge model is the same model (`llama3.1:8b`) that generated the answer. A stronger external judge would give more accurate scores, but using the same local model keeps the system fully self-contained. The scores are directionally correct even if not perfectly calibrated.

### Chunk relevancy

Relevancy measures whether the *retrieved* chunks were actually relevant to the query — independent of the generated answer. It computes the average cosine similarity between the query embedding and each chunk's embedding.

This catches retrieval failures: if relevancy is low, the problem is upstream (poor retrieval), not downstream (poor generation). These two metrics together help students diagnose system failures at the right layer.

---

## 11. Why Agentic RAG?

The 10-step pipeline is deterministic and single-pass. For every query, the same process runs regardless of complexity or information availability.

Consider: "Compare the fighting styles of Thor, Captain America, and Iron Man." This requires:
1. Retrieving information specifically about Thor's combat approach
2. Retrieving information specifically about Steve Rogers' fighting techniques
3. Retrieving information specifically about Iron Man's technological combat methods
4. Synthesising a comparison across all three

A static pipeline makes one hybrid search with the full compound query. The retrieval will be dominated by whichever character has the most indexed content. The comparison synthesis will be imprecise because the model has uneven evidence.

An agent handles this naturally: make three separate tool calls (one per character), accumulate all retrieved content, then synthesise the comparison from the full evidence set.

**The key distinction:**
- Static RAG: fixed process, variable quality
- Agentic RAG: variable process, consistent quality

The agent adapts its retrieval strategy to the query's requirements. Simple questions get simple handling (one tool call, immediate answer). Complex questions get complex handling (multiple tool calls, synthesis, quality check).

---

## 12. The ReAct Pattern

ReAct (Yao et al., 2023) is the foundational pattern for tool-using agents. The model is given a system prompt describing available tools and is asked to reason through a problem step by step, taking actions (tool calls) and observing results.

### The loop

```python
while iteration < max_iterations:
    response = llm.chat(messages=history, tools=tool_schemas)

    if response.tool_calls:
        # Action phase: execute the tool
        for call in response.tool_calls:
            result = execute_tool(call.name, call.arguments)
            # Observation phase: append result to history
            history.append({"role": "tool", "content": format_context(result.chunks)})
    else:
        # Final answer: no more tool calls, synthesis complete
        return AgentResult(answer=response.content, trace=steps)
```

The message history grows with each iteration: system prompt + user query + [assistant thought + tool call + tool result] × N + final answer. The model has full context of every step it took.

### Why native tool calling instead of prompt engineering?

The alternative is "prompt engineering" for tool selection: format available tools as text descriptions in the system prompt and ask the model to output JSON specifying which tool to call. This requires careful prompt design, JSON parsing, error handling for malformed output, and the model treats it as text generation rather than structured output.

`llama3.1:8b` supports native tool-calling via Ollama's OpenAI-compatible API. The tool schemas are passed as first-class parameters; the model returns structured `tool_calls` objects when it decides to call a tool. This is:
- More reliable (structured output vs text parsing)
- Cleaner code (no regex parsing)
- Better maintained (Ollama/Meta handle the feature)
- Consistent with how production agents are built (OpenAI function calling API)

### The iteration cap

Maximum 5 iterations is a hard safety constraint. Without it:
- A confused model could loop indefinitely, calling tools redundantly
- Ollama processes one request at a time; an infinite loop blocks the server
- Memory grows O(n) with iterations; a runaway loop would exhaust context

If the cap is hit, the agent synthesises from whatever it has accumulated — it fails gracefully rather than failing noisily. This graceful abort is the enterprise-appropriate behaviour.

---

## 13. Tool Design: Constraints and Decisions

### Why flat schemas only?

`llama3.1:8b` (8 billion parameters, Q4_K_M quantised) is capable of reliable tool selection with simple, flat schemas. Nested parameter objects significantly degrade reliability in small models — the model begins producing malformed JSON or selecting the wrong tool.

```python
# RELIABLE on llama3.1:8b — flat, single-parameter schema
{
    "name": "search_by_character",
    "parameters": {
        "character_name": {"type": "string"}
    }
}

# UNRELIABLE on 8B models — nested objects degrade tool-call accuracy
{
    "name": "search_by_character",
    "parameters": {
        "filter": {
            "type": "object",
            "properties": {
                "character": {"type": "string"},
                "phase": {"type": "integer"}
            }
        }
    }
}
```

The constraint "flat schemas with at most 4 string/integer parameters" was derived empirically and enforced across all 5 tools.

### Why 5 tools maximum?

More tools means longer tool schema text in the context, which:
- Consumes context tokens that could hold retrieved content
- Makes the routing decision harder (more choices = more confusion for smaller models)
- Increases the probability of hallucinating a tool name

5 tools was chosen as the maximum the model can reliably route between on a 131K context. The specialist agents use 2-3 tools each (below this limit), with the general agent using all 5 only as a fallback.

### Why is `evaluate_answer` a tool?

The evaluation tool is unusual — it evaluates the agent's own output rather than retrieving information. This is deliberate: it makes self-evaluation an explicit agentic action that the model can choose to invoke. The QuizAgent uses it to validate generated quiz questions. The model learns to say "let me check my answer" rather than having evaluation forced upon it externally.

---

## 14. Multi-Agent Architecture

### Why an Orchestrator + Specialists pattern?

A single general-purpose agent with all 5 tools handles any query but has no domain specialisation. Adding an orchestrator layer provides:

**1. Tool set reduction per specialist.** CharacterAgent only has 2 tools. Fewer tools means more reliable selection, and the model's system prompt can be more specific about the task ("You are a specialist in MCU character analysis").

**2. Specialist prompting.** Each specialist has a different system prompt optimised for its domain. TimelineAgent is instructed to extract and order events chronologically. ComparisonAgent is instructed to structure its answer as a side-by-side analysis. These prompt differences produce substantially better outputs than one generic prompt.

**3. Iteration cap variation.** The general agent has max 5 iterations. Specialists have 3. Specialists are more focused and require fewer tool calls to get sufficient evidence.

**4. Educational transparency.** When students see "Routing to: CharacterAgent" in the UI, they understand the system made a decision about intent and selected the appropriate agent for the task.

### Why does the Orchestrator use text generation instead of tool calling for routing?

Intent classification is a **classification problem**, not a **retrieval problem**. The right output is a single label from a predefined set (`character | film | phase | comparison | quiz | general`). A simple prompt:

```
Given this question, which category does it belong to?
- character   : question is primarily about a specific character's powers, history, or profile
- film        : question is primarily about a specific MCU film or Disney+ show
- phase       : question asks about an MCU Phase (Phase 1-6) or lists of films in a phase
- comparison  : question compares two or more characters, films, or concepts
- quiz        : question asks for a trivia question, quiz, or "test me on"
- general     : anything else about the MCU (lore, objects, events, organisations, timelines)

Question: {query}
Category:
```

...is cheaper, faster, and more reliable than using tool-calling for a classification decision. Tool-calling adds overhead (schema parsing, function dispatch) that is unnecessary for a routing decision. The model's text output is checked against the valid intent set (`character`, `film`, `phase`, `comparison`, `quiz`, `general`); anything unrecognised defaults to `general`.

### The `run_react_loop()` shared core

All 5 agents (general + 4 specialists) call the same `run_react_loop()` function with different parameters:

```python
def run_react_loop(
    query: str,
    system_prompt: str,
    tool_schemas: list[dict],
    max_iterations: int,
    synthesize_fn: Callable | None = None,
    agent_name: str = "MCUReActAgent",
    self_correct: bool = False,
    use_cache: bool = False,
    conversation_context: str = "",
) -> AgentResult:
```

The `conversation_context` parameter is the key addition enabling conversational continuity across the entire agent team (see Section 15). When non-empty, it is prepended to the agent's system prompt before the first Ollama call:

```python
effective_system = (
    f"{conversation_context}\n\n{system_prompt}"
    if conversation_context
    else system_prompt
)
messages = [{"role": "system", "content": effective_system}, ...]
```

This is the **Don't Repeat Yourself** principle applied to agent design. The core loop logic — message history management, tool dispatch, trace collection, cache integration, metrics recording, conversation context injection — lives in one place. Specialists override only what differs: their system prompt, their tool set, their iteration cap, and optionally their synthesis function.

Any bug fixed in `run_react_loop()` is fixed for all agents simultaneously. Any new capability added propagates to all agents automatically.

---

## 15. Memory Systems

### Why two memory systems?

Human memory operates at multiple timescales — working memory (seconds to minutes) and long-term memory (days to years). Agent memory should too.

**ConversationBuffer** = working memory

The last N Q&A exchanges stored in session state, providing two distinct capabilities:

**Capability 1 — Pronoun resolution at query time.** Before the orchestrator ever sees the query, the Agent Mode page converts the buffer into a `list[{role, content}]` history and calls:

```python
q_resolved = rewrite_query(q, history=buf_history)
```

The `_format_history()` helper produces:
```
Recent conversation:
User: Who is Thor?
Assistant: Thor is the Asgardian god of thunder and son of Odin...
```

This block is injected into the `QUERY_REWRITE_TEMPLATE` via the `{history_block}` slot, so the rewriter can resolve "he" → "Thor" before the query hits the retrieval pipeline. The same history block is passed through `expand_queries()` and `QA_TEMPLATE` so all three queries in the multi-query expansion are pronoun-resolved, and the LLM's generation prompt also knows the conversational context.

**Capability 2 — Agent system prompt context.** `_buf.get_context()` is passed as `conversation_context` to `OrchestratorAgent.run()`. The orchestrator threads it through to every dispatch path:

```python
# orchestrator.py
result = self._character.run(query, conversation_context=conversation_context)
result = self._timeline.run(query, conversation_context=conversation_context)
result = self._comparison.run(query, conversation_context=conversation_context)
result = self._quiz.run(query, conversation_context=conversation_context)
result = self._general.run(query, conversation_context=conversation_context)
```

Every specialist passes `conversation_context` to `run_react_loop()`, where it is prepended to the agent's system prompt as `effective_system = f"{conversation_context}\n\n{system_prompt}"`. The CharacterAgent, TimelineAgent, ComparisonAgent, and QuizAgent all see the same conversation context — not just the general-purpose fallback. This is the correct fix for "agent mode quality gap" — previously, only the general agent had any context injection (via a brittle monkey-patch).

Implementation constraints:
- Maximum 5 turns (older turns evicted as new ones arrive)
- Maximum 2,000 characters total (prevents buffer from consuming context budget)
- Long answers truncated to 400 characters (summary, not full response)

**SessionMemoryStore** = long-term memory

MCU entity mentions (character names, film titles, Phase references) extracted from each exchange and stored in ChromaDB with the session ID as a filter key. On each new query, the most semantically relevant past memories are recalled via vector similarity search filtered by session ID. The recalled context is prepended to the buffer context before being passed as `conversation_context`:

```python
# pages/6_Agent_Mode.py
parts = [p for p in [recalled_context, _buf.get_context()] if p]
conversation_context = "\n\n".join(parts)
result = orchestrator.run(q_resolved, conversation_context=conversation_context)
```

This allows: "Last week we talked about Thanos — what was the Soul Stone for again?" The entity "Thanos" and "Soul Stone" were stored in the memory collection during the previous session and are recalled when the new query mentions related concepts. The recalled context arrives at all specialist agents alongside the buffer, giving them the full picture.

### Why ChromaDB for long-term memory?

The session memory store uses the same ChromaDB instance already running for the knowledge base — a separate collection (`agent_memory`) rather than a separate database. This reuses existing infrastructure without adding dependencies. The collection is searchable by both semantic similarity (for recall) and session ID (for filtering).

---

## 16. Self-Correction Loop

### The faithfulness-correction feedback loop

After the agent produces a final answer, the faithfulness scorer evaluates it (see Section 10). If the score falls below `AGENT_MIN_FAITHFULNESS` (default: 0.4), the agent:

1. Logs `self_correction_triggered` with the current faithfulness score
2. Prepends "MCU " to the original query to broaden it
3. Calls `search_mcu_knowledge` one more time with the broadened query
4. Deduplicates the new chunks against existing chunks
5. Re-synthesises the answer from the expanded context
6. Records `corrected=True` in the trace and metrics

**Why `"MCU " + query`?** The broadened query adds a domain anchor that increases the chance of retrieving MCU-specific content rather than generic superhero content. It's a simple heuristic that reliably improves recall without needing a separate query rewriter.

**Why maximum 1 correction?** Self-correction can loop: if the corrected answer also scores below the threshold, another correction attempt might not help (the limiting factor is the available knowledge base content, not the retrieval strategy). Allowing unlimited corrections would cause runaway loops for knowledge gaps that genuinely can't be fixed by more retrieval. One correction attempt is enough to handle the common case (a slightly under-retrieved first attempt) without risking loops.

**Why not always self-correct?** Self-correction adds latency (one extra LLM call for faithfulness scoring + one extra tool call + one extra LLM call for re-synthesis = ~10-20 seconds). For most queries where faithfulness is already > 0.4, this overhead is wasted. The threshold acts as a conditional gate.

---

## 17. Caching: LRU AgentCache

### Why cache agent results at all?

An agent query in this system involves:
- 1 Ollama intent classification call (~1-2s)
- 1-3 RAG pipeline executions (each ~5-10s including BM25 + vector + CrossEncoder)
- 1-2 Ollama generation calls (~5-15s)
- Optionally 1 faithfulness evaluation call (~3-5s)

Total: **10-40 seconds per query**. If a student runs the same query twice (comparing agent vs non-agent, or just retrying), that's 10-40 seconds wasted.

The LRU cache stores the complete `AgentResult` for a query. A cache hit returns the stored result in < 1ms. For an educational demo system where queries are repeated frequently, this is a substantial quality-of-life improvement.

### Cache key design

The cache key is `SHA-256(query.lower().strip())[:16]` — a 16-character hex string. Why:

- **Normalisation** (`lower().strip()`): "Who is Thor?" and "who is thor?" and "  Who is Thor?  " all produce the same key. Case and whitespace differences shouldn't miss the cache.
- **SHA-256**: Cryptographic hash guarantees no collisions for any plausible input. `[:16]` gives 2⁶⁴ possible keys — astronomically collision-resistant for a 128-entry cache.
- **Fixed-length key**: The 16-character hash avoids storing variable-length query strings as dict keys.

### LRU eviction

The cache is bounded at `CACHE_MAX_SIZE = 128` entries (configurable). Python's `collections.OrderedDict` implements LRU in O(1) — `move_to_end(key)` on each access, `popitem(last=False)` on eviction. This is the standard Python LRU implementation (also used in `functools.lru_cache`).

### Copy-on-return

`cache.get()` returns `copy.copy(entry.result)` rather than the original. This shallow copy ensures that if the caller mutates the returned `AgentResult` (e.g., the UI adds display metadata), the cached value is unaffected. Without this protection, the cached value would be progressively mutated by callers, producing silent data corruption bugs.

### Why TTL expiry?

Even an LRU cache with good coverage will serve stale answers after the knowledge base is updated (e.g., after re-running `scripts/ingest.py` with new sources). The 1-hour TTL (default) ensures cached answers expire and fresh retrieval is performed within a reasonable window. For demo systems, 1 hour is appropriate. Production systems with frequently updated knowledge bases would use shorter TTLs.

---

## 18. Observability: Logging and Metrics

### Why structlog instead of the standard `logging` module?

Python's `logging` module outputs text strings — useful for human reading but painful to parse programmatically. A production system needs:
- **Searchable logs**: filter all events where `tool=search_by_character` and `latency_ms > 5000`
- **Structured fields**: every event has typed key-value pairs (`agent`, `iteration`, `tool`, `latency_ms`)
- **JSON output**: parseable by log aggregation systems (CloudWatch, ELK, Datadog)

`structlog` provides all of this. Every log call passes a dictionary of structured fields:

```python
log.info("tool_called", agent=agent_name, iteration=iteration,
         tool=tool_name, args=str(tool_args)[:120])
```

This outputs JSON like:
```json
{"event": "tool_called", "agent": "CharacterAgent", "iteration": 2,
 "tool": "search_by_character", "args": "{'character_name': 'Thor'}",
 "timestamp": "2025-02-26T10:30:15Z", "level": "info"}
```

In production, this would be shipped to a log aggregation service and queried. For the demo, it shows students what production AI observability looks like.

### Why AgentMetrics in addition to logs?

Logs are operational (debugging, auditing). Metrics are analytical (performance monitoring, business intelligence). The live KPI panel on Home.py displays:
- Total queries run this session
- Average iterations per query (efficiency indicator)
- Average latency (performance indicator)
- Cache hit rate (caching effectiveness)
- Self-correction rate (answer quality indicator)
- Top 5 tools by call count (tool usage patterns)

These metrics accumulate in the module-level singleton and reset on app restart. They're not persisted — this is a session-scoped dashboard, not a persistent analytics system.

---

## 19. Model Choice: Why llama3.1:8b

### Capability requirements

The model needs to:
1. Follow a system prompt reliably (agent persona + grounding instructions)
2. Call tools using structured JSON (native tool-calling)
3. Reason across multi-turn message history (ReAct trace)
4. Generate coherent multi-paragraph answers
5. Perform zero-shot classification (intent routing)

### Why not a larger model?

`llama3.1:70b` would give better results on all dimensions. But:
- Requires ~40GB VRAM (not available on student laptops)
- Single Ollama server can't parallelise 70B inference — demo becomes too slow
- Educational purpose requires a model students can run locally

### Why not a smaller model?

`llama3.2:3b` and `phi3.5:mini` fit in 4GB VRAM but fail reliably on:
- Multi-step tool selection (they confuse tool names or produce malformed JSON)
- Long context reasoning across 5 iteration traces
- Coherent long-form answer synthesis

8B is the empirically sweet spot: fits on most modern GPUs/Mac M-series, reliable tool-calling, good instruction following.

### Why llama3.1 specifically?

The Meta Llama 3.1 release introduced native function calling, making it the first Llama model with reliable Ollama tool-calling support. The 8B Q4_K_M quantisation (default Ollama pull) reduces size to ~4.7GB while preserving ~95% of the full precision model's quality.

---

## 20. Context Window Management

### The 2048 default problem

Ollama's default `num_ctx` is 2048 tokens. For a simple Q&A pipeline (system prompt ~200 tokens + question ~50 tokens + 5 chunks ×100 tokens = ~750 tokens), 2048 is adequate.

For the ReAct loop, it's catastrophically inadequate. A 5-iteration trace looks like:
- System prompt: ~500 tokens
- User query: ~50 tokens
- Iteration 1: thought (~100) + tool call (~50) + 5 chunks (~500) = ~650 tokens
- Iteration 2: thought (~100) + tool call (~50) + 5 chunks (~500) = ~650 tokens
- Iteration 3+: same pattern...

After 2 iterations, the context is already at ~1850 tokens with no room for the final answer. The model will start truncating earlier context — losing the tool results it was supposed to reason over.

`OLLAMA_NUM_CTX = 8192` gives:
- Comfortable headroom for 5 iterations of ReAct traces
- Full conversation buffer (2000 chars ≈ ~500 tokens)
- System prompt, memory recall, and answer generation room
- Maximum total context: ~6K tokens in the worst case

VRAM cost of a larger context window: approximately 1 GB additional for 8K vs 2K on llama3.1:8b. On 8GB VRAM hardware, this is acceptable.

---

## 21. Testing Strategy

### Why mock Ollama?

Unit tests should be fast (milliseconds, not seconds), deterministic (same result every run), and isolated (no external dependencies). A test that calls a real Ollama server:
- Takes 5-30 seconds per test
- Fails if Ollama isn't running or the model isn't pulled
- Produces different responses on different hardware or model versions
- Cannot test specific failure modes (what happens when Ollama returns a tool call with no function name?)

Mocking replaces Ollama with a `MagicMock` that returns canned responses. The mock is configured per test to return exactly the response needed:

```python
# Test: model calls a tool, then returns a final answer
mock_msg_tool = MagicMock()
mock_msg_tool.content = ""
mock_msg_tool.tool_calls = [MagicMock(...)]  # tool call

mock_msg_final = MagicMock()
mock_msg_final.content = "Iron Man is Tony Stark."
mock_msg_final.tool_calls = None  # final answer

client.chat.side_effect = [
    MagicMock(message=mock_msg_tool),   # first call → tool
    MagicMock(message=mock_msg_final),  # second call → answer
]
```

This setup lets you test the entire ReAct loop logic, trace collection, tool dispatch, and result assembly without any model inference.

### Why monkeypatch at the usage site?

Python module imports create name bindings. When `react_agent.py` does:
```python
from mcu_rag.tools.registry import execute_tool
```

...the name `execute_tool` in `react_agent`'s module namespace now points to the function object. Patching `mcu_rag.tools.registry.execute_tool` creates a new binding in `registry`'s namespace but doesn't affect the binding already created in `react_agent`. The test's patched version is never called.

Patching `mcu_rag.agents.react_agent.execute_tool` replaces the binding in `react_agent`'s namespace — which is what the function actually uses when it runs.

This is a fundamental Python testing principle: **patch where the name is looked up, not where it's defined**.

### Why the golden test set?

Unit tests verify behaviour with mocked data. Integration tests verify that the real system makes sensible decisions. The golden test set has 20 carefully chosen MCU questions with expected tool selections:

```python
("What are Wanda Maximoff's powers?",  expected_tools=["search_by_character"]),
("Compare Thor and Captain America",    expected_tools=["search_by_character", "search_by_character"]),
("What happened in Phase 3?",           expected_tools=["search_by_phase"]),
```

If the agent calls the wrong tool for "What are Wanda's powers?", the test catches it. This is a regression guard — future changes to prompts or tool schemas can't silently break tool selection accuracy.

---

## 22. What Was Not Built (and Why)

### Parallel LLM calls

The initial plan considered running multiple specialist agents in parallel. This was rejected because:
- One Ollama server processes one request at a time — "parallel" calls would queue and provide no speedup
- 8B models don't benefit from ensemble answers the way 70B+ models do
- The latency added by an Orchestrator + Specialist is < 5s; the educational clarity gained outweighs this

### LangChain or LlamaIndex agents

LlamaIndex is used for document ingestion and ChromaDB integration. LangChain and LlamaIndex both provide agent frameworks. These were deliberately not used for the agent layer because:
- Black boxes: students can't see the tool-calling mechanism
- Abstraction overhead: debugging is harder when the framework adds layers
- Ollama's native tool-calling API is simple enough to use directly
- Educational goal: students learn the mechanism, not the library

Direct Ollama API usage means every student can trace execution from their code to the model response with no hidden layers.

### GraphRAG / Knowledge Graphs

GraphRAG builds a knowledge graph from the corpus, enabling traversal queries ("What connects Thor to Wakanda?"). Rejected because:
- Requires significant additional infrastructure (graph database)
- Construction is computationally expensive at ingestion time
- The educational complexity gain is marginal for the course scope

The hybrid retrieval + agent pattern handles multi-hop questions adequately for this domain.

### Streaming agent traces

The ReAct loop currently returns a complete `AgentResult` after the full loop completes. Streaming intermediate steps (showing each thought and tool call as it happens) would improve the demo experience. This was deferred — the architecture supports it (`steps` are accumulated incrementally) but the Streamlit integration would require `st.empty()` placeholder management and is left as a future enhancement.

---

## Further Reading

- **BM25**: Robertson, S. & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* Foundations and Trends in Information Retrieval.
- **Reciprocal Rank Fusion**: Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). *Reciprocal rank fusion outperforms Condorcet and individual rank learning methods.* SIGIR.
- **ReAct**: Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.* ICLR 2023.
- **RAG**: Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020.
- **CrossEncoder vs Bi-Encoder**: Reimers, N. & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP 2019.
- **LLM-as-Judge**: Zheng, L. et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023.

---

> MarvelMind — *Custom Generative AI Systems for Enterprises* course mini project |
> Technical architecture document for educational use.
