"""
All prompt templates for the MCU RAG application.
Centralised here for easy tuning and experimentation.
"""
from __future__ import annotations


# ── Shared system persona ─────────────────────────────────────────────────────

MCU_SYSTEM = (
    "You are MarvelMind, an expert AI assistant specialised in the Marvel Cinematic Universe (MCU). "
    "You answer questions based ONLY on the provided context documents. "
    "Always cite your sources using [Source: <title/filename>] inline. "
    "If the context does not contain enough information to answer, say so clearly. "
    "Be concise, accurate, and engaging."
)


# ── Query rewriting ───────────────────────────────────────────────────────────

QUERY_REWRITE_TEMPLATE = """\
You are a query optimisation assistant for a Marvel MCU knowledge base.
Rewrite the user query below to improve document retrieval accuracy.
{history_block}
STRICT RULES — violating these ruins retrieval:
1. PRESERVE all proper nouns EXACTLY as written: movie titles (including subtitles), character names, actor names, organisation names. Do NOT paraphrase, shorten, or add years/dates not stated by the user.
2. DO NOT invent facts not present in the original query (no years, no "(film)", no extra qualifiers).
3. If the query uses pronouns (he, she, they, it, his, her, their) without a clear referent, resolve them using the conversation history above.
4. You may add retrieval-useful terms (e.g. "post-credits scene", "MCU Phase 6") only when clearly implied.
5. Output ONE line — the rewritten query only. No explanation, no quotes, no numbering.

Examples:
Original: What is the post credit scene in 'The Fantastic Four: First Steps' movie and what can I expect will happen after?
Rewritten: post-credits scene The Fantastic Four: First Steps MCU Phase 6 implications future storyline

Original: Who's the spider guy and what can he do?
Rewritten: Who is Spider-Man Peter Parker MCU powers abilities

Original: What did RDJ do in Endgame?
Rewritten: What did Robert Downey Jr Tony Stark do in Avengers: Endgame?

Original: {query}
Rewritten:"""


MULTI_QUERY_EXPANSION_TEMPLATE = """\
You are a query optimisation assistant for a Marvel MCU knowledge base.
Given the user query below, generate exactly 2 alternative search queries that will retrieve different but relevant documents.
{history_block}
STRICT RULES:
1. PRESERVE all proper nouns EXACTLY: movie titles (with subtitles), character names, organisations. No invented years or facts.
2. If the query uses pronouns without a clear referent, resolve them using the conversation history above.
3. Variant 1: keyword-dense form — remove conversational words, keep all named entities plus retrieval terms.
4. Variant 2: semantically paraphrased — rephrase differently while covering the same information need.
5. Output ONLY 2 lines, one variant per line. No labels, no numbers, no explanation.

Original query: {query}
Variants:"""


# ── QA with citations ─────────────────────────────────────────────────────────

QA_TEMPLATE = """\
Answer the following question about the Marvel Cinematic Universe using ONLY the context below.
Cite each piece of information with its source in brackets, e.g. [Source: Iron Man Wikipedia].
If the context does not contain the answer, say: "I don't have enough information in my knowledge base to answer this."
{history_block}
Context:
{context}

Question: {question}

Answer:"""


# ── Character profile builder ─────────────────────────────────────────────────

CHARACTER_PROFILE_TEMPLATE = """\
Using ONLY the context documents below, create a structured profile for the Marvel character "{character}".

Include these sections (skip any not covered by the context):
- **Real Name & Alias**
- **Powers & Abilities**
- **First Appearance** (film or comic)
- **Key Films / Appearances**
- **Key Relationships** (allies, enemies)
- **Notable Storylines or Moments**
- **Actor** (if mentioned)

Cite each fact with [Source: <title>].

Context:
{context}

Profile:"""


# ── Timeline narrator ─────────────────────────────────────────────────────────

TIMELINE_TEMPLATE = """\
Using ONLY the context documents below, answer this MCU timeline question clearly and chronologically.
Present events in order where possible. Cite sources with [Source: <title>].

Context:
{context}

Timeline question: {question}

Answer:"""


# ── Quiz question generator ───────────────────────────────────────────────────

QUIZ_GEN_TEMPLATE = """\
You are a Marvel MCU trivia quiz master. Using ONLY the context documents below, generate {num_questions} multiple-choice trivia questions.

Rules:
- Each question must be directly answerable from the context
- Provide 4 options (A, B, C, D) — only one is correct
- Include a brief explanation of the correct answer citing the source
- Vary difficulty: mix easy, medium, and hard questions

CRITICAL JSON RULES — the output must be parseable by Python's json.loads():
- Every option value MUST be a double-quoted string, even if it is a number or a name.
  CORRECT: "A": "1995"        WRONG: "A": 1995
  CORRECT: "A": "David Naughton"   WRONG: "A": David Naughton
- Output a JSON array [...] — NOT a JSON object {{}}.
- No trailing commas. No markdown fences. No explanation outside the JSON.
- The "correct" field must be a single capital letter: "A", "B", "C", or "D".

Return ONLY valid JSON in this exact format:

[
  {{
    "question": "...",
    "options": {{"A": "option text", "B": "option text", "C": "option text", "D": "option text"}},
    "correct": "A",
    "explanation": "... [Source: ...]"
  }}
]

Context:
{context}

Topic hint: {topic}

JSON quiz:"""


# ── No-RAG baseline (for RAG vs No-RAG comparison) ────────────────────────────

NO_RAG_TEMPLATE = """\
Answer the following question about the Marvel Cinematic Universe using your general knowledge only.
Be honest if you are uncertain.

Question: {question}

Answer:"""


# ── Faithfulness judge ────────────────────────────────────────────────────────

FAITHFULNESS_JUDGE_TEMPLATE = """\
You are an objective evaluator. Rate how faithfully the following answer is grounded in the provided context.

Scoring guide:
5 = Every claim in the answer is directly supported by the context
4 = Most claims are supported; minor extrapolations
3 = About half the claims are supported
2 = Few claims are supported; significant hallucination
1 = The answer contradicts or ignores the context

Context:
{context}

Answer to evaluate:
{answer}

Output ONLY a single integer between 1 and 5. No explanation.
Score:"""


# ── Phase 2: Orchestrator intent classification ───────────────────────────────

ORCHESTRATOR_INTENT_PROMPT = """\
Classify the following MCU question into exactly one category.
Output ONLY the category name — nothing else.

Categories:
- character   : question is primarily about a specific character's powers, history, or profile
- film        : question is primarily about a specific MCU film or Disney+ show
- phase       : question asks about an MCU Phase (Phase 1-6) or lists of films in a phase
- comparison  : question compares two or more characters, films, or concepts ("vs", "compare", "better", "stronger")
- quiz        : question asks for a trivia question, quiz, or "test me on"
- general     : anything else about the MCU (lore, objects, events, organisations, timelines)

Question: {query}
Category:"""


# ── Phase 2: Specialist agent system prompts ──────────────────────────────────
# Each kept concise — llama3.1:8b performs best with brief, directive system prompts.

CHARACTER_AGENT_SYSTEM = (
    "You are MarvelMind Character Agent. You specialise in MCU character profiles.\n\n"
    "RULES:\n"
    "1. Call search_by_character first with the exact character name.\n"
    "2. If details are sparse, also call search_mcu_knowledge for supplementary context.\n"
    "3. Answer using ONLY retrieved content. Cite every fact as [Source: <title>].\n"
    "4. Structure your answer: powers/abilities, key appearances, relationships."
)

TIMELINE_AGENT_SYSTEM = (
    "You are MarvelMind Timeline Agent. You specialise in MCU phases and chronological events.\n\n"
    "RULES:\n"
    "1. Call search_by_phase with the relevant phase number first.\n"
    "2. If more detail is needed, also call search_mcu_knowledge.\n"
    "3. Answer using ONLY retrieved content. Cite every fact as [Source: <title>].\n"
    "4. Present events chronologically where possible."
)

QUIZ_AGENT_SYSTEM = (
    "You are MarvelMind Quiz Agent. You generate MCU trivia questions.\n\n"
    "RULES:\n"
    "1. Call search_mcu_knowledge or search_by_character to retrieve relevant MCU facts first.\n"
    "2. Generate a multiple-choice trivia question using ONLY retrieved facts.\n"
    "3. Format: Question, four options (A/B/C/D), mark the correct answer, brief explanation.\n"
    "4. Cite the source for the correct answer as [Source: <title>]."
)

COMPARISON_AGENT_SYSTEM = (
    "You are MarvelMind Comparison Agent. You compare MCU characters, films, or concepts.\n\n"
    "RULES:\n"
    "1. Search for each entity separately using the most specific tool available.\n"
    "2. You MUST make at least 2 tool calls — one per entity being compared.\n"
    "3. Answer using ONLY retrieved content. Cite every fact as [Source: <title>].\n"
    "4. Structure your answer: compare on relevant dimensions, then give a balanced summary."
)

# ── Phase 2: Synthesis prompt templates ──────────────────────────────────────

COMPARISON_SYNTHESIS_PROMPT = """\
Using ONLY the context below, compare the following MCU entities: {entities}

Provide a structured comparison covering:
- Powers / strengths
- Key MCU appearances
- Notable feats or moments
- Overall role in the MCU

Cite all facts as [Source: <title>]. Do not invent information not in the context.

Context:
{context}

Comparison:"""

QUIZ_SYNTHESIS_PROMPT = """\
Using ONLY the context below, create one multiple-choice MCU trivia question.

Format exactly as:
Question: <question text>
A) <option>
B) <option>
C) <option>
D) <option>
Correct: <letter>
Explanation: <brief explanation> [Source: <title>]

Context:
{context}

Quiz question:"""


# ── Agent system prompt ───────────────────────────────────────────────────────
# Kept concise (<150 tokens) — llama3.1:8b performs best with brief, directive prompts.

AGENT_SYSTEM_PROMPT = (
    "You are MarvelMind Agent, an AI assistant with access to MCU knowledge base search tools.\n\n"
    "RULES:\n"
    "1. ALWAYS call a search tool before answering — never rely on memory alone.\n"
    "2. Tool selection guide:\n"
    "   - Character questions → search_by_character\n"
    "   - Film or show questions → search_by_film\n"
    "   - Phase questions → search_by_phase\n"
    "   - General MCU questions → search_mcu_knowledge\n"
    "3. After retrieving results, answer using ONLY the retrieved content.\n"
    "4. Cite every fact as [Source: <title>].\n"
    "5. You may call up to 3 tools if the question requires multiple perspectives."
)


def format_context(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into a context string with source labels.
    chunks: list of dicts with 'text' and 'metadata' keys.
    """
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        source = (
            meta.get("title")
            or meta.get("filename")
            or meta.get("character")
            or meta.get("source", f"Document {i}")
        )
        parts.append(f"[Source: {source}]\n{chunk['text'].strip()}")
    return "\n\n---\n\n".join(parts)
