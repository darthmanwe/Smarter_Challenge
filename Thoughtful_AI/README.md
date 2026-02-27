# Thoughtful AI Customer Support Agent

A conversational AI agent that answers questions about **Thoughtful AI's** healthcare automation products. Built with a two-tier retrieval architecture: fast local matching for known questions, with an LLM fallback for everything else.

## Features

- **Hybrid Matching** — TF-IDF cosine similarity + keyword boosting for robust query matching on a small knowledge base
- **Knowledge-Injected LLM Fallback** — Anthropic Claude with the full knowledge base in its system prompt (RAG-lite), so even novel phrasings get accurate answers
- **Multi-Turn Conversation** — Chat history is passed to the LLM for contextual follow-ups
- **Graceful Degradation** — Works without an API key (predefined answers only); handles API errors without crashing
- **Input Validation** — Empty messages, overly long inputs, and edge cases are handled cleanly

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/Smarter_Challenge.git
cd Smarter_Challenge/Thoughtful_AI

# 2. Create and activate a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up your Anthropic API key
cp .env.example .env
# Edit .env and replace the placeholder with your real key
# Get a key at: https://console.anthropic.com/settings/keys

# 5. Run the agent
chainlit run app.py

# 6. Open the URL shown in terminal (default: http://localhost:8000)
```

## Running Tests

```bash
python -m pytest tests/ -v
```

Tests cover exact matches, paraphrased queries, acronym-only queries, unrelated queries, and edge cases (empty input, special characters, long input). Tests run without an API key.

## Architecture

```
User Query
    │
    ▼
Input Validation (empty/length check)
    │
    ▼
Text Preprocessing (lowercase, strip punctuation)
    │
    ▼
┌─────────────────────────────┐
│     Hybrid Matching         │
│  TF-IDF (bigrams) + score   │
│  Keyword boost    + score   │
│  Combined score (clamped)   │
└─────────────────────────────┘
    │                    │
    │ score >= 0.45      │ score < 0.45
    ▼                    ▼
Predefined Answer    Claude LLM (knowledge-injected)
    │                    │
    └────────┬───────────┘
             ▼
        Chat Response
```

**Two-tier retrieval**: The first tier is a fast, local TF-IDF + keyword matcher over 5 predefined Q&A pairs. When confidence is high, we return the answer directly with zero latency and zero API cost. When confidence is low, the second tier sends the query to Claude with the entire knowledge base injected into the system prompt, allowing it to synthesize accurate answers even for novel phrasings.

## Design Decisions

| Decision | Rationale |
|---|---|
| **TF-IDF + keyword boost** (hybrid) | Pure TF-IDF on a 5-document corpus produces unreliable IDF weights. Keyword boosting compensates for acronyms (EVA, CAM, PHIL) and domain terms. |
| **Bigrams** `ngram_range=(1,2)` | Captures meaningful phrases like "claims processing" and "payment posting" that unigrams would scatter. |
| **Knowledge-injected fallback** | A naive LLM fallback with no context would hallucinate about Thoughtful AI. Injecting all 5 Q&A pairs (~500 tokens) into the system prompt is cheap and turns Claude into a capable synthesizer. |
| **Chainlit** | Purpose-built for conversational AI with built-in chat history, markdown rendering, and a polished UI. |
| **Graceful degradation** | Predefined matching is fully local. The agent stays partially functional with no API key or during outages. |

## Tech Stack

- **Python 3.10+**
- **[Chainlit](https://docs.chainlit.io/)** — Chat UI framework
- **[scikit-learn](https://scikit-learn.org/)** — TF-IDF vectorization and cosine similarity
- **[Anthropic SDK](https://docs.anthropic.com/)** — Claude LLM for fallback responses
- **[python-dotenv](https://pypi.org/project/python-dotenv/)** — Environment variable management
