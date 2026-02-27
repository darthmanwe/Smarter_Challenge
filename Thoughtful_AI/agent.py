import logging
import os
import re
from typing import Optional

import anthropic
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from data import KNOWLEDGE_BASE

load_dotenv()

logger = logging.getLogger(__name__)

MATCH_THRESHOLD = 0.35
KEYWORD_BOOST_PER_MATCH = 0.2
MAX_INPUT_LENGTH = 500
LLM_MODEL = "claude-haiku-4-5-20251001"


def _build_system_prompt() -> str:
    """Build a system prompt that injects the full knowledge base into Claude."""
    kb_section = "\n".join(
        f"Q: {entry['question']}\nA: {entry['answer']}"
        for entry in KNOWLEDGE_BASE
    )
    return (
        "You are a friendly, professional customer support agent for "
        "Thoughtful AI, a company that builds AI-powered automation agents "
        "for healthcare revenue cycle management.\n\n"
        "Here is your knowledge base:\n"
        f"{kb_section}\n\n"
        "When the user's question relates to Thoughtful AI or its agents, "
        "answer using the knowledge base above. You may rephrase for "
        "clarity but do not invent facts beyond what is provided.\n"
        "For questions unrelated to Thoughtful AI, be helpful and polite, "
        "but let the user know your expertise is in Thoughtful AI's products."
    )


SYSTEM_PROMPT = _build_system_prompt()


class ThoughtfulAgent:
    """Customer support agent with hybrid TF-IDF + keyword matching
    and an Anthropic Claude LLM fallback."""

    def __init__(self) -> None:
        questions = [self._preprocess(e["question"]) for e in KNOWLEDGE_BASE]

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), stop_words="english"
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(questions)

        self._llm_available = False
        self._client: Optional[anthropic.Anthropic] = None

        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if api_key and not api_key.startswith("sk-ant-xxx"):
            self._client = anthropic.Anthropic(api_key=api_key)
            self._llm_available = True
            logger.info("Anthropic client initialised — LLM fallback enabled")
        else:
            logger.warning(
                "ANTHROPIC_API_KEY not set or placeholder — "
                "LLM fallback disabled; only predefined answers available"
            )

    @staticmethod
    def _preprocess(text: str) -> str:
        """Lowercase, strip punctuation, collapse whitespace."""
        text = text.lower()
        text = re.sub(r"[^\w\s]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _keyword_scores(self, query: str) -> list[float]:
        """Return a keyword-boost score for each knowledge-base entry.

        The boost scales with the number of matched keywords so that
        queries hitting multiple keywords for an entry score higher.
        """
        tokens = set(query.split())
        scores: list[float] = []
        for entry in KNOWLEDGE_BASE:
            num_matched = len(tokens & set(entry["keywords"]))
            scores.append(KEYWORD_BOOST_PER_MATCH * num_matched)
        return scores

    def _match(self, query: str) -> tuple[int, float]:
        """Return (best_index, combined_score) using hybrid matching."""
        processed = self._preprocess(query)
        query_vec = self._vectorizer.transform([processed])

        tfidf_scores = cosine_similarity(query_vec, self._tfidf_matrix)[0]
        keyword_scores = self._keyword_scores(processed)

        combined = [
            min(t + k, 1.0)
            for t, k in zip(tfidf_scores, keyword_scores)
        ]

        best_idx = int(max(range(len(combined)), key=lambda i: combined[i]))
        best_score = combined[best_idx]

        logger.debug(
            "Match scores — TF-IDF: %s | Keyword: %s | Combined: %s | "
            "Best: idx=%d score=%.3f",
            [f"{s:.3f}" for s in tfidf_scores],
            keyword_scores,
            [f"{s:.3f}" for s in combined],
            best_idx,
            best_score,
        )
        return best_idx, best_score

    def _llm_response(self, query: str, history: list[dict] | None = None) -> str:
        """Call Anthropic Claude with the knowledge-injected system prompt."""
        if not self._llm_available or self._client is None:
            return (
                "I'm sorry, I can only answer predefined questions about "
                "Thoughtful AI right now. Please try asking about our agents "
                "like EVA, CAM, or PHIL!"
            )

        messages: list[dict] = []
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": query[:MAX_INPUT_LENGTH]})

        try:
            resp = self._client.messages.create(
                model=LLM_MODEL,
                max_tokens=512,
                system=SYSTEM_PROMPT,
                messages=messages,
            )
            return resp.content[0].text
        except anthropic.APIError as exc:
            logger.error("Anthropic API error: %s", exc)
            return (
                "I'm having trouble connecting to my AI backend right now. "
                "I can still answer predefined questions about Thoughtful AI's "
                "agents — try asking about EVA, CAM, or PHIL!"
            )

    def get_response(
        self,
        query: str,
        history: list[dict] | None = None,
    ) -> str:
        """Main entry point: match against knowledge base or fall back to LLM."""
        best_idx, best_score = self._match(query)

        if best_score >= MATCH_THRESHOLD:
            logger.info(
                "Predefined match (score=%.3f): %s",
                best_score,
                KNOWLEDGE_BASE[best_idx]["question"],
            )
            return KNOWLEDGE_BASE[best_idx]["answer"]

        logger.info("No confident match (best=%.3f) — routing to LLM", best_score)
        return self._llm_response(query, history)
