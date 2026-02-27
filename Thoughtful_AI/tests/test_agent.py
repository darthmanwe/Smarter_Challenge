"""Unit tests for ThoughtfulAgent matching logic.

These tests validate the hybrid TF-IDF + keyword matching pipeline
without requiring an Anthropic API key (LLM fallback is not tested here).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent import ThoughtfulAgent, MATCH_THRESHOLD
from data import KNOWLEDGE_BASE

agent = ThoughtfulAgent()


class TestExactMatch:
    """Each predefined question should return its own answer."""

    def test_eva_exact(self):
        resp = agent.get_response(KNOWLEDGE_BASE[0]["question"])
        assert resp == KNOWLEDGE_BASE[0]["answer"]

    def test_cam_exact(self):
        resp = agent.get_response(KNOWLEDGE_BASE[1]["question"])
        assert resp == KNOWLEDGE_BASE[1]["answer"]

    def test_phil_exact(self):
        resp = agent.get_response(KNOWLEDGE_BASE[2]["question"])
        assert resp == KNOWLEDGE_BASE[2]["answer"]

    def test_agents_overview_exact(self):
        resp = agent.get_response(KNOWLEDGE_BASE[3]["question"])
        assert resp == KNOWLEDGE_BASE[3]["answer"]

    def test_benefits_exact(self):
        resp = agent.get_response(KNOWLEDGE_BASE[4]["question"])
        assert resp == KNOWLEDGE_BASE[4]["answer"]


class TestParaphraseMatch:
    """Paraphrased questions should still match the correct entry."""

    def test_eva_paraphrase(self):
        resp = agent.get_response("What is EVA?")
        assert resp == KNOWLEDGE_BASE[0]["answer"]

    def test_cam_paraphrase(self):
        resp = agent.get_response("How does claims processing work?")
        assert resp == KNOWLEDGE_BASE[1]["answer"]

    def test_phil_paraphrase(self):
        resp = agent.get_response("Tell me about payment posting")
        assert resp == KNOWLEDGE_BASE[2]["answer"]

    def test_about_agents(self):
        resp = agent.get_response("What agents does Thoughtful AI have?")
        assert resp == KNOWLEDGE_BASE[3]["answer"]

    def test_benefits_paraphrase(self):
        resp = agent.get_response("Why should I use Thoughtful AI?")
        assert resp == KNOWLEDGE_BASE[4]["answer"]


class TestAcronymMatch:
    """Short acronym-only queries should match via keyword boost."""

    def test_eva_acronym(self):
        resp = agent.get_response("EVA")
        assert resp == KNOWLEDGE_BASE[0]["answer"]

    def test_cam_acronym(self):
        resp = agent.get_response("CAM")
        assert resp == KNOWLEDGE_BASE[1]["answer"]

    def test_phil_acronym(self):
        resp = agent.get_response("PHIL")
        assert resp == KNOWLEDGE_BASE[2]["answer"]


class TestNoMatch:
    """Unrelated queries should NOT match any predefined answer."""

    def test_weather(self):
        _, score = agent._match("What's the weather today?")
        assert score < MATCH_THRESHOLD

    def test_random(self):
        _, score = agent._match("How do I cook pasta?")
        assert score < MATCH_THRESHOLD


class TestEdgeCases:
    """Edge cases for input validation and robustness."""

    def test_empty_string(self):
        _, score = agent._match("")
        assert score < MATCH_THRESHOLD

    def test_whitespace_only(self):
        _, score = agent._match("     ")
        assert score < MATCH_THRESHOLD

    def test_special_characters(self):
        _, score = agent._match("!@#$%^&*()")
        assert score < MATCH_THRESHOLD

    def test_long_input(self):
        long_text = "I want to know about EVA the eligibility verification agent " * 20
        resp = agent.get_response(long_text)
        assert resp == KNOWLEDGE_BASE[0]["answer"]

    def test_mixed_case(self):
        resp = agent.get_response("what does EVA do?")
        assert resp == KNOWLEDGE_BASE[0]["answer"]
