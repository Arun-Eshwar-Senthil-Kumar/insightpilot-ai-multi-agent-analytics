"""
agents/rag_agent.py
────────────────────
Lightweight "RAG-style" business-rule retrieval.
No vector database — uses TF-IDF-inspired keyword overlap scoring
to surface the most relevant rules from docs/business_rules.txt.
"""

import re
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import BUSINESS_RULES_PATH, RAG_TOP_N


STOPWORDS = {
    "the","a","an","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","need","to","of","in",
    "for","on","with","at","by","from","about","as","into",
    "through","before","after","above","below","between","out",
    "off","over","under","again","then","once","here","there",
    "when","where","why","how","all","both","each","few","more",
    "most","other","some","such","no","nor","not","only","own",
    "same","so","than","too","very","just","i","me","my","we",
    "our","you","your","it","its","this","that","these","those",
    "what","which","who","whom","show","give","tell","get",
    "please","want","find","list","display","provide","analyze","me",
}


def _tokenize(text: str) -> set:
    text   = text.lower()
    text   = re.sub(r"[^\w\s]", " ", text)
    tokens = {t for t in text.split() if t and t not in STOPWORDS and len(t) > 2}
    return tokens


def _load_rules(path: str) -> list:
    """Read business_rules.txt, return list of non-empty rule strings."""
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as fh:
        lines = [ln.strip() for ln in fh.readlines()]
    return [ln for ln in lines if ln]


class RAGAgent:
    """
    Scores each business rule by keyword overlap with the user question,
    returns the top-N most relevant rules with scores and matched keywords.
    """

    def __init__(self):
        self.rules_path = BUSINESS_RULES_PATH
        self.top_n      = RAG_TOP_N
        self._rules     = _load_rules(self.rules_path)

    def run(self, question: str, keywords: list = None) -> dict:
        """
        Retrieve the most relevant business rules for the given question.

        Parameters
        ----------
        question : str  – original user question
        keywords : list – pre-tokenised keywords (from QueryUnderstandingAgent)

        Returns
        -------
        {
            "rules":   list[dict]  – each has rule/score/matched_keywords
            "total_rules_searched": int
            "warning": str | None
        }
        """
        result = {
            "rules":                  [],
            "total_rules_searched":   0,
            "warning":                None,
        }

        if not self._rules:
            result["warning"] = f"Business rules file not found at {self.rules_path}."
            return result

        # Build combined token set from question + any pre-extracted keywords
        q_tokens = _tokenize(question)
        if keywords:
            q_tokens |= {t.lower() for t in keywords if len(t) > 2}

        if not q_tokens:
            result["warning"] = "Could not extract meaningful keywords from the question."
            return result

        scored = []
        for rule in self._rules:
            rule_tokens   = _tokenize(rule)
            matched       = q_tokens & rule_tokens
            score         = len(matched)
            # Boost for longer matches (partial substring)
            for qt in q_tokens:
                if len(qt) > 4 and qt in rule.lower():
                    score += 0.5
            scored.append({
                "rule":             rule,
                "score":            round(score, 2),
                "matched_keywords": sorted(matched),
            })

        # Sort descending by score, keep top-N
        scored.sort(key=lambda x: x["score"], reverse=True)
        top_rules = scored[: self.top_n]

        result["rules"]                = top_rules
        result["total_rules_searched"] = len(self._rules)

        if all(r["score"] == 0 for r in top_rules):
            result["warning"] = (
                "No strong keyword matches found. "
                "Showing generic top rules by default."
            )

        return result
