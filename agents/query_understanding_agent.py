"""
agents/query_understanding_agent.py
────────────────────────────────────
Analyses the user's natural-language question using pure Python NLP (no
external API).  Detects intent and extracts structured filters.
"""

import re
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import DATABASE_PATH, SALES_TABLE
from utils.database_utils import get_unique_values, check_database_exists


# ── Intent keyword maps ───────────────────────────────────────────────────────

INTENT_PATTERNS = {
    "prediction":         ["predict", "forecast", "future", "next month", "next quarter",
                           "projection", "estimate", "upcoming"],
    "revenue_by_category":["category", "categories", "segment", "breakdown by category",
                           "per category", "which category"],
    "revenue_by_country": ["country", "countries", "region", "geography", "market",
                           "where", "location", "nation"],
    "monthly_trend":      ["monthly", "month", "trend", "over time", "growth",
                           "progression", "timeline", "historical", "per month"],
    "top_products":       ["top product", "best product", "highest product",
                           "best selling", "popular product", "product ranking",
                           "leading product"],
    "overall_summary":    ["summary", "overview", "overall", "general", "total",
                           "performance", "snapshot", "report", "dashboard"],
    "category_filter":    ["electronics", "clothing", "food", "home", "sports", "beauty"],
    "country_filter":     ["india", "usa", "uk", "canada", "australia",
                           "germany", "france", "brazil"],
}

MONTHS_MAP = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05",     "june": "06",     "july": "07",   "august": "08",
    "september": "09","october": "10",  "november": "11","december": "12",
    "jan": "01", "feb": "02", "mar": "03", "apr": "04",
    "jun": "06", "jul": "07", "aug": "08", "sep": "09",
    "oct": "10", "nov": "11", "dec": "12",
}

STOPWORDS = {
    "the","a","an","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","need","dare","used",
    "to","of","in","for","on","with","at","by","from","about",
    "as","into","through","during","before","after","above","below",
    "between","out","off","over","under","again","further","then",
    "once","here","there","when","where","why","how","all","both",
    "each","few","more","most","other","some","such","no","nor","not",
    "only","own","same","so","than","too","very","just","i","me","my",
    "we","our","you","your","it","its","this","that","these","those",
    "what","which","who","whom","show","me","give","tell","get",
    "please","want","find","list","display","provide","analyze","analyse",
}


class QueryUnderstandingAgent:
    """
    Detects intent and extracts filters from a plain-English question.
    Falls back to DB-driven unique values when the database is available.
    """

    def __init__(self):
        self._countries  = []
        self._categories = []
        self._products   = []
        self._load_db_values()

    # ── private helpers ───────────────────────────────────────────────────────

    def _load_db_values(self):
        """Load unique lookup values from the database (best-effort)."""
        if check_database_exists(DATABASE_PATH):
            self._countries  = [v.lower() for v in get_unique_values(DATABASE_PATH, SALES_TABLE, "country")]
            self._categories = [v.lower() for v in get_unique_values(DATABASE_PATH, SALES_TABLE, "category")]
            self._products   = [v.lower() for v in get_unique_values(DATABASE_PATH, SALES_TABLE, "product")]

    def _tokenize(self, text: str) -> list:
        """Lowercase, strip punctuation, remove stopwords."""
        text  = text.lower()
        text  = re.sub(r"[^\w\s]", " ", text)
        tokens = [t for t in text.split() if t and t not in STOPWORDS]
        return tokens

    def _detect_intent(self, question_lower: str, tokens: list) -> str:
        """
        Score each intent by keyword matches and return the best one.
        Falls back to 'overall_summary' when the score is tied at zero.
        """
        scores = {intent: 0 for intent in INTENT_PATTERNS}
        for intent, keywords in INTENT_PATTERNS.items():
            for kw in keywords:
                if kw in question_lower:
                    scores[intent] += 1

        # also token-level match
        for intent, keywords in INTENT_PATTERNS.items():
            for kw in keywords:
                kw_tokens = kw.split()
                if all(t in tokens for t in kw_tokens):
                    scores[intent] += 1

        best_intent = max(scores, key=scores.get)
        return best_intent if scores[best_intent] > 0 else "overall_summary"

    def _extract_country(self, question_lower: str) -> str:
        """Return first matching country name found in the question."""
        candidates = self._countries or [
            "india", "usa", "uk", "canada", "australia",
            "germany", "france", "brazil",
        ]
        for c in candidates:
            if c in question_lower:
                return c.title()
        return None

    def _extract_category(self, question_lower: str) -> str:
        candidates = self._categories or [
            "electronics", "clothing", "food", "home", "sports", "beauty",
        ]
        for c in candidates:
            if c in question_lower:
                return c.title()
        return None

    def _extract_product(self, question_lower: str) -> str:
        """Match longest product name first to avoid partial over-matching."""
        candidates = sorted(self._products, key=len, reverse=True)
        for p in candidates:
            if p in question_lower:
                # Return title-cased original
                return " ".join(w.capitalize() for w in p.split())
        return None

    def _extract_month(self, question_lower: str) -> str:
        for name, num in MONTHS_MAP.items():
            if name in question_lower:
                return num
        return None

    def _extract_year(self, question_lower: str) -> str:
        match = re.search(r"\b(20\d{2})\b", question_lower)
        return match.group(1) if match else None

    # ── public API ────────────────────────────────────────────────────────────

    def run(self, question: str) -> dict:
        """
        Analyse the user question.

        Returns
        -------
        {
            "intent":   str,
            "filters":  {"country": …, "category": …, "product": …,
                         "month": …, "year": …},
            "keywords": list[str],
        }
        """
        if not question or not question.strip():
            return {
                "intent":   "unknown",
                "filters":  {"country": None, "category": None,
                             "product": None, "month": None, "year": None},
                "keywords": [],
            }

        q_lower  = question.lower()
        tokens   = self._tokenize(question)
        intent   = self._detect_intent(q_lower, tokens)

        # Refine intent with explicit filter detections
        country  = self._extract_country(q_lower)
        category = self._extract_category(q_lower)
        product  = self._extract_product(q_lower)
        month    = self._extract_month(q_lower)
        year     = self._extract_year(q_lower)

        # If a filter was found but intent is generic, upgrade intent
        if country and intent == "overall_summary":
            intent = "country_filter"
        if category and intent == "overall_summary":
            intent = "category_filter"
        if product and intent == "overall_summary":
            intent = "product_filter"

        return {
            "intent": intent,
            "filters": {
                "country":  country,
                "category": category,
                "product":  product,
                "month":    month,
                "year":     year,
            },
            "keywords": tokens,
        }
