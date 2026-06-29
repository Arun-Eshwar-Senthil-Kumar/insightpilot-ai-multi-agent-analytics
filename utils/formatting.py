"""
utils/formatting.py
Helper functions for formatting numbers, currency, and percentages
consistently across the InsightPilot AI platform.
"""


def format_currency(value: float, symbol: str = "$", decimals: int = 2) -> str:
    """
    Format a float as a currency string.
    Example: 1234567.89  →  "$1,234,567.89"
    """
    try:
        return f"{symbol}{value:,.{decimals}f}"
    except (TypeError, ValueError):
        return f"{symbol}0.00"


def format_number(value, decimals: int = 0) -> str:
    """
    Format a number with comma separators.
    Example: 123456  →  "123,456"
    """
    try:
        if decimals == 0:
            return f"{int(value):,}"
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return "0"


def safe_percentage(numerator: float, denominator: float, decimals: int = 1) -> str:
    """
    Safely compute and format a percentage string.
    Returns "0.0%" if denominator is zero or inputs are invalid.
    """
    try:
        if denominator == 0:
            return "0.0%"
        pct = (numerator / denominator) * 100
        return f"{pct:.{decimals}f}%"
    except (TypeError, ValueError, ZeroDivisionError):
        return "0.0%"


def format_large_number(value: float) -> str:
    """
    Abbreviate large numbers for dashboard display.
    Example: 1,500,000  →  "1.5M"
             23,500      →  "23.5K"
    """
    try:
        value = float(value)
        if abs(value) >= 1_000_000:
            return f"{value / 1_000_000:.1f}M"
        if abs(value) >= 1_000:
            return f"{value / 1_000:.1f}K"
        return f"{value:.0f}"
    except (TypeError, ValueError):
        return "0"


def format_metric_delta(current: float, previous: float) -> str:
    """
    Compute a delta string for st.metric (e.g. "+12.3%" or "-5.1%").
    """
    try:
        if previous == 0:
            return "N/A"
        delta_pct = ((current - previous) / abs(previous)) * 100
        sign = "+" if delta_pct >= 0 else ""
        return f"{sign}{delta_pct:.1f}%"
    except (TypeError, ValueError, ZeroDivisionError):
        return "N/A"
