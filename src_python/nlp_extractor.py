import logging
import re
from src_python.live_market_data import MARKET_DATA_HUB

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Loughran-McDonald inspired institutional financial sentiment lexicon
BULLISH_TERMS = {
    "beat": 1.2, "beats": 1.2, "surge": 1.4, "surges": 1.4, "rally": 1.2, "upgrade": 1.5,
    "upgraded": 1.5, "outperform": 1.3, "growth": 0.9, "record": 1.1, "strong": 0.9,
    "bullish": 1.4, "breakout": 1.1, "expansion": 1.0, "raises": 1.2, "raised": 1.2,
    "guidance": 0.5, "buyback": 1.1, "profit": 0.8, "accumulation": 1.1, "soars": 1.5,
    "gain": 0.8, "gains": 0.8, "positive": 0.8, "demand": 0.7, "ai": 0.5,
}

BEARISH_TERMS = {
    "miss": -1.3, "misses": -1.3, "plunge": -1.5, "plunges": -1.5, "downgrade": -1.5,
    "downgraded": -1.5, "underperform": -1.3, "lawsuit": -1.2, "probe": -1.1,
    "investigation": -1.2, "warning": -1.4, "cuts": -1.1, "cut": -1.0, "slump": -1.3,
    "bearish": -1.4, "crash": -1.6, "loss": -1.0, "losses": -1.0, "decline": -0.9,
    "tariff": -0.9, "antitrust": -1.2, "recall": -1.2, "delay": -0.8, "fall": -0.8,
    "falls": -0.8, "drop": -0.8, "drops": -0.8, "risk": -0.5, "layoffs": -0.7,
}

VOL_EVENT_TERMS = {"fomc", "cpi", "earnings", "fed", "rate", "tariff", "antitrust", "guidance", "sec", "macro"}


class FinBERTAlphaExtractor:
    """
    Institutional Financial News Sentiment & Event-Risk Filter.
    Ingests live Yahoo Finance RSS headlines and earnings calendar data via LiveMarketDataHub,
    scores directional sentiment [-1, +1] using a weighted financial lexicon, detects macro/earnings
    volatility catalysts, and emits an implied-volatility shock multiplier + blackout flag.
    """

    def __init__(self, prefer_live: bool = True):
        self.prefer_live = prefer_live
        logging.info("Initialized Institutional Financial News Sentiment & Event-Risk Pipeline.")

    def analyze_sentiment(self, text_corpus: str | list[str]) -> dict:
        if not text_corpus:
            return {"sentiment_score": 0.0, "volatility_shock_multiplier": 1.0, "event_catalyst": False}

        text = " ".join(text_corpus) if isinstance(text_corpus, list) else str(text_corpus)
        tokens = re.findall(r"[a-zA-Z]+", text.lower())
        if not tokens:
            return {"sentiment_score": 0.0, "volatility_shock_multiplier": 1.0, "event_catalyst": False}

        score_sum = 0.0
        hits = 0
        event_hits = 0
        for tok in tokens:
            if tok in BULLISH_TERMS:
                score_sum += BULLISH_TERMS[tok]
                hits += 1
            elif tok in BEARISH_TERMS:
                score_sum += BEARISH_TERMS[tok]
                hits += 1
            if tok in VOL_EVENT_TERMS:
                event_hits += 1

        # Normalize to [-1, +1]
        norm_score = max(-1.0, min(1.0, score_sum / max(3.0, hits * 1.1)))
        event_catalyst = event_hits >= 2
        # Negative sentiment or heavy macro/earnings catalysts expand implied volatility
        vol_mult = 1.0 + (0.08 if event_catalyst else 0.0) + max(0.0, -norm_score * 0.12)

        return {
            "sentiment_score": round(float(norm_score), 3),
            "volatility_shock_multiplier": round(float(vol_mult), 3),
            "event_catalyst": event_catalyst,
        }

    def analyze_symbol_live(self, symbol: str) -> dict:
        MARKET_DATA_HUB.prefer_live = self.prefer_live
        feed = MARKET_DATA_HUB.get_news_and_events(symbol)
        titles = [h["title"] for h in feed["headlines"]]
        res = self.analyze_sentiment(titles)
        return {
            "symbol": symbol.upper(),
            "source": feed["source"],
            "sentiment_score": res["sentiment_score"],
            "volatility_shock_multiplier": res["volatility_shock_multiplier"],
            "event_catalyst": res["event_catalyst"],
            "days_to_earnings": feed["days_to_earnings"],
            "earnings_blackout": feed["earnings_blackout"],
            "headlines": feed["headlines"][:5],
        }
