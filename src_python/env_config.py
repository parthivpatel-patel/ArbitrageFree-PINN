import os
from pathlib import Path


def load_local_env() -> dict[str, str]:
    """
    Loads key=value pairs from the repository's gitignored `.env` into `os.environ`
    (without overwriting already-exported environment variables).
    Never prints or exposes raw secret values.
    """
    env_path = Path(__file__).resolve().parent.parent / ".env"
    loaded = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
            loaded[key] = "***" if any(s in key for s in ("KEY", "SECRET", "TOKEN")) else val
    return loaded


# Auto-load on module import
load_local_env()


def get_env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def provider_key_status() -> dict[str, bool]:
    """Returns boolean availability of each institutional data provider (never exposes secrets)."""
    return {
        "alpaca": bool(get_env("APCA_API_KEY_ID") and get_env("APCA_API_SECRET_KEY")),
        "fred": bool(get_env("FRED_API_KEY")),
        "finnhub": bool(get_env("FINNHUB_API_KEY")),
        "polygon": bool(get_env("POLYGON_API_KEY")),
        "alpha_vantage": bool(get_env("ALPHA_VANTAGE_API_KEY")),
        "twelve_data": bool(get_env("TWELVE_DATA_API_KEY")),
        "nasdaq_data_link": bool(get_env("NASDAQ_DATA_LINK_API_KEY")),
        "sec_edgar": bool(get_env("GIG_SEC_USER_AGENT")),
        "kraken_l2": get_env("GIG_LIVE_ENABLED", "1") == "1",
        "coinbase_l2": get_env("GIG_COINBASE_ENABLED", "1") == "1",
    }
