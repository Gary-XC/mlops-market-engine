"""Shared feature calculations for offline training and live inference."""

FEATURE_NAMES = ["return_1m", "rel_range", "gap"]


def compute_features(bar: dict, prev_close: float) -> dict[str, float]:
    """Compute the 3 deterministic features for a single live 1m bar."""
    open_ = float(bar["open"])
    high = float(bar["high"])
    low = float(bar["low"])
    close = float(bar["close"])
    prev = float(prev_close)

    if prev <= 0 or close <= 0:
        raise ValueError("Prices must be positive to compute features")

    return {
        "return_1m": (close - prev) / prev,
        "rel_range": (high - low) / close,
        "gap": (open_ - prev) / prev,
    }


def compute_features_df(df):
    """Compute the same 3 deterministic features over an OHLCV DataFrame."""
    import pandas as pd

    prev_close = df["close"].shift(1)
    return pd.DataFrame(
        {
            "return_1m": (df["close"] - prev_close) / prev_close,
            "rel_range": (df["high"] - df["low"]) / df["close"],
            "gap": (df["open"] - prev_close) / prev_close,
        },
        index=df.index,
    )


def features_to_vector(features: dict[str, float]) -> list[float]:
    """Return feature values ordered strictly by FEATURE_NAMES."""
    return [float(features[name]) for name in FEATURE_NAMES]
