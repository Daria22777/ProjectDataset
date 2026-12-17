import math

import pandas as pd

from app.structures.utils import format_duration

NUMERIC_FEATURES = [
    "popularity",
    "duration_ms",
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]


def quantile(sorted_values: list[float], q: float) -> float:
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = (n - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


class IQRAnalyzer:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.genres: list[str] = sorted(df["track_genre"].dropna().astype(str).unique().tolist())

    def analyze(self, feature: str, genre: str | None = None, k: float = 1.5, limit: int = 50) -> dict | None:
        if feature not in NUMERIC_FEATURES:
            raise ValueError(f"Неизвестный признак: {feature}")

        base = self.df if genre is None else self.df[self.df["track_genre"] == genre]
        cols = ["track_id", "track_name", "artists", "track_genre", "popularity", "duration_ms"]
        if feature not in cols:
            cols.append(feature)
        data = base[cols].dropna(subset=["track_id", feature]).drop_duplicates("track_id")
        if data.empty:
            return None

        values = sorted(data[feature].astype(float).tolist())
        q1 = quantile(values, 0.25)
        median = quantile(values, 0.5)
        q3 = quantile(values, 0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr

        series = data[feature].astype(float)
        low_mask = series < lower
        high_mask = series > upper
        outliers = data[low_mask | high_mask].copy()
        outliers["deviation"] = (outliers[feature].astype(float) - median).abs()
        outliers = outliers.sort_values("deviation", ascending=False).head(limit)

        rows = []
        for rec in outliers.to_dict("records"):
            value = float(rec[feature])
            rows.append(
                {
                    "track_id": rec["track_id"],
                    "track_name": rec["track_name"],
                    "artists": rec["artists"],
                    "track_genre": rec["track_genre"],
                    "popularity": int(rec["popularity"]),
                    "duration": format_duration(rec["duration_ms"]),
                    "value": round(value, 4),
                    "side": "ниже" if value < lower else "выше",
                }
            )

        return {
            "count": len(values),
            "min": round(values[0], 4),
            "q1": round(q1, 4),
            "median": round(median, 4),
            "q3": round(q3, 4),
            "max": round(values[-1], 4),
            "iqr": round(iqr, 4),
            "lower": round(lower, 4),
            "upper": round(upper, 4),
            "outliers_low": int(low_mask.sum()),
            "outliers_high": int(high_mask.sum()),
            "outliers": rows,
        }