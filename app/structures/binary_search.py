from functools import lru_cache
import numpy as np
import pandas as pd

from app.config import CSV_PATH

class SpotifyBinarySearch:
    def __init__(self, csv_path=CSV_PATH):
        self.df = pd.read_csv(
            csv_path,
            usecols=["track_genre", "tempo", "duration_ms", "popularity"],
        ).dropna()

        self.genres = sorted(self.df["track_genre"].unique().tolist())
        self.durations_sec = (self.df["duration_ms"] // 1000).astype(int).to_numpy()

    def search_tempo_cap(self, genre: str, target_prob: float = 0.90) -> dict:
        """1. Минимальный темп X, в который укладываются >= target_prob треков жанра"""
        sub = self.df[self.df["track_genre"] == genre]
        if sub.empty:
            return {"error": f"Жанр {genre} не найден"}

        tempos = sub["tempo"].astype(int).to_numpy()
        l, r, result = int(tempos.min()), int(tempos.max()), -1

        while l <= r:
            mid = (l + r) // 2
            if (np.sum(tempos <= mid) / len(tempos)) >= target_prob:
                result = mid
                r = mid - 1
            else:
                l = mid + 1

        actual_prob = round(float(np.sum(tempos <= result) / len(tempos)) * 100, 2) if result != -1 else 0
        return {"result": result, "actual_prob": actual_prob, "count": len(tempos)}

    def search_short_duration(self, max_fraction: float = 0.20) -> dict:
        """2. Максимальная длительность X (сек), чтобы доля треков <= X была <= max_fraction"""
        total = len(self.durations_sec)
        min_d, max_d = int(self.durations_sec.min()), int(self.durations_sec.max())
        l, r, result = min_d, max_d, -1

        while l <= r:
            mid = (l + r) // 2
            if (np.sum(self.durations_sec <= mid) / total) <= max_fraction:
                result = mid
                l = mid + 1
            else:
                r = mid - 1

        actual_share = round(float(np.sum(self.durations_sec <= result) / total) * 100, 2) if result != -1 else 0
        return {"result": result, "actual_share": actual_share, "min_d": min_d, "max_d": max_d}

    def search_top_popularity(self, genre: str, top_fraction: float = 0.05) -> dict:
        """3. Минимальный балл популярности X, выше которого находятся <= top_fraction треков жанра"""
        sub = self.df[self.df["track_genre"] == genre]
        if sub.empty:
            return {"error": f"Жанр {genre} не найден"}

        pops = sub["popularity"].astype(int).to_numpy()
        l, r, result = 0, 100, -1

        while l <= r:
            mid = (l + r) // 2
            if (np.sum(pops >= mid) / len(pops)) <= top_fraction:
                result = mid
                r = mid - 1
            else:
                l = mid + 1

        actual_share = round(float(np.sum(pops >= result) / len(pops)) * 100, 2) if result != -1 else 0
        return {"result": result, "actual_share": actual_share}

@lru_cache(maxsize=1)
def get_spotify_bsearch() -> SpotifyBinarySearch:
    return SpotifyBinarySearch()
