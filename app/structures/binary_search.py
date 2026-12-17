from functools import lru_cache
import numpy as np
import pandas as pd

from app.config import CSV_PATH


class SpotifyBinarySearch:
    def __init__(self, csv_path=CSV_PATH):
        columns = ["track_genre", "tempo", "duration_ms", "popularity"]
        raw_df = pd.read_csv(csv_path, usecols=columns)
        self.df = raw_df.dropna()

        unique_genres = self.df["track_genre"].unique().tolist()
        self.genres = sorted(unique_genres)

        durations_in_seconds = self.df["duration_ms"] // 1000
        self.durations_sec = durations_in_seconds.astype(int).to_numpy()

    def search_tempo_cap(self, genre: str, target_prob: float = 0.90) -> dict:
        """1. Минимальный темп X, в который укладываются >= target_prob треков жанра."""
        sub = self.df[self.df["track_genre"] == genre]
        if sub.empty:
            return {"error": f"Жанр {genre} не найден"}

        tempos = sub["tempo"].astype(int).to_numpy()
        total = len(tempos)

        left = int(tempos.min())
        right = int(tempos.max())
        result = -1

        while left <= right:
            mid = (left + right) // 2
            matching_count = int(np.sum(tempos <= mid))
            share = matching_count / total

            if share >= target_prob:
                result = mid
                right = mid - 1
            else:
                left = mid + 1

        if result == -1:
            actual_prob = 0.0
        else:
            final_count = int(np.sum(tempos <= result))
            actual_prob = round((final_count / total) * 100, 2)

        return {
            "result": result,
            "actual_prob": actual_prob,
            "count": total,
        }

    def search_short_duration(self, max_fraction: float = 0.20) -> dict:
        """2. Максимальная длительность X (сек), чтобы доля треков <= X была <= max_fraction."""
        total = len(self.durations_sec)
        min_d = int(self.durations_sec.min())
        max_d = int(self.durations_sec.max())

        left = min_d
        right = max_d
        result = -1

        while left <= right:
            mid = (left + right) // 2
            matching_count = int(np.sum(self.durations_sec <= mid))
            share = matching_count / total

            if share <= max_fraction:
                result = mid
                left = mid + 1
            else:
                right = mid - 1

        if result == -1:
            actual_share = 0.0
        else:
            final_count = int(np.sum(self.durations_sec <= result))
            actual_share = round((final_count / total) * 100, 2)

        return {
            "result": result,
            "actual_share": actual_share,
            "min_d": min_d,
            "max_d": max_d,
        }

    def search_top_popularity(self, genre: str, top_fraction: float = 0.05) -> dict:
        """3. Минимальный балл популярности X, выше которого находятся <= top_fraction треков жанра."""
        sub = self.df[self.df["track_genre"] == genre]
        if sub.empty:
            return {"error": f"Жанр {genre} не найден"}

        pops = sub["popularity"].astype(int).to_numpy()
        total = len(pops)

        left = 0
        right = 100
        result = -1

        while left <= right:
            mid = (left + right) // 2
            matching_count = int(np.sum(pops >= mid))
            share = matching_count / total

            if share <= top_fraction:
                result = mid
                right = mid - 1
            else:
                left = mid + 1

        if result == -1:
            actual_share = 0.0
        else:
            final_count = int(np.sum(pops >= result))
            actual_share = round((final_count / total) * 100, 2)

        return {
            "result": result,
            "actual_share": actual_share,
        }


@lru_cache(maxsize=1)
def get_spotify_bsearch() -> SpotifyBinarySearch:
    return SpotifyBinarySearch()
