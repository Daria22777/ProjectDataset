from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_PRIME = 2147483647


class LSHRecommender:
    """Поиск похожих названий «альбом — трек» по коэффициенту Жаккара."""

    def __init__(
        self,
        csv_path: str | Path,
        left_col: str,
        right_col: str,
        width: int = 4,
        num_perm: int = 32,
        bands: int = 8,
        max_options: int = 2000,
        seed: int = 42,
    ):
        if num_perm % bands != 0:
            raise ValueError("num_perm должно делиться на bands")

        raw_df = pd.read_csv(csv_path, usecols=[left_col, right_col, "popularity"])
        df = raw_df.dropna()

        left_series = df[left_col].astype(str).str.strip()
        right_series = df[right_col].astype(str).str.strip()
        df["name"] = left_series + " — " + right_series

        df = df.sort_values("popularity", ascending=False)
        df = df.drop_duplicates("name")

        self.names: list[str] = df["name"].tolist()
        self.popularity: list[int] = df["popularity"].astype(int).tolist()
        self.width = width
        self.bands = bands
        self.rows = num_perm // bands
        self.max_options = max_options

        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _PRIME, size=num_perm, dtype=np.int64)
        self.b = rng.integers(0, _PRIME, size=num_perm, dtype=np.int64)

        self.shingles: list[frozenset[int]] = []
        self.buckets: dict[int, list[int]] = defaultdict(list)
        self.inverted: dict[int, list[int]] = defaultdict(list)

        for idx in range(len(self.names)):
            name = self.names[idx]
            sh = self._shingles(name)
            self.shingles.append(sh)

            for s in sh:
                self.inverted[s].append(idx)

            sig = self._signature(sh)
            if sig is not None:
                band_keys = self._band_keys(sig)
                for key in band_keys:
                    self.buckets[key].append(idx)

    @staticmethod
    def _normalize(text: str) -> str:
        lowered = str(text).lower()
        chars = []
        for ch in lowered:
            if ch.isalnum() or ch.isspace():
                chars.append(ch)
            else:
                chars.append(" ")
        cleaned = "".join(chars)
        words = cleaned.split()
        return " ".join(words)

    @staticmethod
    def _hash_shingle(piece: str) -> int:
        # Полиномиальный хеш строки без внешних модулей
        h = 0
        for ch in piece:
            h = (h * 31 + ord(ch)) % _PRIME
        return h

    def _shingles(self, text: str) -> frozenset[int]:
        clean_text = self._normalize(text)
        if not clean_text:
            return frozenset()

        if len(clean_text) <= self.width:
            hashed = self._hash_shingle(clean_text)
            return frozenset({hashed})

        shingle_hashes = []
        limit = len(clean_text) - self.width + 1
        for i in range(limit):
            piece = clean_text[i : i + self.width]
            hashed = self._hash_shingle(piece)
            shingle_hashes.append(hashed)

        return frozenset(shingle_hashes)

    def _signature(self, sh: frozenset[int]) -> np.ndarray | None:
        if not sh:
            return None

        x = np.fromiter(sh, dtype=np.int64)
        products = np.outer(x, self.a)
        hashes = (products + self.b) % _PRIME
        return hashes.min(axis=0)

    def _band_keys(self, sig: np.ndarray) -> list[int]:
        keys = []
        for band in range(self.bands):
            start = band * self.rows
            end = (band + 1) * self.rows
            part = sig[start:end].tolist()
            band_tuple = tuple([band] + part)
            keys.append(hash(band_tuple))
        return keys

    def get_all_names(self) -> list[str]:
        """Самые популярные названия — для подсказок в datalist."""
        return self.names[: self.max_options]

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        sh = self._shingles(query)
        if not sh:
            return []

        candidates: set[int] = set()
        sig = self._signature(sh)
        if sig is not None:
            band_keys = self._band_keys(sig)
            for key in band_keys:
                bucket_items = self.buckets.get(key, [])
                candidates.update(bucket_items)

        if len(candidates) < top_k:
            counts: dict[int, int] = defaultdict(int)
            for s in sh:
                matching_indices = self.inverted.get(s, [])
                for idx in matching_indices:
                    counts[idx] += 1

            ranked = []
            for idx, count in counts.items():
                ranked.append((count, idx))
            ranked.sort(reverse=True)

            limit = top_k * 20
            for _, idx in ranked[:limit]:
                candidates.add(idx)

        scored = []
        for idx in candidates:
            other = self.shingles[idx]
            intersection_count = len(sh & other)
            if intersection_count > 0:
                union_count = len(sh | other)
                jaccard = intersection_count / union_count
                scored.append((jaccard, self.popularity[idx], idx))

        scored.sort(reverse=True)
        top_scored = scored[:top_k]

        results = []
        for score, pop, idx in top_scored:
            item = {
                "name": self.names[idx],
                "score": round(score, 3),
                "popularity": pop,
            }
            results.append(item)

        return results
