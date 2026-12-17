import heapq
import re
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_PRIME = 2147483647  # 2^31 - 1, чтобы a * x не переполняло int64


class LSHRecommender:
    """Поиск похожих названий «альбом — трек» по коэффициенту Жаккара"""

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

        df = pd.read_csv(csv_path, usecols=[left_col, right_col, "popularity"]).dropna()
        df["name"] = (
            df[left_col].astype(str).str.strip() + " — " + df[right_col].astype(str).str.strip()
        )
        df = df.sort_values("popularity", ascending=False).drop_duplicates("name")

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

        for idx, name in enumerate(self.names):
            sh = self._shingles(name)
            self.shingles.append(sh)
            for s in sh:
                self.inverted[s].append(idx)
            sig = self._signature(sh)
            if sig is not None:
                for key in self._band_keys(sig):
                    self.buckets[key].append(idx)

    @staticmethod
    def _normalize(text: str) -> str:
        text = re.sub(r"[^\w\s]", " ", str(text).lower())
        return " ".join(text.split())

    def _shingles(self, text: str) -> frozenset[int]:
        t = self._normalize(text)
        if not t:
            return frozenset()
        if len(t) <= self.width:
            return frozenset({zlib.crc32(t.encode()) & 0x7FFFFFFF})
        return frozenset(
            zlib.crc32(t[i:i + self.width].encode()) & 0x7FFFFFFF
            for i in range(len(t) - self.width + 1)
        )

    def _signature(self, sh: frozenset[int]) -> np.ndarray | None:
        if not sh:
            return None
        x = np.fromiter(sh, dtype=np.int64)
        return ((np.outer(x, self.a) + self.b) % _PRIME).min(axis=0)

    def _band_keys(self, sig: np.ndarray):
        for band in range(self.bands):
            part = sig[band * self.rows:(band + 1) * self.rows].tolist()
            yield hash((band, *part))

    def get_all_names(self) -> list[str]:
        """Самые популярные названия — для подсказок в datalist."""
        return self.names[: self.max_options]

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        sh = self._shingles(query)
        if not sh:
            return []

        candidates: set[int] = set()
        sig = self._signature(sh)
        for key in self._band_keys(sig):
            candidates.update(self.buckets.get(key, ()))

        if len(candidates) < top_k:
            counts: dict[int, int] = defaultdict(int)
            for s in sh:
                for idx in self.inverted.get(s, ()):
                    counts[idx] += 1
            best = heapq.nlargest(top_k * 20, counts.items(), key=lambda kv: kv[1])
            candidates.update(idx for idx, _ in best)

        scored = []
        for idx in candidates:
            other = self.shingles[idx]
            inter = len(sh & other)
            if inter:
                jaccard = inter / len(sh | other)
                scored.append((jaccard, self.popularity[idx], idx))

        scored.sort(reverse=True)
        return [
            {"name": self.names[idx], "score": round(score, 3), "popularity": pop}
            for score, pop, idx in scored[:top_k]
        ]