from bisect import bisect_left, bisect_right

import pandas as pd


class ValenceSegmentTree:

    def __init__(self, df: pd.DataFrame):
        data = (
            df[["track_id", "acousticness", "valence"]]
            .dropna()
            .drop_duplicates("track_id")
            .sort_values("acousticness", kind="mergesort")
        )
        self.keys: list[float] = data["acousticness"].astype(float).tolist()
        self.ids: list[str] = data["track_id"].astype(str).tolist()
        values = data["valence"].astype(float).tolist()

        self.n = len(values)
        self.tree = [0.0] * (2 * self.n)
        for i, v in enumerate(values):
            self.tree[self.n + i] = v
        for i in range(self.n - 1, 0, -1):
            self.tree[i] = self.tree[2 * i] + self.tree[2 * i + 1]

        self.position = {tid: i for i, tid in enumerate(self.ids)}

    def _range_sum(self, left: int, right: int) -> float:
        """Сумма на полуинтервале [left, right)."""
        result = 0.0
        left += self.n
        right += self.n
        while left < right:
            if left & 1:
                result += self.tree[left]
                left += 1
            if right & 1:
                right -= 1
                result += self.tree[right]
            left >>= 1
            right >>= 1
        return result

    def avg_valence(self, min_acousticness: float, max_acousticness: float) -> float | None:
        left = bisect_left(self.keys, min_acousticness)
        right = bisect_right(self.keys, max_acousticness)
        if left >= right:
            return None
        return self._range_sum(left, right) / (right - left)

    def update_valence(self, track_id: str, new_value: float) -> bool:
        idx = self.position.get(track_id.strip())
        if idx is None:
            return False
        i = idx + self.n
        self.tree[i] = float(new_value)
        i >>= 1
        while i >= 1:
            self.tree[i] = self.tree[2 * i] + self.tree[2 * i + 1]
            i >>= 1
        return True