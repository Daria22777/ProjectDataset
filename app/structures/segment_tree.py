import numpy as np
import pandas as pd


class SegmentTree:
    def __init__(self, a: list[float | int]):
        if not a:
            raise ValueError("SegmentTree: пустой массив")

        self.arr = a
        self.n = len(self.arr)
        self.tree = [0.0] * (4 * self.n)
        self._build(1, 0, self.n - 1)

    def _build(self, v: int, tl: int, tr: int) -> None:
        if tl == tr:
            self.tree[v] = self.arr[tr]
        else:
            tm = (tl + tr) // 2
            self._build(2 * v, tl, tm)
            self._build(2 * v + 1, tm + 1, tr)
            self.tree[v] = self.tree[2 * v] + self.tree[2 * v + 1]

    def query(self, l: int, r: int) -> float:
        if not (0 <= l <= r < self.n):
            raise ValueError("Ошибка. Границы определены неправильно.")
        return self._query(1, 0, self.n - 1, l, r)

    def _query(self, v: int, tl: int, tr: int, l: int, r: int) -> float:
        if r < tl or l > tr:
            return 0.0
        if l <= tl and r >= tr:
            return self.tree[v]

        tm = (tl + tr) // 2
        left_sum = self._query(2 * v, tl, tm, l, r)
        right_sum = self._query(2 * v + 1, tm + 1, tr, l, r)
        return left_sum + right_sum

    def update(self, pos: int, value: float) -> None:
        if not (0 <= pos <= self.n - 1):
            raise ValueError("Ошибка. Границы определены неправильно.")
        self._update(1, 0, self.n - 1, pos, value)

    def _update(self, v: int, tl: int, tr: int, pos: int, value: float) -> None:
        if tl == tr:
            self.tree[v] = value
            return

        tm = (tl + tr) // 2
        if pos <= tm:
            self._update(2 * v, tl, tm, pos, value)
        else:
            self._update(2 * v + 1, tm + 1, tr, pos, value)
        self.tree[v] = self.tree[2 * v] + self.tree[2 * v + 1]


class ValenceSegmentTree:
    def __init__(self, df: pd.DataFrame):
        columns = {"track_id", "acousticness", "valence"}
        missing = columns - set(df.columns)
        if missing:
            raise ValueError(f"В df нет колонок: {missing}")

        clean_df = df[["track_id", "acousticness", "valence"]].dropna()
        clean_df = clean_df.drop_duplicates("track_id")
        self.df = clean_df.sort_values("acousticness").reset_index(drop=True)

        self.id: dict[str, int] = {}
        for num, track in enumerate(self.df["track_id"]):
            self.id[str(track)] = num

        self._acousticness = self.df["acousticness"].to_numpy()
        valence_list = self.df["valence"].astype(float).tolist()
        self.valence_sum = SegmentTree(valence_list)

    def _get_indexes(self, min_diap: float, max_diap: float) -> tuple[int, int] | None:
        if min_diap > max_diap:
            return None

        left = int(np.searchsorted(self._acousticness, min_diap, side="left"))
        right = int(np.searchsorted(self._acousticness, max_diap, side="right")) - 1

        if left <= right:
            return (left, right)
        return None

    def avg_valence(self, left: float, right: float) -> float | None:
        indexes = self._get_indexes(left, right)
        if indexes is None:
            return None

        l, r = indexes
        total = float(self.valence_sum.query(l, r))
        count = r - l + 1
        return total / count

    def update_valence(self, id_track: str, new_value: float) -> bool:
        clean_id = str(id_track).strip()
        pos = self.id.get(clean_id)
        if pos is None:
            return False

        val = float(new_value)
        self.valence_sum.update(pos, val)
        self.df.at[pos, "valence"] = val
        return True
