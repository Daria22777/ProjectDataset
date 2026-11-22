import numpy as np
import pandas as pd

class SegmentTree:
    def __init__(self, a: list[float|int]):
        if not a:
            raise ValueError("SegmentTree: пустой массив")

        self.arr = a
        self.n = len(self.arr)
        self.tree = [0] * (4 * self.n)
        self._build(1, 0, self.n - 1)

    def _build(self, v, tl, tr):

        if tl == tr:
            self.tree[v] = self.arr[tr]
        else:
            tm = (tr + tl) // 2
            self._build(2 * v, tl, tm)
            self._build(2 * v + 1, tm + 1, tr)
            self.tree[v] = self.tree[2 * v] + self.tree[2 * v + 1]

    def query(self, l, r):
        if not (0 <= l <= r < self.n):
            raise ValueError("Ошибка. Границы определены не правильно.")
        else:
            return self._query(1, 0, self.n - 1, l, r)

    def _query(self, v, tl, tr, l, r):
        if r < tl or l > tr:
            return 0
        elif l <= tl and r >= tr:
            return self.tree[v]
        else:
            tm = (tl + tr) // 2
            left = self._query(2 * v, tl, tm, l, r)
            right = self._query(2 * v + 1, tm + 1, tr, l, r)
            return left + right

    def update(self, pos, value):
        if 0 <= pos <= self.n - 1:
            self._update(1, 0, self.n - 1, pos, value)
        else:
            raise ValueError("Ошибка. Границы определены не правильно.")

    def _update(self, v, tl, tr, pos, value):
        if tl == tr:
            self.tree[v] = value
            return
        else:
            tm = (tl + tr) // 2
            if pos <= tm:
                self._update(2 * v, tl, tm, pos, value)
            else:
                self._update(2 * v + 1, tm + 1, tr, pos, value)
            self.tree[v] = self.tree[2 * v] + self.tree[2 * v + 1]

class SegmentTreeIndex:

    def __init__(self, df: pd.DataFrame):

        columns = {"track_id", "acousticness", "valence"}
        check = columns - set(df.columns)
        if check:
            raise ValueError(f"В df нет колонок: {check}")
        if df["track_id"].duplicated().any():
            raise ValueError("track_id должен быть уникальным")

        self.df = df.sort_values("acousticness").reset_index(drop = True)
        self.id = {track:num for num, track in enumerate(self.df["track_id"])}

        self._acousticness= self.df["acousticness"].to_numpy()
        self.valence_sum = SegmentTree(self.df["valence"].to_list())

    def _get_indexes(self, min_diap,max_diap):
        if min_diap > max_diap:
            return None
        left = int(np.searchsorted(self._acousticness,min_diap, side="left"))
        right = int(np.searchsorted(self._acousticness,max_diap, side="right"))- 1
        if left <= right:
            return (left,right)
        else:
            return None

    def avg_valence(self,left,right):
        indexes = self._get_indexes(left,right)
        if indexes is None:
            return None
        l,r = indexes
        return float(self.valence_sum.query(l, r)) / (r - l + 1)


    def update_valence(self, id_track,new_value):
        pos = self.id.get(id_track)
        if pos is None:
            return False
        self.valence_sum.update(pos, new_value)
        self.df.at[pos, "valence"] = new_value
        return True
