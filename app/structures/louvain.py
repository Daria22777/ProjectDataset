import random
from collections import defaultdict

import numpy as np
import pandas as pd

FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "loudness",
    "tempo",
]


def _one_level(adj: dict[int, dict[int, float]], rng: random.Random, max_passes: int):
    degree = {
        u: sum(w for v, w in nbrs.items() if v != u) + 2 * nbrs.get(u, 0.0)
        for u, nbrs in adj.items()
    }
    m2 = sum(degree.values())  # 2m
    comm = {u: u for u in adj}
    if m2 == 0:
        return comm, False

    tot = dict(degree)
    nodes = list(adj)
    moved_any = False

    for _ in range(max_passes):
        rng.shuffle(nodes)
        moved = False
        for u in nodes:
            cu = comm[u]
            ku = degree[u]

            links: dict[int, float] = defaultdict(float)
            for v, w in adj[u].items():
                if v != u:
                    links[comm[v]] += w

            tot[cu] -= ku
            best_c = cu
            best_gain = links.get(cu, 0.0) - tot[cu] * ku / m2
            for c, w in links.items():
                gain = w - tot[c] * ku / m2
                if gain > best_gain + 1e-12:
                    best_c, best_gain = c, gain
            tot[best_c] += ku

            if best_c != cu:
                comm[u] = best_c
                moved = True
                moved_any = True
        if not moved:
            break

    return comm, moved_any


def _aggregate(adj: dict[int, dict[int, float]], comm: dict[int, int]):
    new: dict[int, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for u, nbrs in adj.items():
        cu = comm[u]
        _ = new[cu]
        for v, w in nbrs.items():
            cv = comm[v]
            if u == v:
                new[cu][cu] += w
            elif cu == cv:
                new[cu][cu] += w / 2
            else:
                new[cu][cv] += w
    return {c: dict(nbrs) for c, nbrs in new.items()}


def louvain_communities(
    adj: dict[int, dict[int, float]], seed: int = 42, max_passes: int = 20
) -> dict[int, int]:
    """Возвращает {узел: номер сообщества}."""
    rng = random.Random(seed)
    partition = {node: node for node in adj}
    current = adj

    while True:
        comm, moved = _one_level(current, rng, max_passes)
        if not moved:
            break
        labels = {c: i for i, c in enumerate(sorted(set(comm.values())))}
        comm = {node: labels[c] for node, c in comm.items()}
        partition = {orig: comm[c] for orig, c in partition.items()}
        if len(labels) == len(current):
            break
        current = _aggregate(current, comm)

    return partition


class LouvainRecommender:
    """Граф: k ближайших соседей по аудио-признакам внутри жанра."""

    def __init__(self, df: pd.DataFrame, max_tracks: int = 20000, k: int = 8, seed: int = 42):
        cols = ["track_id", "track_name", "artists", "album_name", "track_genre", "popularity"] + FEATURES
        data = (
            df[cols]
            .dropna(subset=["track_id", "track_genre"] + FEATURES)
            .drop_duplicates("track_id")
            .sort_values("popularity", ascending=False)
            .head(max_tracks)
            .reset_index(drop=True)
        )
        data["album_name"] = data["album_name"].fillna("")
        data["track_name"] = data["track_name"].fillna("")
        data["artists"] = data["artists"].fillna("")

        x = data[FEATURES].to_numpy(dtype=float)
        std = x.std(axis=0)
        std[std == 0] = 1.0
        self.features = (x - x.mean(axis=0)) / std
        self.data = data
        self.index = {str(tid): i for i, tid in enumerate(data["track_id"])}

        adj = self._build_knn_graph(data["track_genre"].astype(str).to_numpy(), k)
        self.partition = louvain_communities(adj, seed=seed)

        self.members: dict[int, list[int]] = defaultdict(list)
        for node, c in self.partition.items():
            self.members[c].append(node)

    def _build_knn_graph(self, genres: np.ndarray, k: int) -> dict[int, dict[int, float]]:
        adj: dict[int, dict[int, float]] = {i: {} for i in range(len(self.data))}
        for genre in np.unique(genres):
            idx = np.where(genres == genre)[0]
            if len(idx) < 2:
                continue
            x = self.features[idx]
            sq = (x ** 2).sum(axis=1)
            d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0.0)
            np.fill_diagonal(d2, np.inf)
            kk = min(k, len(idx) - 1)
            nearest = np.argpartition(d2, kk - 1, axis=1)[:, :kk]

            for row, i in enumerate(idx):
                i = int(i)
                for col in nearest[row]:
                    j = int(idx[col])
                    w = 1.0 / (1.0 + float(np.sqrt(d2[row, col])))
                    if w > adj[i].get(j, 0.0):
                        adj[i][j] = w
                        adj[j][i] = w
        return adj

    def communities_count(self) -> int:
        return len(self.members)

    def get_similar_tracks(self, track_id: str, limit: int = 20) -> list[dict] | None:
        i = self.index.get(track_id)
        if i is None:
            return None

        community = self.partition[i]
        members = [j for j in self.members[community] if j != i]
        if not members:
            return []

        m = np.array(members)
        dists = np.linalg.norm(self.features[m] - self.features[i], axis=1)
        order = np.argsort(dists)[:limit]

        result = []
        for pos in order:
            row = self.data.iloc[int(m[pos])]
            result.append(
                {
                    "track_id": row["track_id"],
                    "track_name": row["track_name"],
                    "artists": row["artists"],
                    "album_name": row["album_name"],
                    "track_genre": row["track_genre"],
                    "popularity": int(row["popularity"]),
                    "similarity": round(1.0 / (1.0 + float(dists[pos])), 3),
                    "community": community,
                    "community_size": len(members) + 1,
                }
            )
        return result