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
    degree: dict[int, float] = {}
    for u, nbrs in adj.items():
        neighbors_weight = 0.0
        for v, w in nbrs.items():
            if v != u:
                neighbors_weight += w
        self_loop = nbrs.get(u, 0.0)
        degree[u] = neighbors_weight + 2 * self_loop

    m2 = sum(degree.values())  # 2m

    comm: dict[int, int] = {}
    for u in adj:
        comm[u] = u

    if m2 == 0:
        return comm, False

    tot = dict(degree)
    nodes = list(adj.keys())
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
                    neighbor_comm = comm[v]
                    links[neighbor_comm] += w

            tot[cu] -= ku
            best_c = cu
            best_gain = links.get(cu, 0.0) - (tot[cu] * ku) / m2

            for c, w in links.items():
                gain = w - (tot[c] * ku) / m2
                if gain > best_gain + 1e-12:
                    best_c = c
                    best_gain = gain

            tot[best_c] += ku

            if best_c != cu:
                comm[u] = best_c
                moved = True
                moved_any = True

        if not moved:
            break

    return comm, moved_any


def _aggregate(adj: dict[int, dict[int, float]], comm: dict[int, int]) -> dict[int, dict[int, float]]:
    new_adj: dict[int, dict[int, float]] = {}
    for c in set(comm.values()):
        new_adj[c] = defaultdict(float)

    for u, nbrs in adj.items():
        cu = comm[u]
        for v, w in nbrs.items():
            cv = comm[v]
            if u == v:
                new_adj[cu][cu] += w
            elif cu == cv:
                new_adj[cu][cu] += w / 2
            else:
                new_adj[cu][cv] += w

    result: dict[int, dict[int, float]] = {}
    for c, nbrs in new_adj.items():
        result[c] = dict(nbrs)
    return result


def louvain_communities(
    adj: dict[int, dict[int, float]], seed: int = 42, max_passes: int = 20
) -> dict[int, int]:
    """Возвращает {узел: номер сообщества}."""
    rng = random.Random(seed)

    partition: dict[int, int] = {}
    for node in adj:
        partition[node] = node

    current = adj

    while True:
        comm, moved = _one_level(current, rng, max_passes)
        if not moved:
            break

        unique_comms = sorted(set(comm.values()))
        labels: dict[int, int] = {}
        for i, c in enumerate(unique_comms):
            labels[c] = i

        relabeled_comm: dict[int, int] = {}
        for node, c in comm.items():
            relabeled_comm[node] = labels[c]
        comm = relabeled_comm

        new_partition: dict[int, int] = {}
        for orig, c in partition.items():
            new_partition[orig] = comm[c]
        partition = new_partition

        if len(labels) == len(current):
            break

        current = _aggregate(current, comm)

    return partition


class LouvainRecommender:
    """Граф: k ближайших соседей по аудио-признакам внутри жанра."""

    def __init__(self, df: pd.DataFrame, max_tracks: int = 20000, k: int = 8, seed: int = 42):
        cols = ["track_id", "track_name", "artists", "album_name", "track_genre", "popularity"] + FEATURES
        required_cols = ["track_id", "track_genre"] + FEATURES

        data = df[cols].dropna(subset=required_cols)
        data = data.drop_duplicates("track_id")
        data = data.sort_values("popularity", ascending=False)
        data = data.head(max_tracks).reset_index(drop=True)

        data["album_name"] = data["album_name"].fillna("")
        data["track_name"] = data["track_name"].fillna("")
        data["artists"] = data["artists"].fillna("")

        x = data[FEATURES].to_numpy(dtype=float)
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std == 0] = 1.0

        self.features = (x - mean) / std
        self.data = data

        self.index: dict[str, int] = {}
        for i, tid in enumerate(data["track_id"]):
            self.index[str(tid)] = i

        genres_array = data["track_genre"].astype(str).to_numpy()
        adj = self._build_knn_graph(genres_array, k)
        self.partition = louvain_communities(adj, seed=seed)

        self.members: dict[int, list[int]] = defaultdict(list)
        for node, c in self.partition.items():
            self.members[c].append(node)

    def _build_knn_graph(self, genres: np.ndarray, k: int) -> dict[int, dict[int, float]]:
        adj: dict[int, dict[int, float]] = {}
        for i in range(len(self.data)):
            adj[i] = {}

        unique_genres = np.unique(genres)
        for genre in unique_genres:
            idx = np.where(genres == genre)[0]
            if len(idx) < 2:
                continue

            x = self.features[idx]
            sq = (x ** 2).sum(axis=1)
            dist_sq = sq[:, None] + sq[None, :] - 2 * (x @ x.T)
            d2 = np.maximum(dist_sq, 0.0)
            np.fill_diagonal(d2, np.inf)

            kk = min(k, len(idx) - 1)
            nearest = np.argpartition(d2, kk - 1, axis=1)[:, :kk]

            for row, raw_i in enumerate(idx):
                i = int(raw_i)
                for col in nearest[row]:
                    j = int(idx[col])
                    distance = float(np.sqrt(d2[row, col]))
                    weight = 1.0 / (1.0 + distance)

                    if weight > adj[i].get(j, 0.0):
                        adj[i][j] = weight
                        adj[j][i] = weight

        return adj

    def communities_count(self) -> int:
        return len(self.members)

    def get_similar_tracks(self, track_id: str, limit: int = 20) -> list[dict] | None:
        i = self.index.get(track_id)
        if i is None:
            return None

        community = self.partition[i]
        all_members = self.members[community]

        members = []
        for j in all_members:
            if j != i:
                members.append(j)

        if not members:
            return []

        m = np.array(members)
        diff = self.features[m] - self.features[i]
        dists = np.linalg.norm(diff, axis=1)
        order = np.argsort(dists)[:limit]

        result = []
        community_size = len(all_members)

        for pos in order:
            member_idx = int(m[pos])
            row = self.data.iloc[member_idx]
            distance = float(dists[pos])
            similarity = round(1.0 / (1.0 + distance), 3)

            item = {
                "track_id": row["track_id"],
                "track_name": row["track_name"],
                "artists": row["artists"],
                "album_name": row["album_name"],
                "track_genre": row["track_genre"],
                "popularity": int(row["popularity"]),
                "similarity": similarity,
                "community": community,
                "community_size": community_size,
            }
            result.append(item)

        return result
