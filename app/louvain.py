import numpy as np
import pandas as pd


class Data:
    def __init__(self, df: pd.DataFrame):
        self.df = df.drop_duplicates(["track_id"]).reset_index(drop=True)

    def information_about_track(self):
        """Информация о треке"""

        track_info = {}
        for _, row in self.df.iterrows():
            track_key = row["track_id"]
            track_info[track_key] = list(row.values)
        return track_info

    def info_characteristic(self):
        """Характеристики трека, выбранного для поиска"""

        danceability_characteristic = {}
        energy_characteristic = {}
        valence_characteristic = {}
        for _, row in self.df.iterrows():
            track_key = row["track_id"]
            danceability_characteristic[track_key] = row["danceability"]
            energy_characteristic[track_key] = row["energy"]
            valence_characteristic[track_key] = row["valence"]
        return danceability_characteristic, energy_characteristic, valence_characteristic

    def tracks_to_genre(self):
        tracks = {}
        for _, row in self.df.iterrows():
            genre = row["track_genre"]
            track_id = row["track_id"]
            if genre not in tracks:
                tracks[genre] = []
            tracks[genre].append(track_id)
        return tracks

    def normalize_characteristic(self):
        audio_characteristic = {}
        danceability_dict, energy_dict, valence_dict = self.info_characteristic()

        if not danceability_dict:
            return audio_characteristic

        min_danceability = min(danceability_dict.values())
        max_danceability = max(danceability_dict.values())
        min_energy = min(energy_dict.values())
        max_energy = max(energy_dict.values())
        min_valence = min(valence_dict.values())
        max_valence = max(valence_dict.values())

        # Защита от деления на ноль, если значения одинаковые
        div_d = (max_danceability - min_danceability) or 1.0
        div_e = (max_energy - min_energy) or 1.0
        div_v = (max_valence - min_valence) or 1.0

        for track_id in danceability_dict.keys():
            danceability = (danceability_dict[track_id] - min_danceability) / div_d
            energy = (energy_dict[track_id] - min_energy) / div_e
            valence = (valence_dict[track_id] - min_valence) / div_v
            audio_characteristic[track_id] = [danceability, energy, valence]

        return audio_characteristic


    def result_filter(self):

        characteristics = self.normalize_characteristic()
        keys = list(characteristics.keys())
        keys = keys[:3000]

        if not keys:
            return []

        matrix = np.array([characteristics[k] for k in keys], dtype=np.float32)

        # Считаем матрицу попарных евклидовых расстояний
        sq_norms = np.sum(matrix ** 2, axis=1, keepdims=True)
        dist_matrix = np.sqrt(np.maximum(sq_norms + sq_norms.T - 2 * np.dot(matrix, matrix.T), 0.0))

        weight_matrix = np.exp(-dist_matrix)

        threshold_value = 0.75
        indices = np.where((weight_matrix > threshold_value) & (np.triu(np.ones(weight_matrix.shape), k=1) > 0))

        result = []
        for i, j in zip(indices[0], indices[1]):
            result.append([keys[i], keys[j], float(weight_matrix[i, j])])

        return result


class Louvain:
    def __init__(self, data:Data):
        self.data = data
        self.graph = {}
        self.communities = {}
        self.track_all_info = self.data.information_about_track()

        self.final_partition = self.main_alg()

    def build_graph(self):
        graph_connections = self.data.result_filter()
        for a, b, weight in graph_connections:
            if a not in self.graph:
                self.graph[a] = {"neighbors": {}, "total_weight": 0.0}
            self.graph[a]["neighbors"][b] = weight
            self.graph[a]["total_weight"] += weight
            if b not in self.graph:
                self.graph[b] = {"neighbors": {}, "total_weight": 0.0}
            self.graph[b]["neighbors"][a] = weight
            self.graph[b]["total_weight"] += weight
        return graph_connections

    def graph_communities(self):
        self.communities = {track_id: track_id for track_id in self.graph.keys()}

    def optimize_communities(self):
        total_weight = sum(node_data["total_weight"] for node_data in self.graph.values())
        if total_weight == 0.0:
            return False

        M = total_weight / 2.0
        improved = False
        can_stop = False

        while not can_stop:
            can_stop = True
            for node in list(self.graph.keys()):
                current_com = self.communities.get(node, node)
                ki = self.graph[node]["total_weight"]

                neighbor_communities = set()
                for neighbor in self.graph[node]["neighbors"].keys():
                    if neighbor in self.communities:
                        neighbor_communities.add(self.communities[neighbor])

                best_com = current_com
                max_delta_q = 0.0

                for com in neighbor_communities:
                    if com == current_com:
                        continue

                    ki_in = sum(w for neighbor, w in self.graph[node]["neighbors"].items() if
                                self.communities.get(neighbor) == com)
                    sigma_tot = sum(self.graph[n]["total_weight"] for n, c in self.communities.items() if c == com)

                    delta_q = (ki_in / M) - (sigma_tot * ki) / (2 * (M ** 2))

                    if delta_q > max_delta_q:
                        max_delta_q = delta_q
                        best_com = com

                if best_com != current_com:
                    self.communities[node] = best_com
                    can_stop = False
                    improved = True
        return improved

    def rebuild_graph(self):
        new_graph = {}
        for node, node_data in self.graph.items():
            com_u = self.communities.get(node, node)
            if com_u not in new_graph:
                new_graph[com_u] = {"neighbors": {}, "total_weight": 0.0}

            for neighbor, weight in node_data["neighbors"].items():
                com_v = self.communities.get(neighbor, neighbor)
                if com_v not in new_graph[com_u]["neighbors"]:
                    new_graph[com_u]["neighbors"][com_v] = 0.0
                new_graph[com_u]["neighbors"][com_v] += weight
                new_graph[com_u]["total_weight"] += weight
        self.graph = new_graph

    def main_alg(self):
        self.build_graph()
        self.graph_communities()

        final_partition = {track: track for track in self.graph.keys()}
        iteration = 0
        while True:
            improved = self.optimize_communities()
            if not improved:
                break

            for track in final_partition.keys():
                current_alias = final_partition[track]
                final_partition[track] = self.communities.get(current_alias, current_alias)

            self.rebuild_graph()
            self.graph_communities()

            iteration += 1
            if iteration > 10:
                break

        return final_partition

    def get_similar_tracks(self, target_track_id):
        """Возвращает список похожих треков"""

        if target_track_id not in self.final_partition:
            return None

        target_community = self.final_partition[target_track_id]
        similar_tracks = []

        for track_id, com_id in self.final_partition.items():
            if com_id == target_community and track_id != target_track_id:
                track_info = self.track_all_info.get(track_id)
                if track_info:
                    similar_tracks.append(track_info)
                if len(similar_tracks) >= 5:
                    break

        return similar_tracks