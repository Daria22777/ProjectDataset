from pathlib import Path
import pandas as pd
import pickle

class MyHashMap:

    MAX_LOAD_FACTOR = 0.75

    def __init__(self, capacity=8):
        self.capacity = capacity
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0

    def put(self, new_key, new_value):

        bucket = self._index(new_key)
        keys_in_buckets = [pair[0] for pair in self.buckets[bucket]]

        if new_key in keys_in_buckets:
            idx = keys_in_buckets.index(new_key)
            self.buckets[bucket][idx] = (new_key, new_value)
        else:
            if self.load_factor() >= MyHashMap.MAX_LOAD_FACTOR:
                self._rehash()
                bucket = self._index(new_key)
            self.buckets[bucket].append((new_key, new_value))
            self.size += 1
    # bucket_idx = self._index(new_key)
    # bucket = self.buckets[bucket_idx]
    #
    # for i, (k, _) in enumerate(bucket):
    #     if k == new_key:
    #         bucket[i] = (new_key, new_value)
    #         return
    #
    # if self.load_factor() >= MyHashMap.MAX_LOAD_FACTOR:
    #     self._rehash()
    #     bucket = self.buckets[self._index(new_key)]
    #
    # bucket.append((new_key, new_value))
    # self.size += 1

    def _index(self, key):
        """Вернуть номер bucket для key"""

        bucket = hash(key) % self.capacity

        return bucket

    def load_factor(self):
        """Вернуть текущий коэффициент заполнения"""

        load = self.size / self.capacity

        return load

    def _resize(self):
        self.capacity *= 2

    def _rehash(self):
        self._resize()
        old_table = self.buckets
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0

        for bucket in old_table:
            for key, value in bucket:
                idx = self._index(key)
                self.buckets[idx].append((key, value))
                self.size += 1

    def get(self, key):

        hash_key = self._index(key)
        bucket = self.buckets[hash_key]

        for key_bucket, value in bucket:
            if key == key_bucket:
                return value

        return None

    def contains(self, key):
        # требует проверить, существует ли данный ключ в хеш-мапе,
        # и вернуть логическое значение: True (если ключ есть) или False (если ключа нет).
        hash_key = self._index(key)
        bucket = self.buckets[hash_key]
        for key_b, value_b in bucket:
            if key == key_b:
                return True
        return False

    def remove(self, key):
        # вернуть True, если удалили
        # вернуть False, если ключа не было
        # уменьшать capacity после удаления сегодня НЕ нужно

        hash_key = self._index(key)
        keys_bucket = [pair[0] for pair in self.buckets[hash_key]]
        if key in keys_bucket:
            idx = keys_bucket.index(key)
            self.buckets[hash_key].pop(idx)
            self.size -= 1
            return True
        else:
            return False

    def __len__(self):
        return self.size



class DataSetHashMap:

    def __init__(self, df: pd.DataFrame):
        if isinstance(df, str):
            df = pd.read_csv(df)

        self.df = df
        columns = df.columns.tolist()
        self.popularity_idx = columns.index("popularity")

        self.id_track = MyHashMap(capacity=1_048_576)
        self.name_track = MyHashMap(capacity=1_048_576)
        self.genres_popularity = MyHashMap(capacity=256)
        self.artists_songs = MyHashMap(capacity=262_144)

        ids = df["track_id"].to_numpy()
        names = df["track_name"].to_numpy()
        genres = df["track_genre"].to_numpy()
        artists = df["artists"].to_numpy()
        name_ok = df["track_name"].notna().to_numpy()
        artist_ok = df["artists"].notna().to_numpy()
        genre_ok = df["track_genre"].notna().to_numpy()

        for i, row_values in enumerate(df.values):
            full_row = tuple(row_values)
            track_id = ids[i]

            self.id_track.put(track_id, full_row)

            if name_ok[i]:
                existing = self.name_track.get(names[i])
                if existing is None:
                    self.name_track.put(names[i], [track_id])
                else:
                    existing.append(track_id)

            if artist_ok[i]:
                for a in str(artists[i]).split(";"):
                    a = a.strip()
                    if not a:
                        continue
                    existing = self.artists_songs.get(a)
                    if existing is None:
                        self.artists_songs.put(a, [track_id])
                    else:
                        existing.append(track_id)

            if genre_ok[i]:
                existing = self.genres_popularity.get(genres[i])
                if existing is None:
                    self.genres_popularity.put(genres[i], [full_row])
                else:
                    existing.append(full_row)

    def search_info_about_song(self, track):
        track_info = self.id_track.get(track)
        if track_info is not None:
            return [track_info]

        track_ids = self.name_track.get(track)
        if track_ids is None:
            return []

        results = [self.id_track.get(tid) for tid in track_ids]
        return [r for r in results if r is not None]

    def most_popular_track_in_genre(self, genre) -> list:
        all_tracks: list | None = self.genres_popularity.get(genre)
        if all_tracks is None:
            return []

        sorted_tracks = sorted(
            all_tracks, key=lambda x: x[self.popularity_idx], reverse=True
        )
        return sorted_tracks[:5]

    def artists_tracks(self, artist):
        tracks = self.artists_songs.get(artist)
        if tracks is None:
            return []

        seen_ids = set()
        results = []
        for tid in tracks:
            if tid not in seen_ids:
                seen_ids.add(tid)
                info = self.id_track.get(tid)
                if info is not None:
                    results.append(info)
        return results


