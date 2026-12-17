import pandas as pd

from app.structures.utils import format_duration


class MyHashMap:
    """Хеш-таблица с цепочками и динамическим расширением."""

    MAX_LOAD_FACTOR = 0.75

    def __init__(self, capacity: int = 16):
        self.capacity = capacity
        self.buckets: list[list[tuple]] = []
        for _ in range(self.capacity):
            self.buckets.append([])
        self.size = 0

    def _index(self, key) -> int:
        """Вернуть номер bucket для key."""
        return hash(key) % self.capacity

    def load_factor(self) -> float:
        """Вернуть текущий коэффициент заполнения."""
        return self.size / self.capacity

    def _resize(self) -> None:
        self.capacity *= 2

    def _rehash(self) -> None:
        self._resize()
        old_table = self.buckets
        self.buckets = []
        for _ in range(self.capacity):
            self.buckets.append([])
        self.size = 0

        for bucket in old_table:
            for key, value in bucket:
                idx = self._index(key)
                self.buckets[idx].append((key, value))
                self.size += 1

    def put(self, new_key, new_value) -> None:
        bucket_idx = self._index(new_key)
        bucket = self.buckets[bucket_idx]

        for i in range(len(bucket)):
            k, _ = bucket[i]
            if k == new_key:
                bucket[i] = (new_key, new_value)
                return

        if self.load_factor() >= MyHashMap.MAX_LOAD_FACTOR:
            self._rehash()
            bucket_idx = self._index(new_key)
            bucket = self.buckets[bucket_idx]

        bucket.append((new_key, new_value))
        self.size += 1

    def get(self, key, default=None):
        hash_key = self._index(key)
        bucket = self.buckets[hash_key]

        for key_bucket, value in bucket:
            if key == key_bucket:
                return value
        return default

    def setdefault(self, key, default):
        hash_key = self._index(key)
        bucket = self.buckets[hash_key]

        for key_bucket, value in bucket:
            if key == key_bucket:
                return value

        self.put(key, default)
        return default

    def contains(self, key) -> bool:
        hash_key = self._index(key)
        bucket = self.buckets[hash_key]

        for key_b, _ in bucket:
            if key == key_b:
                return True
        return False

    def __contains__(self, key) -> bool:
        return self.contains(key)

    def remove(self, key) -> bool:
        hash_key = self._index(key)
        bucket = self.buckets[hash_key]

        for i in range(len(bucket)):
            key_b, _ = bucket[i]
            if key == key_b:
                bucket.pop(i)
                self.size -= 1
                return True
        return False

    def items(self) -> list[tuple]:
        result = []
        for bucket in self.buckets:
            for pair in bucket:
                result.append(pair)
        return result

    def keys(self) -> list:
        result = []
        for bucket in self.buckets:
            for key_b, _ in bucket:
                result.append(key_b)
        return result

    def __len__(self) -> int:
        return self.size


# Псевдоним для совместимости с импортами в проекте
HashMap = MyHashMap


def _norm(text) -> str:
    words = str(text).lower().split()
    return " ".join(words)


class SongDatabase:
    COLUMNS = [
        "track_id", "track_name", "artists", "album_name", "track_genre",
        "popularity", "duration_ms", "energy", "valence", "danceability", "tempo",
    ]

    def __init__(self, df: pd.DataFrame):
        data = df[self.COLUMNS].dropna(subset=["track_id", "track_name", "artists", "track_genre"])
        data = data.fillna({"album_name": ""})

        self.by_id = MyHashMap()
        self.by_name = MyHashMap()
        self.by_genre = MyHashMap()
        self.by_artist = MyHashMap()

        records = data.to_dict("records")
        for rec in records:
            song = self._to_song(rec)
            track_id = song["track_id"]

            genre_key = _norm(song["track_genre"])
            genre_list = self.by_genre.setdefault(genre_key, [])
            genre_list.append(song)

            if self.by_id.contains(track_id):
                continue
            self.by_id.put(track_id, song)

            name_key = _norm(song["track_name"])
            name_list = self.by_name.setdefault(name_key, [])
            name_list.append(song)

            raw_artists = str(song["artists"]).split(";")
            for artist in raw_artists:
                clean_artist = artist.strip()
                if clean_artist:
                    artist_key = _norm(clean_artist)
                    artist_list = self.by_artist.setdefault(artist_key, [])
                    artist_list.append(song)

        for table in (self.by_name, self.by_genre, self.by_artist):
            for _, songs in table.items():
                songs.sort(key=lambda s: s["popularity"], reverse=True)

    @staticmethod
    def _to_song(rec: dict) -> dict:
        return {
            "track_id": str(rec["track_id"]),
            "track_name": rec["track_name"],
            "artists": str(rec["artists"]).replace(";", ", "),
            "album_name": rec["album_name"],
            "track_genre": rec["track_genre"],
            "popularity": int(rec["popularity"]),
            "duration": format_duration(rec["duration_ms"]),
            "energy": round(float(rec["energy"]), 3),
            "valence": round(float(rec["valence"]), 3),
            "danceability": round(float(rec["danceability"]), 3),
            "tempo": round(float(rec["tempo"]), 1),
        }

    def search_info_about_song(self, track: str) -> list[dict]:
        raw_query = track.strip()
        by_track_id = self.by_id.get(raw_query)
        if by_track_id is not None:
            return [by_track_id]

        key = _norm(track)
        songs = self.by_name.get(key)
        if songs is None:
            return []
        return list(songs)

    def most_popular_track_in_genre(self, genre: str, top_n: int = 10) -> list[dict]:
        key = _norm(genre)
        songs = self.by_genre.get(key)
        if songs is None:
            return []
        return list(songs[:top_n])

    def artists_tracks(self, artist: str) -> list[dict] | None:
        key = _norm(artist)
        songs = self.by_artist.get(key)
        if songs is None:
            return None
        return list(songs)
