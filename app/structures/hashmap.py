import pandas as pd

from app.structures.utils import format_duration


class HashMap:
    """Хеш-таблица с цепочками и динамическим расширением."""

    def __init__(self, capacity: int = 16, load_factor: float = 0.75):
        self._buckets: list[list[tuple]] = [[] for _ in range(capacity)]
        self._size = 0
        self._load_factor = load_factor

    def _index(self, key) -> int:
        return hash(key) % len(self._buckets)

    def put(self, key, value) -> None:
        bucket = self._buckets[self._index(key)]
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self._size += 1
        if self._size > len(self._buckets) * self._load_factor:
            self._resize()

    def get(self, key, default=None):
        for k, v in self._buckets[self._index(key)]:
            if k == key:
                return v
        return default

    def setdefault(self, key, default):
        for k, v in self._buckets[self._index(key)]:
            if k == key:
                return v
        self.put(key, default)
        return default

    def __contains__(self, key) -> bool:
        return any(k == key for k, _ in self._buckets[self._index(key)])

    def __len__(self) -> int:
        return self._size

    def items(self):
        for bucket in self._buckets:
            yield from bucket

    def keys(self):
        for k, _ in self.items():
            yield k

    def _resize(self) -> None:
        old = list(self.items())
        self._buckets = [[] for _ in range(len(self._buckets) * 2)]
        self._size = 0
        for k, v in old:
            self.put(k, v)


def _norm(text) -> str:
    return " ".join(str(text).lower().split())


class SongDatabase:
    COLUMNS = [
        "track_id", "track_name", "artists", "album_name", "track_genre",
        "popularity", "duration_ms", "energy", "valence", "danceability", "tempo",
    ]

    def __init__(self, df: pd.DataFrame):
        data = df[self.COLUMNS].dropna(subset=["track_id", "track_name", "artists", "track_genre"])
        data = data.fillna({"album_name": ""})

        self.by_name = HashMap()
        self.by_genre = HashMap()
        self.by_artist = HashMap()
        seen_ids = HashMap()

        for rec in data.to_dict("records"):
            song = self._to_song(rec)
            self.by_genre.setdefault(_norm(song["track_genre"]), []).append(song)

            if song["track_id"] in seen_ids:
                continue
            seen_ids.put(song["track_id"], True)

            self.by_name.setdefault(_norm(song["track_name"]), []).append(song)
            for artist in str(song["artists"]).split(";"):
                if artist.strip():
                    self.by_artist.setdefault(_norm(artist), []).append(song)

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
        return list(self.by_name.get(_norm(track), []))

    def most_popular_track_in_genre(self, genre: str, top_n: int = 10) -> list[dict]:
        return list(self.by_genre.get(_norm(genre), [])[:top_n])

    def artists_tracks(self, artist: str) -> list[dict] | None:
        songs = self.by_artist.get(_norm(artist))
        return list(songs) if songs is not None else None