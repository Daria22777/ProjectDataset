from app.structures.utils import format_duration


class MaxHeap:
    """Бинарная max-куча из пар (priority, item). Сравнивается только priority."""

    def __init__(self, entries=None):
        self._data = list(entries) if entries is not None else []
        for i in range(len(self._data) // 2 - 1, -1, -1):
            self._sift_down(i)

    def __len__(self) -> int:
        return len(self._data)

    def __bool__(self) -> bool:
        return bool(self._data)

    def push(self, priority, item) -> None:
        self._data.append((priority, item))
        self._sift_up(len(self._data) - 1)

    def peek(self):
        if not self._data:
            raise IndexError("peek from empty heap")
        return self._data[0]

    def pop(self):
        if not self._data:
            raise IndexError("pop from empty heap")
        last = self._data.pop()
        if not self._data:
            return last
        top = self._data[0]
        self._data[0] = last
        self._sift_down(0)
        return top

    def _sift_up(self, i: int) -> None:
        data = self._data
        while i > 0:
            parent = (i - 1) // 2
            if data[i][0] > data[parent][0]:
                data[i], data[parent] = data[parent], data[i]
                i = parent
            else:
                break

    def _sift_down(self, i: int) -> None:
        data = self._data
        n = len(data)
        while True:
            left = 2 * i + 1
            right = left + 1
            largest = i
            if left < n and data[left][0] > data[largest][0]:
                largest = left
            if right < n and data[right][0] > data[largest][0]:
                largest = right
            if largest == i:
                return
            data[i], data[largest] = data[largest], data[i]
            i = largest


def build_playlist_by_time(
    tracks: list[dict],
    target_minutes: float,
    genre: str | None = None,
    min_energy: float = 0.0,
) -> dict:
    """
    Жадно набирает плейлист заданной длительности:
    из max-кучи по (popularity, energy) берутся самые популярные треки,
    которые ещё помещаются в оставшееся время.
    """
    target_ms = int(target_minutes * 60_000)

    candidates = [
        t for t in tracks
        if (genre is None or t["track_genre"] == genre)
        and float(t["energy"]) >= min_energy
        and int(t["duration_ms"]) > 0
    ]

    heap = MaxHeap(((int(t["popularity"]), float(t["energy"])), t) for t in candidates)

    selected: list[dict] = []
    seen_ids: set[str] = set()
    seen_names: set[tuple[str, str]] = set()
    total_ms = 0

    while heap and total_ms < target_ms:
        _, track = heap.pop()
        name_key = (str(track["track_name"]).lower(), str(track["artists"]).lower())
        if track["track_id"] in seen_ids or name_key in seen_names:
            continue

        duration = int(track["duration_ms"])
        if total_ms + duration <= target_ms:
            selected.append(dict(track))
            total_ms += duration
            seen_ids.add(track["track_id"])
            seen_names.add(name_key)

        if target_ms - total_ms < 60_000:
            break

    return {
        "tracks": selected,
        "count": len(selected),
        "candidates": len(candidates),
        "total_ms": total_ms,
        "total_formatted": format_duration(total_ms),
        "target_minutes": target_minutes,
        "fill_percent": round(total_ms / target_ms * 100, 1) if target_ms else 0.0,
        "avg_popularity": (
            round(sum(int(t["popularity"]) for t in selected) / len(selected), 1) if selected else 0.0
        ),
    }