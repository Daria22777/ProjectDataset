from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import TEMPLATES_DIR
from app.dependencies import load_df
from app.structures.heap import build_playlist_by_time

router = APIRouter(prefix="/playlist", tags=["Playlist"])
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Загружаем нужные колонки один раз при старте
df = load_df()
TRACKS_DATA = df[
    ["track_id", "artists", "track_name", "track_genre", "popularity", "duration_ms", "energy"]
].dropna().to_dict("records")

AVAILABLE_GENRES = sorted(df["track_genre"].dropna().unique().tolist())


@router.get("/", response_class=HTMLResponse)
async def get_playlist_page(
    request: Request,
    minutes: float = Query(45.0, ge=5.0, le=300.0, description="Длительность в минутах"),
    genre: str | None = Query(None, description="Жанр треков"),
    min_energy: float = Query(0.5, ge=0.0, le=1.0, description="Минимальная энергичность"),
):
    selected_genre = genre if genre in AVAILABLE_GENRES else None

    result = build_playlist_by_time(
        tracks=TRACKS_DATA,
        target_minutes=minutes,
        genre=selected_genre,
        min_energy=min_energy,
    )

    # Форматируем длительность каждого трека в мм:сс для удобного вывода в шаблоне
    for track in result["tracks"]:
        total_sec = int(track["duration_ms"] // 1000)
        track["duration_formatted"] = f"{total_sec // 60}:{total_sec % 60:02d}"

    return templates.TemplateResponse(
        request = request,
        name="playlist.html",
        context=
        {
            "request": request,
            "result": result,
            "genres": AVAILABLE_GENRES,
            "selected_genre": selected_genre or "",
            "minutes": minutes,
            "min_energy": min_energy,
        },
    )


@router.get("/api")
async def get_playlist_json(
    minutes: float = Query(45.0, ge=5.0, le=300.0),
    genre: str | None = Query(None),
    min_energy: float = Query(0.5, ge=0.0, le=1.0),
):
    """Дополнительный API-эндпоинт для получения чистого JSON"""
    return build_playlist_by_time(
        tracks=TRACKS_DATA,
        target_minutes=minutes,
        genre=genre or None,
        min_energy=min_energy,
    )