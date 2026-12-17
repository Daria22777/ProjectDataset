from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import TEMPLATES_DIR
from app.structures.binary_search import get_spotify_bsearch

router = APIRouter(prefix="/binary-search", tags=["Binary Search"])
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

@router.get("/", response_class=HTMLResponse)
def binary_search_page(
    request: Request,
    genre: str = Query("rock"),
    tempo_prob: float = Query(0.90, ge=0.5, le=0.99),
    short_share: float = Query(0.20, ge=0.05, le=0.95),
    top_share: float = Query(0.05, ge=0.01, le=0.50),
):
    engine = get_spotify_bsearch()
    selected_genre = genre if genre in engine.genres else engine.genres[0]

    return templates.TemplateResponse(
        request=request,
        name="binary_search.html",
        context={
            "request": request,
            "genres": engine.genres,
            "genre": selected_genre,
            "tempo_prob": tempo_prob,
            "short_share": short_share,
            "top_share": top_share,
            "task1": engine.search_tempo_cap(selected_genre, tempo_prob),
            "task2": engine.search_short_duration(short_share),
            "task3": engine.search_top_popularity(selected_genre, top_share),
        },
    )
