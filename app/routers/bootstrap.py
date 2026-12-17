from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import CSV_PATH, TEMPLATES_DIR
from app.structures.bootstrap import get_cached_genre_stats

router = APIRouter(prefix="/bootstrap", tags=["Bootstrap"])
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@router.get("/", response_class=HTMLResponse)
def bootstrap_page(request: Request):
    stats = get_cached_genre_stats(str(CSV_PATH))
    max_y = max(stats["y_values"]) if stats["y_values"] else 1

    histogram = [
        {
            "label": x,
            "count": y,
            "height_pct": round((y / max_y) * 100, 1),
        }
        for x, y in zip(stats["x_values"], stats["y_values"])
    ]

    genre_buckets = [
        {"label": "1 жанр", "percent": stats["percents"][0]},
        {"label": "2 жанра", "percent": stats["percents"][1]},
        {"label": "3 жанра", "percent": stats["percents"][2]},
        {"label": "4 жанра", "percent": stats["percents"][3]},
        {"label": "5+ жанров", "percent": stats["percents"][4]},
    ]

    return templates.TemplateResponse(
        request=request,
        name="bootstrap.html",
        context={
            "request": request,
            "stats": stats,
            "histogram": histogram,
            "genre_buckets": genre_buckets,
        },
    )
