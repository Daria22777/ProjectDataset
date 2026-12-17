from contextlib import asynccontextmanager
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import CSV_PATH, TEMPLATES_DIR
from app.dependencies import (
    get_df_hashmap,
    get_df_louvain,
    get_df_segmenttree,
    get_iqr_analyzer,
)
from app.routers import binary_search, hashmap, iqr, jaccard, louvain, playlist, segment
from app.structures.binary_search import get_spotify_bsearch
from app.structures.bootstrap import get_cached_genre_stats


@lru_cache(maxsize=1)
def get_dataset_preview() -> dict:
    df_full = pd.read_csv(CSV_PATH, usecols=["track_id"])
    total_rows = len(df_full)

    preview_cols = [
        "track_id",
        "artists",
        "track_name",
        "track_genre",
        "popularity",
        "duration_ms",
        "danceability",
        "energy",
        "valence",
        "tempo",
    ]
    sample_df = pd.read_csv(CSV_PATH, nrows=10, usecols=preview_cols).fillna("")

    return {
        "total_rows": total_rows,
        "columns": preview_cols,
        "rows": sample_df.to_dict("records"),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_df_hashmap()
    get_df_segmenttree()
    get_iqr_analyzer()
    get_df_louvain()
    get_spotify_bsearch()
    get_cached_genre_stats(str(CSV_PATH))
    get_dataset_preview()
    yield


app = FastAPI(title="Spotify Analytics", lifespan=lifespan)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

for module in (segment, louvain, jaccard, hashmap, playlist, iqr, binary_search):
    app.include_router(module.router)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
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
        name="index.html",
        context={
            "request": request,
            "stats": stats,
            "histogram": histogram,
            "genre_buckets": genre_buckets,
            "preview": get_dataset_preview(),
        },
    )
