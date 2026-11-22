from pathlib import Path

from fastapi import APIRouter, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.responses import RedirectResponse

from app.data.load import get_df_hashmap

router = APIRouter(prefix="/hashmap", tags=["HashMap"])

TEMPLATES_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

@router.get("/")
def hashmap_root():
    return RedirectResponse(url="/hashmap/search")

@router.get("/search", response_class=HTMLResponse)
def page_info_about_song(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="search_info_about_song.html",
        context= {
            "request": request,
            "track": None,
            "songs": None},
    )

@router.post("/search", response_class=HTMLResponse)
def search_song(request: Request, track: str = Form(alias="track")):
    db_manager = get_df_hashmap()
    result = db_manager.search_info_about_song(track)

    return templates.TemplateResponse(
        request=request,
        name="search_info_about_song.html",
        context=  {
            "request": request,
            "track": track,
            "songs": result[:50]
    }
    )

@router.get("/genre", response_class=HTMLResponse)
def page_genre_popular(request: Request):
    """Отображает пустую страницу поиска по жанрам (GET)"""
    return templates.TemplateResponse(
        request=request,
        name="search_genre.html",
        context={"request": request, "genre": None, "songs": None}
    )

@router.post("/genre", response_class=HTMLResponse)
def search_genre_popular(request: Request, genre: str = Form(...)):
    """Обрабатывает отправку формы и выводит топ треков в жанре (POST)"""
    db_manager = get_df_hashmap()
    result = db_manager.most_popular_track_in_genre(genre)

    return templates.TemplateResponse(
        request=request,
        name="search_genre.html",
        context= {
        "request": request,
        "genre": genre,
        "songs": result
    }
    )

@router.get("/artist", response_class=HTMLResponse)
def page_artist_tracks(request: Request):
    """Отображает пустую страницу поиска треков артиста (GET)"""
    return templates.TemplateResponse(
        request=request,
        name="search_artist.html",
        context={
            "request": request,
            "artist": None,
            "songs": None
        }
    )

@router.post("/artist", response_class=HTMLResponse)
def search_artist_tracks(request: Request, artist: str = Form(...)):
    """Обрабатывает отправку формы и выводит все треки артиста (POST)"""
    db_manager = get_df_hashmap()
    result = db_manager.artists_tracks(artist)

    if result is None:
        result = []

    return templates.TemplateResponse(
        request=request,
        name="search_artist.html",
        context={
        "request": request,
        "artist": artist,
        "songs": result[:50]
    }
    )