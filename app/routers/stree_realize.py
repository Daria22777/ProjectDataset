from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Request, Form, HTTPException
from starlette.responses import RedirectResponse, HTMLResponse
from starlette.templating import Jinja2Templates

from app.data.load import get_df_segmenttree

router = APIRouter(prefix="/segment", tags=["SegmentTree"])

TEMPLATES_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

@router.get("/")
def segment_root():
    return RedirectResponse(url="/segment/analytics/avg-valence")


@router.post("/cache/clear")
def clear_cache():
    get_df_segmenttree.cache_clear()
    msg = quote("Кэш дерева отрезков очищен")
    return RedirectResponse(
        url=f"/segment/analytics/avg-valence?msg={msg}", status_code=303
    )


@router.get("/analytics/avg-valence", response_class=HTMLResponse)
def get_avg_valence(
    request: Request,
    min_acousticness: float | None = None,
    max_acousticness: float | None = None,
    msg: str | None = None,
):
    avg_result = None

    if min_acousticness is not None and max_acousticness is not None:
        if min_acousticness > max_acousticness:
            raise HTTPException(
                status_code=400,
                detail="Минимальное значение не может быть больше максимального",
            )

        value = get_df_segmenttree()
        result = value.avg_valence(min_acousticness, max_acousticness)
        if result is None:
            raise HTTPException(
                status_code=404, detail="Треки в заданном диапазоне не найдены"
            )
        avg_result = round(result, 4)

    return templates.TemplateResponse(
        request=request,
        name="st_get_avg_valence.html",
        context={
            "request": request,
            "min": min_acousticness if min_acousticness is not None else 0.0,
            "max": max_acousticness if max_acousticness is not None else 1.0,
            "avg_valence": avg_result,
            "msg": msg,
        },
    )


@router.post("/tracks/valence/update")
def update_track_valence(
    track_id: str = Form(...),
    new_value: float = Form(...),
):
    if not (0.0 <= new_value <= 1.0):
        raise HTTPException(
            status_code=400, detail="valence должен быть от 0.0 до 1.0"
        )

    value = get_df_segmenttree()
    updated = value.update_valence(track_id, new_value)
    if not updated:
        raise HTTPException(status_code=404, detail="Трек не найден")

    msg = quote(f"У трека {track_id} установлен новый valence: {new_value}")
    return RedirectResponse(
        url=f"/segment/analytics/avg-valence?msg={msg}", status_code=303
    )
