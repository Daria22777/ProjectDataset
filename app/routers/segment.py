from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.config import TEMPLATES_DIR
from app.dependencies import get_df_segmenttree

router = APIRouter(prefix="/segment", tags=["SegmentTree"])
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

MESSAGES = {
    "cache_cleared": "Кэш дерева отрезков очищен",
    "valence_updated": "Значение valence успешно обновлено",
}


@router.get("/")
def segment_root():
    return RedirectResponse(url="/segment/analytics/avg-valence")


@router.post("/cache/clear")
def clear_cache():
    get_df_segmenttree.cache_clear()
    return RedirectResponse(
        url="/segment/analytics/avg-valence?msg=cache_cleared",
        status_code=303,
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
                status_code=404,
                detail="Треки в заданном диапазоне не найдены",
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
            "msg": MESSAGES.get(msg),
        },
    )


@router.post("/tracks/valence/update")
def update_track_valence(
    track_id: str = Form(...),
    new_value: float = Form(...),
):
    if not (0.0 <= new_value <= 1.0):
        raise HTTPException(
            status_code=400,
            detail="valence должен быть от 0.0 до 1.0",
        )

    value = get_df_segmenttree()
    updated = value.update_valence(track_id, new_value)
    if not updated:
        raise HTTPException(status_code=404, detail="Трек не найден")

    return RedirectResponse(
        url="/segment/analytics/avg-valence?msg=valence_updated",
        status_code=303,
    )
