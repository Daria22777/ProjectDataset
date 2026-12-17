from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import TEMPLATES_DIR
from app.dependencies import get_df_louvain

router = APIRouter(prefix="/louvain", tags=["Louvain"])
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@router.get("/similar_tracks", response_class=HTMLResponse)
def get_similar_tracks(
    request: Request,
    track_id: str | None = None,
) -> HTMLResponse:
    tracks = None

    if track_id:
        track_id = track_id.strip()
        value = get_df_louvain()
        tracks = value.get_similar_tracks(track_id)
        if tracks is None:
            return HTMLResponse(
                content=f"Трек с ID '{track_id}' не найден в графе Louvain.",
                status_code=404,
            )
        elif not tracks:
            return HTMLResponse(
                content="Похожие треки в данном сообществе отсутствуют.",
                status_code=404,
            )

    return templates.TemplateResponse(
        request=request,
        name="lvn_similar_tracks.html",
        context={
            "request": request,
            "track_id": track_id or "",
            "tracks": tracks,
        },
    )
