from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import TEMPLATES_DIR
from app.dependencies import get_iqr_analyzer
from app.structures.iqr import NUMERIC_FEATURES

router = APIRouter(prefix="/iqr", tags=["IQR"])
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@router.get("/", response_class=HTMLResponse)
def iqr_page(
    request: Request,
    feature: str = Query("duration_ms", description="Числовой признак"),
    genre: str | None = Query(None, description="Жанр (пусто — все)"),
    k: float = Query(1.5, gt=0.0, le=10.0, description="Множитель IQR"),
):
    if feature not in NUMERIC_FEATURES:
        raise HTTPException(status_code=400, detail=f"Недопустимый признак: {feature}")

    analyzer = get_iqr_analyzer()
    selected_genre = genre if genre in analyzer.genres else None
    result = analyzer.analyze(feature, selected_genre, k)

    return templates.TemplateResponse(
        request=request,
        name="iqr.html",
        context={
            "features": NUMERIC_FEATURES,
            "genres": analyzer.genres,
            "feature": feature,
            "selected_genre": selected_genre or "",
            "k": k,
            "result": result,
        },
    )


@router.get("/api")
def iqr_json(
    feature: str = Query("duration_ms"),
    genre: str | None = Query(None),
    k: float = Query(1.5, gt=0.0, le=10.0),
):
    if feature not in NUMERIC_FEATURES:
        raise HTTPException(status_code=400, detail=f"Недопустимый признак: {feature}")
    analyzer = get_iqr_analyzer()
    result = analyzer.analyze(feature, genre if genre in analyzer.genres else None, k)
    if result is None:
        raise HTTPException(status_code=404, detail="Нет данных")
    return result