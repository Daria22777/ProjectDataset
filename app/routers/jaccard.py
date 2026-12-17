from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.config import CSV_PATH, TEMPLATES_DIR
from app.structures.jaccard import LSHRecommender

router = APIRouter(prefix="/jaccard", tags=["Jaccard"])
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

engine = LSHRecommender(
    csv_path=CSV_PATH,
    left_col="album_name",
    right_col="track_name",
    width=4,
)


@router.get("/", response_class=HTMLResponse)
async def jaccard_page(request: Request, q: str = ""):
    matches = engine.search(q, top_k=10) if q else []

    return templates.TemplateResponse(
        request=request,
        name="jaccard.html",
        context={
            "request": request,
            "options": engine.get_all_names(),
            "query": q,
            "matches": matches,
        },
    )
