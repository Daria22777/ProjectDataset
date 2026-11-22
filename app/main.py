
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.routers.user import router as user_router
from app.routers.hm_realize import router as hm_router
from app.routers.stree_realize import router as stree_router
from app.routers.lvn_realize import router as lvn_router
app = FastAPI()

app.mount("/static", StaticFiles(directory = "app/static"), name = "static")

app.include_router(user_router)
app.include_router(hm_router)
app.include_router(stree_router)
app.include_router(lvn_router)

@app.get("/")
def root():
    """Автоматический переход на главную страницу"""
    return RedirectResponse(url="/home")

