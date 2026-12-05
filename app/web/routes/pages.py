"""HTML page routes (login and the app shell) plus security headers."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.auth.security import decode_token
from app.config import get_settings
from app.db.models import User
from app.db.session import get_db
from app.seed.personas import PERSONAS
from app.web.service import currency_for

router = APIRouter(include_in_schema=False)
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))

_CSP = ("default-src 'self'; script-src 'self' https://cdnjs.cloudflare.com; "
        "style-src 'self' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
        "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'")


def _user_or_none(request: Request, db: Session) -> User | None:
    token = request.cookies.get(get_settings().cookie_name)
    claims = decode_token(token) if token else None
    user = db.get(User, claims["sub"]) if claims else None
    return user if user is not None and user.is_active else None


@router.get("/")
def index(request: Request, db: Session = Depends(get_db)) -> Response:
    return RedirectResponse("/app" if _user_or_none(request, db) else "/login", status_code=303)


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, db: Session = Depends(get_db)) -> Response:
    if _user_or_none(request, db):
        return RedirectResponse("/app", status_code=303)
    personas = [{"id": p.id, "name": p.display_name, "summary": p.summary, "region": p.region} for p in PERSONAS.values()]
    ctx = {"app_name": get_settings().app_name, "personas": personas, "guest_enabled": get_settings().guest_demo_enabled}
    return templates.TemplateResponse(request, "login.html", ctx)


@router.get("/app", response_class=HTMLResponse)
def app_page(request: Request, db: Session = Depends(get_db)) -> Response:
    user = _user_or_none(request, db)
    if user is None:
        return RedirectResponse("/login", status_code=303)
    currency = currency_for(user.region)
    ctx = {"app_name": get_settings().app_name, "user": user, "currency": currency.code,
           "locale": "en-IN" if user.region == "in" else "en-US", "is_advisor": user.role == "advisor"}
    return templates.TemplateResponse(request, "app.html", ctx)


def add_security_headers(app: FastAPI) -> None:
    @app.middleware("http")
    async def headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", _CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response
