from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from typing import Literal

from pydantic import BaseModel
from starlette.requests import Request

from app.crosstab import build_crosstab
from app.parser import column_payload, load_survey_excel
from app.storage import create_session, load_session, session_meta

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(title="Survey crosstabs", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    # Starlette 1.x: сначала request, затем name (не позиционный «старый» порядок)
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith((".xlsx", ".xls")):
        raise HTTPException(400, "Ожидается Excel (.xlsx или .xls).")
    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(400, "Файл слишком большой (лимит 25 МБ).")
    try:
        parsed = load_survey_excel(content)
    except Exception as e:  # noqa: BLE001 — показываем пользователю
        raise HTTPException(400, f"Не удалось прочитать файл: {e}") from e
    sid = create_session(parsed)
    meta = session_meta(sid)
    meta["filename"] = file.filename
    return meta


class CrosstabBody(BaseModel):
    session_id: str
    row_var: str
    col_var: str
    row_categories: list[str] | None = None
    col_categories: list[str] | None = None
    percent_base: Literal["row", "col"] = "col"
    add_row_top2_bottom2: bool = False
    add_col_top2_bottom2: bool = False


@app.get("/api/categories/{session_id}/{var}")
async def categories(session_id: str, var: str):
    try:
        s = load_session(session_id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    if var not in s.df.columns:
        raise HTTPException(400, "Неизвестная переменная.")
    ser = s.df[var]
    raw = ser.astype("string")
    raw = raw.where(raw.notna() & (raw.str.strip() != ""), None)
    lab = s.label_by_code.get(var) or ""
    vals: list[str] = []
    for v in raw.tolist():
        if v is None:
            continue
        vs = str(v).strip()
        if not vs or vs == str(lab).strip():
            continue
        if vs not in vals:
            vals.append(vs)
    vals.sort(key=lambda x: x.lower())
    return {"var": var, "values": vals}


@app.post("/api/crosstab")
async def crosstab(body: CrosstabBody):
    try:
        s = load_session(body.session_id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    if body.row_var == body.col_var:
        raise HTTPException(400, "Строка и столбец должны быть разными переменными.")
    try:
        result = build_crosstab(
            s.df,
            body.row_var,
            body.col_var,
            row_categories=body.row_categories,
            col_categories=body.col_categories,
            percent_base=body.percent_base,  # type: ignore[arg-type]
            add_row_top2_bottom2=body.add_row_top2_bottom2,
            add_col_top2_bottom2=body.add_col_top2_bottom2,
        )
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return result


@app.get("/api/session/{session_id}")
async def get_session(session_id: str):
    try:
        s = load_session(session_id)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    return {
        "session_id": session_id,
        "sheet_used": s.sheet_used,
        "n_rows": int(len(s.df)),
        "columns": column_payload(s.columns),
    }
