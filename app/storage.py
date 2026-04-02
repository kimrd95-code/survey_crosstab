from __future__ import annotations

import pickle
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.parser import ColumnInfo, ParseResult, column_payload


@dataclass
class SessionData:
    df: pd.DataFrame
    columns: list[ColumnInfo]
    sheet_used: str
    label_by_code: dict[str, str]


def _path(session_id: str) -> Path:
    return Path(tempfile.gettempdir()) / f"survey_xs_{session_id}.pkl"


def create_session(parse: ParseResult) -> str:
    sid = uuid.uuid4().hex
    data = SessionData(
        df=parse.df,
        columns=parse.columns,
        sheet_used=parse.sheet_used,
        label_by_code=parse.label_by_code,
    )
    with open(_path(sid), "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    return sid


def load_session(session_id: str) -> SessionData:
    p = _path(session_id)
    if not p.exists():
        raise FileNotFoundError("Сессия не найдена. Загрузите файл заново.")
    with open(p, "rb") as f:
        return pickle.load(f)


def session_meta(session_id: str) -> dict:
    s = load_session(session_id)
    return {
        "session_id": session_id,
        "sheet_used": s.sheet_used,
        "n_rows": int(len(s.df)),
        "columns": column_payload(s.columns),
    }
