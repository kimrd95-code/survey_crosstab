from __future__ import annotations

import re
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

import pandas as pd

# Служебные колонки (по умолчанию не предлагаем в UI первыми)
DEFAULT_META_CODES = {
    "№ записи",
    "id",
    "ac",
    "starttime",
    "endtime",
    "surveytime",
    "status",
}


@dataclass
class ColumnInfo:
    code: str
    label: str
    group_id: str | None  # например "q6" для q6_1..q6_6; None если одиночная
    role_in_group: str | None  # "multi_option" | None
    is_metadata: bool


@dataclass
class ParseResult:
    df: pd.DataFrame
    columns: list[ColumnInfo]
    sheet_used: str
    label_by_code: dict[str, str] = field(default_factory=dict)


def _norm_code(c: Any) -> str:
    if c is None or (isinstance(c, float) and pd.isna(c)):
        return ""
    s = str(c).strip()
    if s.lower() == "nan":
        return ""
    return s


def _multi_grid_key(code: str) -> str | None:
    """Группы вида q6_1, q7_10 (мультивыбор по колонкам). Не трогаем q12_r1."""
    m = re.match(r"^(q\d+)_(\d+)$", code, re.I)
    return m.group(1).lower() if m else None


def _clean_value(val: Any, header_label: Any) -> Any:
    """Убираем строки, куда попал текст вопроса из шапки."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return pd.NA
    if header_label is None or (isinstance(header_label, float) and pd.isna(header_label)):
        return val
    vs = str(val).strip()
    hs = str(header_label).strip()
    if vs == hs:
        return pd.NA
    return val


def load_survey_excel(content: bytes) -> ParseResult:
    """
    Формат как в База_лейблы.xlsx:
    строка 1 — коды переменных, строка 2 — подписи, строка 3 часто пустая, с 4-й — данные.
    Лист: предпочтительно BASE, иначе первый.
    """
    xl = pd.ExcelFile(BytesIO(content))
    sheet = "BASE" if "BASE" in xl.sheet_names else xl.sheet_names[0]
    raw = pd.read_excel(BytesIO(content), sheet_name=sheet, header=None, dtype=object)

    if raw.shape[0] < 4:
        raise ValueError("В файле слишком мало строк для формата «2 строки заголовка + данные».")

    codes = [_norm_code(x) for x in raw.iloc[0].tolist()]
    labels = raw.iloc[1].tolist()

    data_start = 2
    if raw.iloc[data_start].isna().all():
        data_start = 3

    body = raw.iloc[data_start:].reset_index(drop=True)
    # Выравниваем длину кодов по числу столбцов
    if len(codes) < body.shape[1]:
        codes = codes + [""] * (body.shape[1] - len(codes))
    elif len(codes) > body.shape[1]:
        codes = codes[: body.shape[1]]

    # Уникальные имена столбцов (пустые → col_unnamed_i)
    used: dict[str, int] = {}
    final_codes: list[str] = []
    for i, c in enumerate(codes):
        base = c or f"col_{i+1}"
        if base not in used:
            used[base] = 0
            final_codes.append(base)
        else:
            used[base] += 1
            final_codes.append(f"{base}__{used[base]}")

    body.columns = final_codes

    # Чистим «лейблы как ответ»
    for j, col in enumerate(body.columns):
        hl = labels[j] if j < len(labels) else None
        body[col] = body[col].apply(lambda v, hl=hl: _clean_value(v, hl))

    columns: list[ColumnInfo] = []
    label_by_code: dict[str, str] = {}
    for j, col in enumerate(body.columns):
        lab = labels[j] if j < len(labels) else ""
        if isinstance(lab, float) and pd.isna(lab):
            lab = ""
        label_by_code[col] = str(lab).strip() if lab is not None else ""
        g = _multi_grid_key(col)
        columns.append(
            ColumnInfo(
                code=col,
                label=label_by_code[col] or col,
                group_id=g,
                role_in_group="multi_option" if g else None,
                is_metadata=col in DEFAULT_META_CODES,
            )
        )

    return ParseResult(df=body, columns=columns, sheet_used=sheet, label_by_code=label_by_code)


def column_payload(columns: list[ColumnInfo]) -> list[dict[str, Any]]:
    """Сериализация для API."""
    return [
        {
            "code": c.code,
            "label": c.label,
            "group_id": c.group_id,
            "role_in_group": c.role_in_group,
            "is_metadata": c.is_metadata,
        }
        for c in columns
    ]
