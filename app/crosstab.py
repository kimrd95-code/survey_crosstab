from __future__ import annotations

from typing import Any, Literal

import pandas as pd

PercentBase = Literal["row", "col"]


def _series_key(s: pd.Series) -> pd.Series:
    out = s.astype("string")
    return out.where(out.notna() & (out.str.strip() != ""), pd.NA)


def likert_rank(text: str | None) -> int | None:
    if text is None or not isinstance(text, str):
        return None
    t = text.strip().lower()
    if not t:
        return None

    if "совсем не" in t or "совершенно не" in t:
        return 0
    if "полностью не" in t:
        return 0
    if "скорее не" in t or "скорее нет" in t:
        return 1
    if "отчасти" in t:
        return 2
    if "полностью" in t and "не" not in t:
        return 4
    if t.startswith("очень ") or t.startswith("очень,"):
        return 4
    if len(t) >= 5 and t[:5] == "очень":
        return 4
    if "скорее" in t:
        return 3
    return None


def ordered_scale_categories(values: list[str]) -> list[str] | None:
    uniq: list[str] = []
    seen: set[str] = set()
    for v in values:
        if not v or v in seen:
            continue
        seen.add(v)
        uniq.append(v)
    if len(uniq) != 5:
        return None
    ranked: list[tuple[int, str]] = []
    for v in uniq:
        r = likert_rank(v)
        if r is None:
            return None
        ranked.append((r, v))
    ranked.sort(key=lambda x: x[0])
    if len({r for r, _ in ranked}) != 5:
        return None
    return [v for _, v in ranked]


def _pct(n: int, den: int) -> float | None:
    if den <= 0:
        return None
    return round(100.0 * n / den, 1)


def _count_rc(
    valid: pd.DataFrame,
    r_sel: set[str] | None,
    r_one: str | None,
    c_mask: pd.Series,
) -> int:
    rmask = pd.Series(True, index=valid.index)
    if r_sel is not None:
        rmask = valid["_r"].isin(r_sel)
    elif r_one is not None:
        rmask = valid["_r"].eq(r_one)
    return int((rmask & c_mask).sum())


def build_crosstab(
    df: pd.DataFrame,
    row_var: str,
    col_var: str,
    *,
    row_categories: list[str] | None = None,
    col_categories: list[str] | None = None,
    percent_base: PercentBase = "col",
    add_row_top2_bottom2: bool = False,
    add_col_top2_bottom2: bool = False,
) -> dict[str, Any]:
    if row_var not in df.columns or col_var not in df.columns:
        raise ValueError("Неизвестное имя строки или столбца.")

    work = df[[row_var, col_var]].copy()
    work["_r"] = _series_key(work[row_var])
    work["_c"] = _series_key(work[col_var])
    valid = work.dropna(subset=["_r", "_c"])

    pair_n = int(len(valid))
    r_all = sorted({str(x) for x in work["_r"].dropna().unique().tolist()}, key=lambda x: x.lower())
    c_all = sorted({str(x) for x in work["_c"].dropna().unique().tolist()}, key=lambda x: x.lower())

    r_pool = sorted({str(x) for x in valid["_r"].unique().tolist()}, key=lambda x: x.lower())
    c_pool = sorted({str(x) for x in valid["_c"].unique().tolist()}, key=lambda x: x.lower())

    r_order = ordered_scale_categories(r_pool) if add_row_top2_bottom2 else None
    c_order = ordered_scale_categories(c_pool) if add_col_top2_bottom2 else None

    r_cats = [x for x in (row_categories or r_pool) if x in set(r_pool)]
    c_cats = [x for x in (col_categories or c_pool) if x in set(c_pool)]

    if r_order and set(r_order).issubset(set(r_cats)):
        r_cats = [x for x in r_order if x in set(r_cats)]
    else:
        r_order = None

    if c_order and set(c_order).issubset(set(c_cats)):
        c_cats = [x for x in c_order if x in set(c_cats)]
    else:
        c_order = None

    extra_rows: list[str] = []
    top_r: set[str] | None = None
    bot_r: set[str] | None = None
    if add_row_top2_bottom2 and r_order:
        extra_rows = ["Top-2", "Bottom-2"]
        top_r = set(r_order[-2:])
        bot_r = set(r_order[:2])

    extra_cols: list[str] = []
    top_c: set[str] | None = None
    bot_c: set[str] | None = None
    if add_col_top2_bottom2 and c_order:
        extra_cols = ["Top-2", "Bottom-2"]
        top_c = set(c_order[-2:])
        bot_c = set(c_order[:2])

    row_labels = extra_rows + r_cats
    col_labels = c_cats + extra_cols

    col_masks: list[pd.Series] = [valid["_c"].eq(c) for c in c_cats]
    if top_c is not None:
        col_masks.append(valid["_c"].isin(top_c))
    if bot_c is not None:
        col_masks.append(valid["_c"].isin(bot_c))

    col_denominators = [int(m.sum()) for m in col_masks]

    row_defs: list[tuple[set[str] | None, str | None, int]] = []
    if top_r is not None and bot_r is not None:
        row_defs.append((top_r, None, int(valid["_r"].isin(top_r).sum())))
        row_defs.append((bot_r, None, int(valid["_r"].isin(bot_r).sum())))
    for r in r_cats:
        row_defs.append((None, r, int(valid["_r"].eq(r).sum())))

    counts: list[list[int]] = []
    for rs, ro, _rd in row_defs:
        counts.append([_count_rc(valid, rs, ro, m) for m in col_masks])

    percent_matrix: list[list[float | None]] = []
    for i, row in enumerate(counts):
        pr: list[float | None] = []
        for j, ncell in enumerate(row):
            if percent_base == "col":
                den = col_denominators[j] if j < len(col_denominators) else 0
            else:
                den = row_defs[i][2]
            pr.append(_pct(ncell, den))
        percent_matrix.append(pr)

    return {
        "pair_n": pair_n,
        "percent_base": percent_base,
        "row_var": row_var,
        "col_var": col_var,
        "row_labels": row_labels,
        "col_labels": col_labels,
        "base_row": col_denominators,
        "count_matrix": counts,
        "percent_matrix": percent_matrix,
        "row_answered_n": int(work["_r"].notna().sum()),
        "col_answered_n": int(work["_c"].notna().sum()),
        "r_categories_available": r_all,
        "c_categories_available": c_all,
    }
