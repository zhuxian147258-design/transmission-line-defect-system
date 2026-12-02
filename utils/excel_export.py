# -*- coding: utf-8 -*-
"""导出检测结果为 Excel：一张明细表 + 一张按类别统计的汇总表。"""
import pandas as pd

DETAIL_COLUMNS = [
    "图片",
    "类别",
    "置信度",
    "x1",
    "y1",
    "x2",
    "y2",
    "耗时(ms)",
    "检测时间",
]


def export_excel(rows, out_path):
    """rows: list[dict]，键与 DETAIL_COLUMNS 对应。"""
    df = pd.DataFrame(rows, columns=DETAIL_COLUMNS)

    if df.empty:
        summary = pd.DataFrame(columns=["类别", "数量"])
    else:
        summary = (
            df.groupby("类别", dropna=False)
            .size()
            .reset_index(name="数量")
            .sort_values("数量", ascending=False)
        )

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="检测明细", index=False)
        summary.to_excel(writer, sheet_name="类别统计", index=False)

        # 简单列宽美化
        ws = writer.sheets.get("检测明细")
        if ws is not None:
            widths = [26, 12, 10, 7, 7, 7, 7, 10, 20]
            for i, w in enumerate(widths):
                ws.column_dimensions[chr(ord("A") + i)].width = w
    return out_path
