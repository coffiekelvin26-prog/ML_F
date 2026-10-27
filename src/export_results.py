"""Excel export with readable formatting (frozen header, filters, number formats, column widths)."""
import logging
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

log = logging.getLogger(__name__)
HEADER_FILL = PatternFill("solid", fgColor="1F3864")
STATUS_FILL = {
    "Review — above reference": "F8CBAD",
    "Review — below reference": "FFE699",
    "Normal": "C6E0B4",
}


def write_excel(sheets: dict, path: Path, text_cols=(), money_cols=(), pct_cols=(), note: str = None):
    """Write {sheet_name: DataFrame} to one workbook. `note` (e.g. a SYNTHETIC warning) goes on a Notes sheet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df = df.copy()
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            ws.freeze_panes = "A2"
            if len(df.columns):
                ws.auto_filter.ref = f"A1:{get_column_letter(len(df.columns))}{max(len(df) + 1, 2)}"
            for i, col in enumerate(df.columns, start=1):
                head = ws.cell(1, i)
                head.font, head.fill = Font(bold=True, color="FFFFFF", name="Arial"), HEADER_FILL
                head.alignment = Alignment(wrap_text=True, vertical="center")
                width = min(max([len(str(col))] + [len(str(v)) for v in df[col].head(200)]) + 2, 60)
                ws.column_dimensions[get_column_letter(i)].width = max(width, 10)
                is_money = col in money_cols or str(col).startswith("$")
                for r in range(2, len(df) + 2):
                    c = ws.cell(r, i)
                    c.font = Font(name="Arial", size=10)
                    if col in text_cols:
                        c.number_format = "@"
                    elif is_money:
                        c.number_format = '"$"#,##0.00'
                    elif col in pct_cols:
                        c.number_format = '0.0"%"'
                    if col == "review_status" and c.value in STATUS_FILL:
                        c.fill = PatternFill("solid", fgColor=STATUS_FILL[c.value])
        if note:
            ws = xw.book.create_sheet("Notes")
            ws["A1"], ws["A1"].font = note, Font(bold=True, color="C00000", name="Arial")
            ws.column_dimensions["A"].width = 140
    log.info("Wrote %s", path)
