"""
Reads the paint-mix estimate list (plain text) and writes an Excel table with the
lowest-delta-E combination for every target hex code.

Usage:  python best_paint_mixes.py mixes.txt [best_mixes.xlsx]
"""
import re
import sys

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

in_path = sys.argv[1] if len(sys.argv) > 1 else "mixes.txt"
out_path = sys.argv[2] if len(sys.argv) > 2 else "best_mixes.xlsx"

text = open(in_path, encoding="utf-8").read()

# One option looks like (3 lines):
#   1. 4 parts Cadmium Red Medium Hue + 1 part Phthalo Blue
#      (80% Cadmium Red Medium Hue, 20% Phthalo Blue)
#      predicted #2A2628 | delta E 1.0 (essentially identical)
option_re = re.compile(
    r"^\s*\d+\.\s*(?P<combo>.+?)\s*\n"
    r"\s*\((?P<percent>.+?)\)\s*\n"
    r"\s*predicted\s+(?P<predicted>#[0-9A-Fa-f]{6})\s*\|\s*delta E\s*(?P<de>[\d.]+)"
    r"\s*\((?P<quality>[^)]*)\)",
    re.MULTILINE,
)

rows = []
# Split into one block per "Target #XXXXXX"
for block in re.split(r"(?m)^Target\s+(?=#)", text)[1:]:
    target = block[:7].upper()
    options = [m.groupdict() for m in option_re.finditer(block)]
    if not options:
        continue
    best = min(options, key=lambda o: float(o["de"]))  # ties -> first listed
    rows.append({
        "Target Hex": target,
        "Best Combination": best["combo"],
        "Percent Mix": best["percent"],
        "Predicted Hex": best["predicted"].upper(),
        "Delta E": float(best["de"]),
        "Match Quality": best["quality"],
    })

df = pd.DataFrame(rows)
df.to_excel(out_path, index=False, sheet_name="Best Mixes")

# ---- formatting ----
wb = load_workbook(out_path)
ws = wb["Best Mixes"]
arial = Font(name="Arial", size=10)
header_fill = PatternFill("solid", start_color="D9D9D9")

for row in ws.iter_rows():
    for cell in row:
        cell.font = arial
        cell.alignment = Alignment(vertical="center")
for cell in ws[1]:
    cell.font = Font(name="Arial", size=10, bold=True)
    cell.fill = header_fill

def swatch(cell):
    """Fill the cell with the hex colour it contains, with readable text."""
    hex_code = cell.value.lstrip("#")
    r, g, b = (int(hex_code[i:i + 2], 16) for i in (0, 2, 4))
    cell.fill = PatternFill("solid", start_color=hex_code)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    cell.font = Font(name="Arial", size=10, color="000000" if luminance > 140 else "FFFFFF")

for r in range(2, ws.max_row + 1):
    swatch(ws.cell(r, 1))   # Target Hex
    swatch(ws.cell(r, 4))   # Predicted Hex
    ws.cell(r, 5).number_format = "0.0"

for col, width in zip("ABCDEF", (13, 62, 58, 15, 9, 38)):
    ws.column_dimensions[col].width = width
ws.freeze_panes = "A2"

# Note under the table so the sort rule is visible to whoever opens it
note_row = ws.max_row + 2
ws.cell(note_row, 1, "Rule: lowest delta E per target; ties go to the first option listed.").font = Font(
    name="Arial", size=9, italic=True
)

wb.save(out_path)
print(df[["Target Hex", "Best Combination", "Delta E"]].to_string(index=False))
print(f"\nSaved {len(df)} rows to {out_path}")
