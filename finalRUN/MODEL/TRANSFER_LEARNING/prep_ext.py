import sys
import openpyxl
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
wb = openpyxl.load_workbook(src, read_only=True)
ws = wb.worksheets[0]
rows = list(ws.iter_rows(min_row=2, values_only=True))
hdr = rows[0]
df = pd.DataFrame(rows[1:], columns=[str(h) for h in hdr])
df = df.rename(columns={df.columns[1]: "seq", df.columns[2]: "freq", df.columns[3]: "clusters", df.columns[4]: "neg_dG", df.columns[5]: "neg_ddG", df.columns[6]: "err", df.columns[8]: "hamming"})
df = df[["Variant", "seq", "freq", "clusters", "neg_dG", "neg_ddG", "err", "hamming"]].dropna(subset=["seq", "neg_dG"])
df["seq"] = df["seq"].astype(str)
for c in ["freq", "clusters", "neg_dG", "neg_ddG", "err", "hamming"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df.to_csv(out, index=False)
print(df.shape, df.neg_dG.describe(), df.seq.str.len().value_counts())
