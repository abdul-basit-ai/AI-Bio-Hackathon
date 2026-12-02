"""Insert the generated tables into README.md (markers HEADLINE_TABLE / PERPROTEIN_TABLE). usage: 26_fill_readme.py README TABLES_DIR"""
import sys
R, T = sys.argv[1:3]
s = open(R).read()
for key, f in [("HEADLINE_TABLE", "headline_macro.md"), ("PERPROTEIN_TABLE", "headline_perprotein.md")]:
    if key in s:
        s = s.replace(key, open(f"{T}/{f}").read().strip())
open(R, "w").write(s); print("filled", R)
