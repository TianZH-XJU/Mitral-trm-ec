import json

rows = json.load(open("runs/gate_exp/supp/review_e10_latex_rows.json",
                      encoding="utf-8"))
bs = chr(92)
single = bs + "checkmark"
double = bs * 2 + "checkmark"
bad4b = [r for r in rows["table4b_rows"] if double in r]
badA = [r for r in rows["tableA_rows"] if double in r]
print("table4b rows:", len(rows["table4b_rows"]),
      "| tableA rows:", len(rows["tableA_rows"]),
      "| tableB rows:", len(rows["tableB_rows"]))
print("table4b double-backslash rows:", len(bad4b))
print("tableA double-backslash rows:", len(badA))
ok = sum(1 for r in rows["table4b_rows"] if single in r)
print("table4b rows with single-backslash $\\checkmark$:", ok)
print("sample row:", rows["table4b_rows"][0])
