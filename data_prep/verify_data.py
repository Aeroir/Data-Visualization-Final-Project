"""Sanity checks for the prepared data. Run: python verify_data.py  (from the repo root)"""
import pandas as pd

t = pd.read_csv("data/cumulative_medals.csv")
o = pd.read_csv("data/china_overtakes.csv")
ok = True

def check(name, cond):
    global ok
    print(("PASS  " if cond else "FAIL  ") + name)
    ok &= bool(cond)

check("no missing values", t.isna().sum().sum() == 0)
check("two views present", set(t.lineage) == {"as_competed", "merged"})
check("31 Games in each view", all(g.year.nunique() == 31 for _, g in t.groupby("lineage")))
check("cumulative never decreases",
      all(g.sort_values("year").cumulative.is_monotonic_increasing for _, g in t.groupby(["lineage", "noc"])))

m = t[t.lineage == "merged"]
usa24 = m[(m.noc == "USA") & (m.year == 2024)].iloc[0]
chn = m[m.noc == "CHN"].set_index("year")
check("USA is #1 in 2024", usa24["rank"] == 1)
check("China has 0 medals before 1984", (chn.loc[:1980, "cumulative"] == 0).all())
check("China cumulative rank is 34 in 1984", chn.loc[1984, "rank"] == 34)
check("China cumulative rank is 6 in 2024", chn.loc[2024, "rank"] == 6)
check("China has 721 medals in 2024", chn.loc[2024, "cumulative"] == 721)
check("China passes 28 countries after debut", o.passed_noc.nunique() == 28)
check("Russia lineage is merged", "Russia (incl. USSR)" in set(m.country)
      and "Soviet Union" not in set(m.country))
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
