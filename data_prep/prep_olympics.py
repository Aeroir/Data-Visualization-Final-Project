"""
Data preparation for the "China's climb" bar chart race.

Input : olympics_dataset.csv  (Kaggle: one row per athlete per event)
Output: data/cumulative_medals.csv   one row per Games x country x view
                (view "merged" is the default; "as_competed" keeps USSR/Russia apart)
        data/china_overtakes.csv     which countries China passed, and when

Run:  python prep_olympics.py --input olympics_dataset.csv --outdir data
"""
import argparse
import os
import re

import pandas as pd

# ---- Settings you can change -------------------------------------------------
TOP_N = 15            # keep every country that was in the top N at ANY Games
PINNED = ["CHN"]      # always keep these, even if never in the top N
# "Merged" view folds the Soviet Union and its successors into one Russia lineage.
# East/West Germany stay separate (they competed as separate teams 1968-1988).
MERGE = {"URS": "RUS", "EUN": "RUS", "ROC": "RUS"}   # USSR, Unified Team, ROC -> Russia
MERGED_NAMES = {"RUS": "Russia (incl. USSR)"}
# ------------------------------------------------------------------------------


def clean_team_name(s: str) -> str:
    """'China-1' -> 'China'."""
    return re.sub(r"-\d+$", "", str(s)).strip()


def build_medal_table(df: pd.DataFrame) -> pd.DataFrame:
    """One medal per country per event per Games (team events count once)."""
    medals = df[df["Medal"] != "No medal"].copy()
    medals = medals[medals["Sport"] != "Art Competitions"]
    medals = medals.drop_duplicates(["Year", "NOC", "Sport", "Event", "Medal"])
    return medals


def country_names(df: pd.DataFrame) -> dict:
    """Most common cleaned Team string for each NOC code."""
    tmp = df[["NOC", "Team"]].copy()
    tmp["Team"] = tmp["Team"].map(clean_team_name)
    return tmp.groupby("NOC")["Team"].agg(lambda s: s.mode().iloc[0]).to_dict()


def summarize(medals: pd.DataFrame, years: list, names: dict, lineage: str,
              city_by_year: dict) -> pd.DataFrame:
    """Cumulative table for every country, then keep only the ones we need."""
    m = medals.copy()
    if lineage == "merged":
        m["NOC"] = m["NOC"].replace(MERGE)

    total = (m.groupby(["Year", "NOC"]).size().unstack(fill_value=0)
             .reindex(years, fill_value=0))
    gold = (m[m["Medal"] == "Gold"].groupby(["Year", "NOC"]).size()
            .unstack(fill_value=0).reindex(index=years, columns=total.columns,
                                           fill_value=0))
    cum = total.cumsum()

    # True standing among ALL countries (ties share the better rank)
    rank = cum.rank(axis=1, ascending=False, method="min").astype(int)
    games_rank = total.rank(axis=1, ascending=False, method="min").astype(int)

    # Which countries to keep: ever top N, plus pinned ones
    ever_top = set()
    for y in years:
        row = cum.loc[y]
        row = row[row > 0]            # ignore countries with no medals yet (ties at 0)
        ever_top |= set(row.nlargest(TOP_N).index)
    keep = sorted(ever_top | set(PINNED))

    out = []
    for y in years:
        for noc in keep:
            out.append({
                "lineage": lineage,
                "year": y,
                "city": city_by_year[y],
                "noc": noc,
                "country": (MERGED_NAMES.get(noc, names.get(noc, noc))
                            if lineage == "merged" else names.get(noc, noc)),
                "medals_this_games": int(total.loc[y, noc]),
                "golds_this_games": int(gold.loc[y, noc]),
                "cumulative": int(cum.loc[y, noc]),
                "rank": int(rank.loc[y, noc]),
                "rank_this_games": int(games_rank.loc[y, noc]),
            })
    return pd.DataFrame(out), cum


def china_overtakes(cum: pd.DataFrame, years: list, names: dict,
                    kept: set) -> pd.DataFrame:
    """Countries China passed (strictly more cumulative medals) at each Games.

    Starts after China's first medals (1984 is its debut, not an overtake).
    `in_chart` marks countries that appear in cumulative_medals.csv.
    """
    rows = []
    for prev, cur in zip(years[:-1], years[1:]):
        if cum.loc[prev, "CHN"] == 0:
            continue
        for noc in cum.columns:
            if noc == "CHN":
                continue
            before = cum.loc[prev, "CHN"] - cum.loc[prev, noc]
            after = cum.loc[cur, "CHN"] - cum.loc[cur, noc]
            if before <= 0 < after:
                rows.append({
                    "year": cur,
                    "passed_noc": noc,
                    "passed_country": names.get(noc, noc),
                    "china_cumulative": int(cum.loc[cur, "CHN"]),
                    "other_cumulative": int(cum.loc[cur, noc]),
                    "in_chart": noc in kept,
                })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="olympics_dataset.csv")
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    years = sorted(df["Year"].unique())
    city_by_year = df.groupby("Year")["City"].agg(lambda s: s.mode().iloc[0]).to_dict()
    names = country_names(df)
    medals = build_medal_table(df)

    comp, _ = summarize(medals, years, names, "as_competed", city_by_year)
    merged, cum_merged = summarize(medals, years, names, "merged", city_by_year)
    table = pd.concat([comp, merged], ignore_index=True)

    os.makedirs(args.outdir, exist_ok=True)
    table.to_csv(os.path.join(args.outdir, "cumulative_medals.csv"), index=False)

    ov = china_overtakes(cum_merged, years, names, set(merged["noc"]))
    ov.to_csv(os.path.join(args.outdir, "china_overtakes.csv"), index=False)

    # Quick report for your README / Data Volume section
    print(f"Raw rows: {len(df):,} x {df.shape[1]} columns")
    print(f"Medal events after dedupe: {len(medals):,}")
    print(f"Output cumulative_medals.csv: {table.shape[0]:,} rows x {table.shape[1]} columns")
    for lin, g in table.groupby("lineage"):
        print(f"  {lin}: {g['noc'].nunique()} countries x {g['year'].nunique()} Games")
    print(f"After its 1984 debut, China passed {ov['passed_noc'].nunique()} countries "
          f"({int(ov['in_chart'].sum())} of them shown in the chart). By year:")
    print(ov.groupby("year").size().to_string())


if __name__ == "__main__":
    main()
