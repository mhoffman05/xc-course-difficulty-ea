"""
load_data.py
------------
Turns the compact TFRRS scrape (data/tfrrs_2026_compact.txt) into a tidy table:
one row = one athlete's time in one race.

Also applies Riegel's time–distance relationship so every time is expressed at
the standard D3 distance (8k men, 6k women):

    T_standard = T_actual * (D_standard / D_actual) ** 1.06

Riegel (1981), "Athletic Records and Human Endurance", American Scientist.
1.06 is the commonly used "fatigue factor" exponent. In the paper Riegel
reports about 1.08 for world-class runners and 1.05-1.06 for men aged 40-70,
so 1.06 is an approximation for non-elite runners.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

RIEGEL_EXPONENT = 1.06
STANDARD_DIST = {"M": 8000.0, "F": 6000.0}

# Venues that hosted more than one meet this season. Sharing a course factor
# across these meets is what lets the model separate "hard course" from
# "the runners got fitter" (see README: the identifiability problem).
SHARED_VENUES = {
    "27937": "Wickham Park (CT)", "28846": "Wickham Park (CT)",
    "28165": "Carleton (MN)", "29068": "Carleton (MN)",
    "28016": "Wainwright (ME)", "28844": "Wainwright (ME)",
    "28104": "Hamilton (NY)", "28130": "Hamilton (NY)", "28134": "Hamilton (NY)",
    "28020": "Middlebury (VT)", "28639": "Middlebury (VT)",
}

# Meets left out of the analysis, with the reason.
EXCLUDE_MEETS = {
    "28016": "Bates Regional Preview: run as a tempo workout, not a race",
}

TEAM_NAMES = {"AM": "Amherst", "BA": "Bates", "BO": "Bowdoin", "CO": "Colby",
              "CC": "Conn College", "HA": "Hamilton", "MI": "Middlebury",
              "TR": "Trinity", "TU": "Tufts", "WE": "Wesleyan", "WI": "Williams",
              "MT": "MIT", "WP": "WPI"}


def parse_distance(section: str) -> float:
    """'Men 4340 Meter Run CC Individual Results (4.34k)' -> 4340.0"""
    m = re.search(r"\(([\d.]+)k\)", section)
    return float(m.group(1)) * 1000


def parse_gender(section: str) -> str:
    return "F" if re.search(r"wom", section, re.I) else "M"


def load(path=DATA / "tfrrs_2026_compact.txt") -> pd.DataFrame:
    text = Path(path).read_text()
    races_txt, ath_txt = text.split("#RACES\n")[1].split("#ATHLETES\n")  # split the file into its two sections

    races = {}  # race number -> race info
    for line in races_txt.strip().splitlines():  # one line per race
        idx, meet_id, _table, section = line.split("|", 3)  # race number | meet ID | table | section heading
        races[int(idx)] = dict(meet_id=meet_id, section=section,  # distance and gender come from the heading
                               distance_m=parse_distance(section),
                               gender=parse_gender(section))

    rows = []  # one row per runner per race
    for line in ath_txt.strip().splitlines():  # one line per runner
        team, name, results = line.split("|")  # team | name | list of results
        name = " ".join(name.split())  # TFRRS has some double spaces
        for item in results.split(","):  # each result is 'race number:time in tenths'
            r, tenths = map(int, item.split(":"))  # split into race number and tenths of a second
            rows.append(dict(athlete=f"{name} ({team})", name=name,  # build the row
                             team=TEAM_NAMES[team], race_idx=r,
                             seconds=tenths / 10, **races[r]))
    df = pd.DataFrame(rows)  # the table: one row = one runner in one race

    meets = pd.read_csv(DATA / "meets_2026.csv", dtype={"meet_id": str})  # meet info: dates, names, states
    meets["date"] = pd.to_datetime(meets["date"])  # text -> real dates
    df = df.merge(meets, on="meet_id", how="left")  # add the meet info to every row

    # drop excluded meets, then runners left with fewer than 2 races
    # (one race can't tell us anything about consistency)
    df = df[~df["meet_id"].isin(EXCLUDE_MEETS)]  # drop excluded meets (the tempo)
    df = df[df.groupby("athlete")["meet_id"].transform("nunique") >= 2].reset_index(drop=True)  # keep runners with 2+ races

    # Riegel: convert every time to the standard distance for that gender
    # (e.g. a men's 8.1k time becomes slightly faster, a 5k much slower). This
    # is a fixed rule applied BEFORE the GA; the GA then only has to learn what
    # distance can't explain: hills, footing, weather, a crowded start, ...
    std = df["gender"].map(STANDARD_DIST)  # standard distance for each row (8000 or 6000)
    df["std_seconds"] = df["seconds"] * (std / df["distance_m"]) ** RIEGEL_EXPONENT  # Riegel conversion

    # weeks since the first meet of the season (Sept 5) — used for the
    # "runners get fitter during the season" challenge goal
    df["week"] = (df["date"] - df["date"].min()).dt.days / 7.0  # weeks since the first meet
    df["venue"] = df["meet_id"].map(SHARED_VENUES).fillna(df["meet_name"])  # venue name (shared for repeat courses)
    return df  # return the finished table


def fmt_time(sec: float) -> str:  # seconds -> 'mm:ss.s' for display
    m, s = divmod(sec, 60)  # minutes and leftover seconds
    return f"{int(m)}:{s:04.1f}"


if __name__ == "__main__":
    df = load()
    out = DATA / "results_long.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} results | {df.athlete.nunique()} athletes | "
          f"{df.meet_id.nunique()} meets | {df.venue.nunique()} venues -> {out}")
