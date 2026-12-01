"""
scrape_tfrrs.py — collect 2026 XC results from TFRRS for NESCAC (+ MIT, WPI) runners
===================================================================================

Pipeline:
  1. Visit each team's TFRRS cross-country page (men's + women's).
  2. Collect every 2026 XC meet link on those pages (meet ids >= 27700).
  3. Open each meet page and read every "Individual Results" table:
     name, athlete id, team, time, plus the race's distance from the heading
     e.g. "Men 8k Run CC Individual Results (8k)".
  4. Keep runners from our teams who ran >= 2 races, write the compact file
     data/tfrrs_2026_compact.txt that load_data.py reads.

NOTE (honesty/GenAI disclosure): the data in data/ was collected on 2026-11-30 by
running this same logic as JavaScript inside a browser, because the sandbox the AI
assistant used couldn't reach tfrrs.org directly. This Python version mirrors that
logic but should be run and checked by me before I rely on it. TFRRS may block
plain scripts — a browser-like User-Agent and a polite delay are included.
Be respectful: this makes ~60 requests total.
"""
import re
import time
from collections import defaultdict
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://www.tfrrs.org"
HEADERS = {"User-Agent": "Mozilla/5.0 (DCS 340 student project; course-difficulty research)"}
OUT = Path(__file__).resolve().parents[1] / "data" / "tfrrs_2026_compact.txt"

TEAMS = {  # TFRRS slug (with X for gender) -> short code
    "MA_college_X_Amherst": "AM", "ME_college_X_Bates": "BA",
    "ME_college_X_Bowdoin": "BO", "ME_college_X_Colby": "CO",
    "CT_college_X_Conn_College": "CC", "NY_college_X_Hamilton": "HA",
    "VT_college_X_Middlebury": "MI", "CT_college_X_Trinity_CT": "TR",
    "MA_college_X_Tufts": "TU", "CT_college_X_Wesleyan": "WE",
    "MA_college_X_Williams": "WI", "MA_college_X_MIT": "MT", "MA_college_X_WPI": "WP",
}
TEAM_DISPLAY = {"Amherst": "AM", "Bates": "BA", "Bowdoin": "BO", "Colby": "CO",
                "Connecticut College": "CC", "Conn College": "CC", "Hamilton": "HA",
                "Middlebury": "MI", "Trinity (Conn.)": "TR", "Tufts": "TU",
                "Wesleyan": "WE", "Williams": "WI", "MIT": "MT", "WPI": "WP"}
FIRST_2026_XC_MEET_ID = 27700


def get(url):
    time.sleep(1.0)
    r = requests.get(url if url.startswith("http") else BASE + url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return BeautifulSoup(r.text, "html.parser")


def parse_time(s):
    s = s.strip()
    if not s or not s[0].isdigit():
        return None  # DNF / DNS / DQ
    parts = [float(p) for p in s.split(":")]
    return parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0] * 3600 + parts[1] * 60 + parts[2]


def meet_links():
    meets = {}
    for slug in TEAMS:
        for g in "mf":
            soup = get(f"/teams/xc/{slug.replace('_X_', f'_{g}_')}.html")
            for a in soup.find_all("a", href=True):
                m = re.search(r"/results/xc/(\d+)/", a["href"])
                if m and int(m.group(1)) >= FIRST_2026_XC_MEET_ID:
                    meets[m.group(1)] = a["href"]
    return meets


def race_tables(meet_href):
    soup = get(meet_href)
    for ti, table in enumerate(soup.find_all("table")):
        headers = [th.get_text(strip=True).upper() for th in table.select("thead th")]
        if "NAME" not in headers:
            continue  # team-score table
        # section title is the nearest heading above the table
        h = table.find_previous(["h3", "h4", "h5"])
        section = re.sub(r"\s+", " ", h.get_text(" ", strip=True)).split("Top")[0].strip() if h else ""
        i_name, i_team, i_time = headers.index("NAME"), headers.index("TEAM"), headers.index("TIME")
        rows = []
        for tr in table.select("tbody tr"):
            td = tr.find_all("td")
            a = td[i_name].find("a")
            aid = re.search(r"athletes/(\d+)", a["href"]) if a else None
            t = parse_time(td[i_time].get_text())
            if aid and t is not None:
                rows.append((aid.group(1), a.get_text(strip=True),
                             td[i_team].get_text(strip=True), t))
        yield ti, section, rows


def main():
    meets = meet_links()
    print(f"found {len(meets)} meets")
    races, athletes = [], defaultdict(lambda: {"res": {}})
    for meet_id, href in sorted(meets.items()):
        for ti, section, rows in race_tables(href):
            race_idx = None
            for aid, name, team, t in rows:
                if team not in TEAM_DISPLAY:
                    continue
                if race_idx is None:
                    race_idx = len(races)
                    races.append((meet_id, ti, section))
                athletes[aid].update(name=name, team=TEAM_DISPLAY[team])
                athletes[aid]["res"][race_idx] = round(t * 10)
    keep = {k: v for k, v in athletes.items() if len(v["res"]) >= 2}
    lines = ["# Scraped from TFRRS by scrape_tfrrs.py", "#RACES"]
    lines += [f"{i}|{m}|{ti}|{sec}" for i, (m, ti, sec) in enumerate(races)]
    lines += ["#ATHLETES"]
    lines += [f"{a['team']}|{a['name']}|" + ",".join(f"{r}:{t}" for r, t in a["res"].items())
              for a in keep.values()]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(keep)} athletes with 2+ races -> {OUT}")
    print("Remember to add any new meets to data/meets_2026.csv (date, venue).")


if __name__ == "__main__":
    main()
