# Evolving Cross-Country Course Difficulty (DCS 340 · Project III)

> **DRAFT. AI-generated starting point.** Per the Project III GenAI rules, the final README and other outward-facing text have to be rewritten and edited by me. Treat this as scaffolding.

## Question
Cross-country times aren't directly comparable. Courses differ in hills, footing, and weather, and some are short or long. **Can a genetic algorithm learn a difficulty factor for every course so that runners can be ranked on a course-neutral scale?**

Inspiration: [LACCTiC](https://www.lacctic.com/), built by an alum of my high school.

## Approach in one picture
```
TFRRS results ──► Riegel distance fix ──► GA evolves course factors ──► course-neutral rankings
                  T8k = T·(8000/D)^1.06    fitness = how consistent each
                                           runner's adjusted times are
```

| EC concept | In this project |
|---|---|
| Genome | One real number per course: log of its difficulty factor *f* (Model B adds a gene for weekly fitness improvement) |
| Phenotype | Adjusted time = standardized time / *f* |
| Fitness (minimize) | RMS % spread of each runner's adjusted times around that runner's own average |
| Selection | Tournament, size 3 |
| Crossover | Blend crossover (`cxBlend`, α = 0.3) |
| Mutation | Gaussian (σ = 0.01, about 2 genes per child) |
| Elitism | Hall of Fame (best ever) |
| Population / gens | 300 / 250 (DEAP `eaSimple`) |
| Anchor | NESCAC Championship course (Middlebury) fixed at *f* = 1.000 |

**Why the anchor?** Multiplying *every* factor by the same number leaves the fitness unchanged, so without one fixed course there are infinitely many equally good answers.

## Data
* Source: [TFRRS](https://www.tfrrs.org/), 2026 season, scraped 11/30/2026.
* Scope: 529 runners from the 11 NESCAC teams plus MIT and WPI who ran at least 2 races. That gives **2,375 results across 60 races at 28 meets** (mostly New England, plus Lehigh, Hamilton/Geneseo/RPI in NY, and Carleton for Cows and NCAAs).
* Left out: the Bates Regional Preview (Sept 5). Bates ran it as a tempo workout, not a race, so it would make the course look much slower than it is (see `EXCLUDE_MEETS` in `src/load_data.py`).
* Men's and women's races at the same meet share one factor. The model assumes it's the same course on the same day.

## Results so far

| | No adjustment | Model A (per meet) | Model B (per venue + improvement) |
|---|---|---|---|
| RMS spread of a runner's times | 2.76 % | **1.88 %** | 1.97 % |
| GA vs exact least-squares optimum | – | essentially identical (max factor gap 0.0023) | close (gap 0.0054) |
| Learned fitness improvement | – | – | ≈ 0.18–0.20 % per week |

**Model C (current form).** Adds one gene, a recency half-life, and changes the fitness to how well each runner's earlier races predict their next race. That fitness has no closed form, so only the GA can optimize it. Evolved half-life: about 1.5 weeks. Next-race error drops from 2.37% (season average) to 2.28%. Rankings are in `results/rankings_modelC.csv`.

![fitness](figures/fitness_over_generations.png)
![factors](figures/course_factors_A.png)
![before/after](figures/before_after_runners.png)
![rankings](figures/rankings_top15.png)

Full tables are in `results/`.

## Answering Prof's question: "is this like evolving weights for a best-fit function?"
Yes. With a squared-error fitness, the problem is a two-way fixed-effects regression: `log time = runner ability + course difficulty`. It has an exact least-squares solution, and I use that **as a check that the GA works**. In Model A the GA lands on it (dotted lines in the fitness plot). The GA becomes the better tool once the fitness has no closed form, for example:
* robust fitness that ignores bad days (Huber or trimmed loss, DNF-adjacent blowups),
* rank-based fitness (does the ranking predict head-to-head finishes?),
* per-runner improvement curves, or weather terms,
* matching LACCTiC's published ratings as a second objective (multi-objective, NSGA-II).

## Challenges & what I learned (talking points)
1. **Identifiability (season fitness vs. course).** If every meet gets its own factor, the model can't tell "fast meet" apart from "runners got fitter by November," because each meet happens on exactly one date. Model B fixes this by sharing a factor across venues used twice (Middlebury ×2, Wickham Park ×2, Carleton ×2, Wainwright ×2, Hamilton ×3) and evolving a global improvement rate.
2. **Correlated genes slow the GA.** In Model B, the improvement rate trades off against many course genes at once. Per-gene Gaussian mutation struggles to move along that diagonal, so the GA stops slightly short of the optimum. Ideas: CMA-ES (learns correlations), or a bigger σ for that gene.
3. **Workouts aren't races.** The Bates Regional Preview (Sept 5) first came out about 7% "slow," but Bates ran it as a tempo. Including it also doubled the estimated season improvement (0.4% vs 0.2% per week). The model can only learn about courses from real race efforts, so I left that meet out.
4. **Scraping.** TFRRS tables mix team-score and individual tables. Distances come from headings ("(3.34k)"). Names have odd whitespace.

## Next steps
- [ ] Compare rankings with LACCTiC (Spearman rank correlation)
- [ ] Robust fitness + compare GA vs. least squares when they disagree
- [ ] Per-gender factors? Per-runner improvement slopes?
- [ ] Expand beyond NESCAC/MIT/WPI (all New England D3)
- [ ] Hyperparameter study: population size, mutation σ, tournament size

## Run it
```bash
pip install -r requirements.txt
python src/load_data.py     # tidy table -> data/results_long.csv
python src/xc_ea.py         # GA (both models), figures/, results/  (~7 s)
python src/scrape_tfrrs.py  # optional: re-scrape TFRRS (be polite)
```

## Files
| Path | What |
|---|---|
| `src/scrape_tfrrs.py` | TFRRS scraper (team pages → meets → individual results) |
| `src/load_data.py` | parse, Riegel standardization, venue mapping |
| `src/xc_ea.py` | DEAP GA, exact check, plots, rankings |
| `data/` | raw compact scrape, meet metadata, tidy CSV |
| `results/` | course factors, GA logs, rankings, summary |
| `figures/` | plots |
| `.github/workflows/run-ga.yml` | GitHub Actions: reruns the GA on every push and commits fresh `figures/` + `results/` |

## References
* Riegel, P. S. (1981). Athletic records and human endurance. *American Scientist*, 69(3), 285–290. [JSTOR](https://www.jstor.org/stable/27850427)
* Fortin et al. (2012). DEAP: Evolutionary algorithms made easy. *JMLR* 13. [docs](https://deap.readthedocs.io)
* TFRRS: https://www.tfrrs.org/ · LACCTiC: https://www.lacctic.com/

## GenAI disclosure (draft)
Claude (Anthropic) was used to scrape the data, draft all code, make the figures, and write this README draft. I still need to review and verify the code, rewrite the README text in my own words, and check every citation.
