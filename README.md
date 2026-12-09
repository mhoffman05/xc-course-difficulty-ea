# Max Hoffman DCS 340 Project #3: Evolving Cross-Country Course Difficulty

**Live project site:** https://mhoffman05.github.io/xc-course-difficulty-ea/ · **Portfolio:** https://mhoffman05.github.io/

> [YOUR WORDS: 2–3 sentences on why you picked this. You run XC for Bates, LACCTiC was made by an alum of your high school who ran at Williams, and you've always wondered whether a time at one course "counts" as much as a time at another.]

## The question

Cross-country times aren't directly comparable. Courses differ in hills, footing, turns and weather, and some are short or long. So a 25:00 8k at one meet isn't the same as a 25:00 at another.

**Can a genetic algorithm learn a difficulty factor for every course, so runners from different meets can be ranked on one course-neutral scale?**

## The data

* Source: [TFRRS](https://www.tfrrs.org/), the 2026 fall season, scraped Nov 30, 2026.
* Runners from the 11 NESCAC teams plus MIT and WPI who raced at least twice: **529 runners, 2,375 results, 60 races, 28 meets** (mostly New England, plus Lehigh, Hamilton/Geneseo/RPI in New York, and Carleton for Running of the Cows and NCAAs).
* Left out: the Bates Regional Preview (Sept 5). Bates ran it as a tempo workout, not a race, so it would make that course look about 7% slower than it is (see `EXCLUDE_MEETS` in `src/load_data.py`).

## How it works (walkthrough)

### Step 1: put every race on the same distance

D3 men race 8k and women race 6k, but early-season meets can be 4k, 5k or 6k. I use Riegel's time–distance formula to convert every time to the standard distance:

```
T_standard = T_actual × (D_standard / D_actual) ^ 1.06
```

Example: a 15:00 5k becomes 15:00 × (8000/5000)^1.06 ≈ 24:41 for 8k. The 1.06 exponent is Riegel's "fatigue factor": you slow down a little as races get longer.

### Step 2: give every course a difficulty factor

Each course gets a factor *f*. A factor of 1.03 means the course runs 3% slow. To adjust a time, divide by the factor:

```
adjusted time = standardized time / f
```

If the factors are right, a runner's adjusted times should be about the same from meet to meet. That's the idea the whole project is built on.

### Step 3: let a genetic algorithm search for the factors

| EC concept | In this project |
|---|---|
| Representation | Real-valued. One gene per course: log(*f*). 27 genes in Model A. |
| Population | 300 individuals. Each one is a complete guess at every course's factor. |
| Fitness (minimize) | Apply the guess to every race, then measure how much each runner's adjusted times vary around that runner's own average (RMS %). |
| Parent selection | Tournament selection, size 3 |
| Crossover | Blend crossover (`cxBlend`, α = 0.3), probability 0.6 |
| Mutation | Gaussian (`mutGaussian`, σ = 0.01), about 2 genes per mutated individual, probability 0.35 |
| Survivor selection | Generational: offspring replace the whole population |
| Keeping the best | A Hall of Fame archive stores the best individual ever found |
| Run length | 250 generations (DEAP `eaSimple`), seed 340 |
| Anchor | The NESCAC Championship course (Middlebury) is fixed at *f* = 1.000 |

**Why log(*f*)?** Logs turn "divide by the factor" into "subtract a number," which makes the fitness simple and makes 3% slow and 3% fast symmetric.

**Why an anchor?** If you multiply every factor by the same number, every runner's times shift together and the fitness doesn't change. Fixing one course gives a single answer and makes every factor easy to read: "X% slower than NESCACs."

**A tiny example of the fitness.** A runner runs 25:00 at Course A and 25:45 at Course B, a 3% difference. If a guess says both courses are neutral, that runner looks inconsistent (bad fitness). If the guess says Course B is 3% slow, both adjusted times become 25:00 (good fitness). The GA searches for the guess that makes all 529 runners look consistent at once.

> [YOUR WORDS: one or two sentences connecting this to class, e.g. how this compares to the GAs we built earlier in the semester, or what "fitness landscape" means here.]

## Three models

| Model | Genes | What it adds | Fitness |
|---|---|---|---|
| A | 27 (one per meet) | The basic model | Consistency (RMS %) |
| B | 23 (one per venue + 1 improvement rate) | Runners get fitter over the season | Consistency (RMS %) |
| C | 28 (27 courses + 1 recency half-life) | Recent races count more ("current form") | How well earlier races predict each runner's next race |

**Model B: separating "fast course" from "fitter runners."** Every meet happens on one date. If every meet gets its own factor, a meet's factor soaks up any improvement, so the model can't learn how much runners improve. Model B shares one factor for courses raced twice (Middlebury, Wickham Park, Carleton, Hamilton, Wainwright) and adds one gene for weekly improvement.

**Model C: fixing late-season improvers.** A season average counts September the same as NCAAs. Model C adds a "half-life" gene: the number of weeks it takes for an old race to count half as much. The fitness asks how well a runner's earlier races, weighted by that half-life, predict their next race.

## Results

| | No adjustment | Model A | Model B | Model C |
|---|---|---|---|---|
| Spread of a runner's times (RMS %) | 2.76% | **1.88%** | 1.97% | – |
| GA vs exact least-squares answer (largest factor gap) | – | 0.0023 | 0.0054 | no exact answer |
| Learned improvement | – | – | about 0.2% per week | – |
| Evolved half-life | – | – | – | about 1.5 weeks |
| Next-race prediction error | – | 2.37% | – | **2.28%** |

![Fitness over generations](figures/fitness_over_generations.png)

**How to read it:** generations go across, fitness (how inconsistent runners' times are) goes up. The gray line is no course adjustment. Solid lines are the best individual each generation, dashed lines the population median. The population converges in about 40 generations. Dotted lines mark the exact best answer.

![Same runner, different courses](figures/before_after_runners.png)

**How to read it:** each panel is one runner's season. Gray is raw (distance-corrected) times, blue is course-adjusted. Nate Roberts' raw time at NE Regionals (11/14) looks about a minute faster than his NCAA race a week later. After adjusting for the course, the gap shrinks to about 30 seconds, because that course ran fast.

![Course factors](figures/course_factors_A.png)

**How to read it:** each bar is a meet's evolved factor. Orange is slower than NESCACs, blue is faster. The black ticks are the exact least-squares answer, and the GA's bars land on them. Slowest: Aldrich at Middlebury (+3%) and Ken O'Brien. Fastest: CCSU (−6%).

![Rankings](figures/rankings_top15.png)

The full rankings (season average and current form) are searchable on the [project site](https://mhoffman05.github.io/xc-course-difficulty-ea/#rankings) and saved in `results/`.

## Checking the GA: "Is this like evolving weights for a best-fit function?"

That was my professor's question on my proposal, and the answer is yes. With the consistency fitness, the problem is a regression:

```
log(time) = runner ability + course difficulty + error
```

That has an exact least-squares solution (`least_squares()` in `src/xc_ea.py`), so I use it to check that my GA works. In Model A the GA matches it to within 0.0023. The GA becomes the better tool once the fitness has no exact formula. Model C is an example: the half-life sits inside the weights, so least squares can't solve it and the GA has to search.

> [YOUR WORDS: connect this to the classical optimization module (1D/2D/4D optimization notebooks). When does a closed-form or gradient method beat a GA, and when doesn't it?]

## What surprised me

> [YOUR WORDS: this section is where your voice matters most. Ideas: (1) leaving the Bates Preview tempo in made it look 7% slow and doubled the improvement estimate; TFRRS can't tell a workout from a race. (2) Charlotte Crum was 14th at NCAAs but drops in Model C because her regional adjusts to an average time. (3) Morgan Eigel jumps from 12th to 5th in Model C.]

## Challenges

1. **Fast course vs. fitter runner.** Each meet happens on one date, so they look the same in the data. Shared venue factors (Model B) help.
2. **Correlated genes.** In Model B the improvement gene trades off against every course gene. Mutating one gene at a time struggles to move along that diagonal, so the GA stops slightly short of the exact answer. CMA-ES, which learns correlations between genes, might do better.
3. **Workouts aren't races.** I had to remove a meet my own team ran as a tempo.
4. **Scraping.** TFRRS pages mix team-score and individual tables, distances hide in headings like "(4.34k)", and names have odd spacing.

## Connections to the rest of the course

* **Project II (NSGA-II):** there I used random parent selection and NSGA-II's elitist (μ+λ) survivor selection. Here I used tournament selection and generational replacement with a Hall of Fame archive.
* **Next step that ties back to Project II:** treat consistency and next-race prediction as two objectives and find the Pareto front between them with NSGA-II.

> [YOUR WORDS: anything else from class discussions this connects to.]

## Next steps

- [ ] Compare my rankings with LACCTiC's (Spearman rank correlation)
- [ ] A robust fitness that ignores bad days (Huber or trimmed loss)
- [ ] Expand to all New England D3 teams
- [ ] Parameter study: population size, mutation σ, tournament size

## Repo navigation

| Path | What it is |
|---|---|
| `src/scrape_tfrrs.py` | Scraper: team pages → meet pages → individual results tables |
| `src/load_data.py` | Parses the data, applies Riegel, drops the excluded meet, maps venues |
| `src/xc_ea.py` | The GA (Models A, B, C), the least-squares check, figures and rankings |
| `data/tfrrs_2026_compact.txt` | The scraped results |
| `data/meets_2026.csv` | Meet dates and venues |
| `results/` | Course factors, GA logs, rankings (`rankings_modelA.csv`, `rankings_modelC.csv`), `summary.json` |
| `figures/` | The plots above |
| `index.html` | The project website (GitHub Pages) |
| `.github/workflows/run-ga.yml` | Reruns the GA on every push and commits fresh `figures/` and `results/` |

## Run it yourself

```bash
pip install -r requirements.txt
python src/load_data.py     # tidy table -> data/results_long.csv
python src/xc_ea.py         # all three models, figures/, results/  (~15 s)
python src/scrape_tfrrs.py  # optional: re-scrape TFRRS (be polite)
```

To leave out another meet, add its TFRRS meet ID to `EXCLUDE_MEETS` in `src/load_data.py`.

## Resources I used

* Riegel, P. S. (1981). Athletic records and human endurance. *American Scientist*, 69(3), 285–290. [JSTOR](https://www.jstor.org/stable/27850427)
* Fortin, F.-A., De Rainville, F.-M., Gardner, M.-A., Parizeau, M., & Gagné, C. (2012). DEAP: Evolutionary algorithms made easy. *Journal of Machine Learning Research*, 13, 2171–2175. [DEAP docs](https://deap.readthedocs.io)
* DEAP documentation for [`eaSimple`](https://deap.readthedocs.io/en/master/api/algo.html#deap.algorithms.eaSimple) and the [operators](https://deap.readthedocs.io/en/master/api/tools.html) (`selTournament`, `cxBlend`, `mutGaussian`)
* Eiben & Smith, *Introduction to Evolutionary Computing* (real-valued representation and operators)
* [LACCTiC](https://www.lacctic.com/) (inspiration) and [TFRRS](https://www.tfrrs.org/) (data)

> [YOUR WORDS: add any class notebooks, videos or DataCamp courses you used, with links.]

## GenAI use

> [YOUR WORDS: describe how you used Claude, in your own words. Facts: Claude scraped the data through the browser, drafted the Python code and comments, made the figures and the project website, drafted this README, set up the GitHub Actions workflow, and explained the code. You chose the topic and the question, decided to exclude the tempo meet, asked for the late-season fix, reviewed the results, and did the final edits on this README and the website.]
