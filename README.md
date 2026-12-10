# Max Hoffman DCS 340 Project 3: Evolving Cross-Country Course Difficulty Ranking System (Inspired by LACCTiC)

**Live site link:** https://mhoffman05.github.io/xc-course-difficulty-ea/ · **Portfolio link:** https://mhoffman05.github.io/

I picked this project because I'm a runner at Bates, and an alum from my high school who also ran at Williams created a website called LACCTiC, which stands for Logarithmically Adjusted Cross Country Time Comparisons. I was wondering how a numerical optimization method might compare with an evolutionary algorithm for calculating cross-country ratings, and I wanted to try it out. 

Main question of project:

Cross-country times aren't easily comparable because courses differ in hills, surface, and weather on the day. They might even be shorter or longer than the regulation 8k for Division III- a 25:00 8k at one meet isn't the same as a 25:00 at another.

** My test will be: can a genetic algorithm develop a difficulty factor for every course using each course's difficulty factor as a genome so runners from different meets can be ranked against one another and across a season? Then I'll use the NESCAC champ race as a baseline because it had the most runners in the sample go head-to-head. **

## The data

* Source: [TFRRS](https://www.tfrrs.org/), 2026 fall season, scraped on Nov 30, 2026.
* 
* Runners from the 11 NESCAC teams plus MIT and WPI. Sample is 529 runners, 2,375 results, 60 races, 28 meets (mostly New England, plus Lehigh, Hamilton/Geneseo/RPI in New York, and Carleton for Running of the Cows and NCAAs).
* Left out: the Bates Regional Preview (Sept 5) because Bates ran it as a tempo workout and not a race, so it would make that course look about 7% slower than it is (see `EXCLUDE_MEETS` in `src/load_data.py`).

## How it works (walkthrough)

### Step 1: put every race on the same distance

D3 men race 8k, and women race 6k, but early-season meets can occasionally be 4k, 5k, or 6k. I used Riegel's time–distance formula with the 1.06 exponent because we aren't in the elite category of runners who use 1.08:

```
T_standard = T_actual × (D_standard / D_actual) ^ 1.06
```

Example: a 15:00 5k becomes 15:00 × (8000/5000)^1.06 ≈ 24:41 for 8k. The 1.06 exponent is Riegel's "fatigue factor": you slow down as races get longer.

### Step 2: give every course a difficulty factor

Each course also gets a factor *f*, like Riegel. A factor of 1.03 means the course runs 3% slow. To adjust a time, divide by the factor:

```
adjusted time = standardized time / f
```

If the factors are right, a runner's adjusted times should be approximately the same from meet to meet (although we will account for fitness increase across a season in a later model). That's the idea the whole project is built on.

### Step 3: let a GA search for the factors

| EC concept | In this project |
|---|---|
| Representation | Real-valued. One gene per course stores as log(*f*). and 27 genes in Model A- will be 28 genes with half life gene for model C. |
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

This system works like the GAs we've worked with this semester, but here each gene is a continuous value, not a discrete one, and the fitness landscape represents combinations of course-difficulty factors, including hills/surface/weather. The GA can estimate course difficulty without actually knowing anything about the specific factors by comparing runners against one another.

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

**How to read it:** Generations go across; fitness (how inconsistent runners' times are) goes up. The gray line is no course adjustment. Solid lines are the best individual each generation; dashed lines are the population median. The population converges in about 40 generations. Dotted lines mark the exact best answer.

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

That has an exact least-squares solution (`least_squares()` in `src/xc_ea.py`), so I use it to check that my GA works. In Model A, the GA matches it to within 0.0023. The GA becomes the better tool once the fitness has no exact formula. Model C is an example: the half-life sits inside the weights, so least squares can't solve it, and the GA has to search.

This connects to the classical optimization module from project 1 because, in models A/B, least squares regression makes more sense since we can calculate the optimal solution. I wanted to see if an EA can arrive at the same solution without solving for it. Model C shows that evolutionary computing can be useful when we have additional parameters and the problem becomes too complicated for a closed-form solution.

## What surprised me

I was surprised by the discrepancies between these rankings and actual NCAA finishes. Several people seemed to have races that fit their level but still ran significantly above/below their ranking within the region. This raises the question of random day-to-day variation in runners between races. Does this sort of system of equilibrating courses even work?

## Challenges

1. **Fast course vs. fitter runner.** Each meet happens on one date, so they look the same in the data. Shared venue factors (Model B) help.
2. **Correlated genes.** In Model B the improvement gene trades off against every course gene. Mutating one gene at a time struggles to move along that diagonal, so the GA stops slightly short of the exact answer. CMA-ES, which learns correlations between genes, might do better.
3. **Workouts aren't races.** I had to remove a meet my own team ran as a tempo.
4. **Scraping.** TFRRS pages mix team-score and individual tables, distances hide in headings like "(4.34k)", and names have odd spacing.

## Connections to the rest of the course

* **Project II (NSGA-II):** there I used random parent selection and NSGA-II's elitist (μ+λ) survivor selection. Here I used tournament selection and generational replacement with a Hall of Fame archive.
* **Next step that ties back to Project II:** treat consistency and next-race prediction as two objectives and find the Pareto front between them with NSGA-II.

All three models try to solve a similar problem, but changing the genes (what they represent) and how fitness is evaluated changes what the results mean. We covered this idea in class- fitness parameters matter. EX: Model A rewards consistency and Model C rewards predictive accuracy. In my Project 2 on multi-objective evolution, the two objectives might conflict. I wonder what would happen if I used NSGA-II to explore trade-offs between rating courses and predicting future performances. LACCTiC does both of these in the current version.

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

## Code walkthrough: what each part of the code does

*Drafted with Claude as a study guide for me. I'm reviewing and rewriting it in my own words.*

### `src/load_data.py`: from scraped text to a table

1. **`load()`** reads `data/tfrrs_2026_compact.txt`. Each line is one runner and their results (race number : time in tenths of a second). It builds a table where **one row = one runner in one race**.
2. It adds each meet's date and name from `data/meets_2026.csv`.
3. It **drops the excluded meet** (`EXCLUDE_MEETS`, the Bates Preview tempo) and drops runners with fewer than 2 races, since one race says nothing about consistency.
4. **Riegel:** `std_seconds = seconds × (standard distance / actual distance) ^ 1.06` puts every time at 8k (men) or 6k (women).
5. **`week`** = weeks since the first meet. Model B uses it for "runners get fitter."
6. **`venue`** gives meets on the same course the same name (`SHARED_VENUES`), so Model B can share one factor per course.

### `src/xc_ea.py`: the genetic algorithm

**Settings at the top:** `POP = 300` individuals, `NGEN = 250` generations, `CXPB = 0.6` crossover chance, `MUTPB = 0.35` mutation chance, `SEED = 340` so every run is the same. `ANCHOR_MEET` is NESCACs, fixed at factor 1.

**`class Problem`** holds the data as numpy arrays so the fitness is fast.
- `self.y` = log of each standardized time. Logs make "divide by the factor" into "subtract a number."
- `self.ath_codes` = each runner turned into a number (`pd.factorize`), so numpy can group by runner.
- `self.grp_codes` = which course (gene) each result belongs to. The anchor gets -1, so it is always 0.
- **`unpack(genome)`** turns the list of genes into course log-factors (plus the improvement rate in Model B). This is the genotype → phenotype step.
- **`residuals(genome)`** subtracts each course's log-factor from every time, finds each runner's average adjusted time (`np.bincount`), and returns how far each race is from that runner's own average.
- **`rms_pct(genome)` = the fitness.** The root-mean-square of those differences, as a percent. Lower = runners look more consistent = better factors.
- **`least_squares()`** solves the same problem exactly with linear algebra (`np.linalg.lstsq`). Used only to check that the GA found the real best answer.

**`creator.create(...)`** tells DEAP that fitness is one number to **minimize** (`weights=(-1.0,)`) and that an individual is a list of genes.

**`run_ga(prob)`** builds the GA with DEAP's `Toolbox`:
- `individual` / `population`: 300 random guesses, each gene between -0.20 and 0.20 (about ±22%)
- `evaluate`: the fitness above
- `mate` = `cxBlend`: each child gene is a random mix of the two parents' genes (can land a bit outside them)
- `mutate` = `mutGaussian`: adds small random noise (σ = 0.01, about 1%) to about 2 genes
- `select` = `selTournament`: pick 3 at random, the best one becomes a parent
- `HallOfFame(1)`: remembers the best individual ever found (it is not copied back into the population)
- `eaSimple` runs the loop: select parents → crossover/mutate → evaluate → offspring replace the whole population → repeat 250 times. It returns the best individual and a log of min/avg/median fitness per generation.

**`class RecencyProblem` (Model C)** asks a different question: can a runner's earlier races predict their next one?
- It lists every (later race, earlier race) pair for each runner.
- The last gene is log2 of the **half-life**: a race that many weeks old counts half as much (`w = 0.5 ** (weeks apart / half-life)`).
- **`pred_error_pct`** = the fitness: the weighted average of earlier adjusted times is the prediction. The error is RMS % between prediction and actual. No exact formula exists, so only the GA can solve it.
- **`run_ga_recency`** is the same GA with this fitness and 300 generations.

**Outputs:**
- `factor_table`: each course's factor from the GA next to the exact answer
- `rankings`: each runner's average adjusted time on a NESCAC-equivalent course (Model A)
- `rankings_current_form`: the same with recent races weighted more (Model C)
- The `plot_*` functions make the four figures above.

**`main()`** runs everything in order: load data → Models A and B → check against least squares → save factors and logs → figures → rankings → Model C → `results/summary.json`.

### `src/scrape_tfrrs.py`

Downloads the team pages from TFRRS, finds each meet, and saves the individual results tables into the compact text file. You only need it to refresh the data.

## Run it yourself

```bash
pip install -r requirements.txt
python src/load_data.py     # tidy table -> data/results_long.csv
python src/xc_ea.py         # all three models, figures/, results/  (~15 s)
python src/scrape_tfrrs.py  # optional: re-scrape TFRRS (be polite)
```

To leave out another meet, add its TFRRS meet ID to `EXCLUDE_MEETS` in `src/load_data.py`.

## Resources I used (found on own)

* Riegel, P. S. (1981). Athletic records and human endurance. *American Scientist*, 69(3), 285–290. [JSTOR](https://www.jstor.org/stable/27850427)
* Fortin, F.-A., De Rainville, F.-M., Gardner, M.-A., Parizeau, M., & Gagné, C. (2012). DEAP: Evolutionary algorithms made easy. *Journal of Machine Learning Research*, 13, 2171–2175. [DEAP docs](https://deap.readthedocs.io)
* DEAP documentation for [`eaSimple`](https://deap.readthedocs.io/en/master/api/algo.html#deap.algorithms.eaSimple) and the [operators](https://deap.readthedocs.io/en/master/api/tools.html) (`selTournament`, `cxBlend`, `mutGaussian`)
* Eiben & Smith, *Introduction to Evolutionary Computing* (real-valued representation and operators)
* [LACCTiC](https://www.lacctic.com/) (inspiration) and [TFRRS](https://www.tfrrs.org/) (data)

## Learning resources (to understand the code)

*Links I'm using to study the code. Checked that they open on Dec 9, 2026.*

DataCamp on GA/Optimization/NumPY/Pandas/matplot:
* [Genetic Algorithm: Complete Guide With Python Implementation](https://www.datacamp.com/tutorial/genetic-algorithm-python): selection, crossover and mutation in Python
* [Introduction to Optimization in Python](https://www.datacamp.com/courses/introduction-to-optimization-in-python): classical optimization, to compare with the GA
* [Introduction to NumPy](https://www.datacamp.com/courses/introduction-to-numpy): the arrays the fitness function uses
* [Data Manipulation with pandas](https://www.datacamp.com/courses/data-manipulation-with-pandas): `load_data.py` (merge, groupby, filtering)
* [Introduction to Data Visualization with Matplotlib](https://www.datacamp.com/courses/introduction-to-data-visualization-with-matplotlib): the figures

DEAP:
* [Overview](https://deap.readthedocs.io/en/master/overview.html): how a DEAP program fits together
* [Creating Types](https://deap.readthedocs.io/en/master/tutorials/basic/part1.html): `creator`, `FitnessMin`, `Individual`
* [Operators and Algorithms](https://deap.readthedocs.io/en/master/tutorials/basic/part2.html): `Toolbox`, `register`
* [`eaSimple`](https://deap.readthedocs.io/en/master/api/algo.html#deap.algorithms.eaSimple): the main loop
* [`selTournament`](https://deap.readthedocs.io/en/master/api/tools.html#deap.tools.selTournament), [`cxBlend`](https://deap.readthedocs.io/en/master/api/tools.html#deap.tools.cxBlend), [`mutGaussian`](https://deap.readthedocs.io/en/master/api/tools.html#deap.tools.mutGaussian), [`HallOfFame`](https://deap.readthedocs.io/en/master/api/tools.html#deap.tools.HallOfFame)

NumPy / pandas libraries:
* [`numpy.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html): the exact least-squares check
* [`numpy.bincount`](https://numpy.org/doc/stable/reference/generated/numpy.bincount.html): per-runner averages in the fitness
* [`pandas.factorize`](https://pandas.pydata.org/docs/reference/api/pandas.factorize.html): runner names to numbers

Concepts:
* [Fixed effects model](https://en.wikipedia.org/wiki/Fixed_effects_model): the "runner ability + course difficulty" model behind the least-squares check
* [Identifiability](https://en.wikipedia.org/wiki/Identifiability): why one course has to be fixed at 1 and why Model B shares venues
* [Exponential smoothing](https://en.wikipedia.org/wiki/Exponential_smoothing): the idea behind Model C's half-life weights
* [Forecasting: Principles and Practice, ch. 5 (time series cross-validation, 5.10)](https://otexts.com/fpp3/tscv.html): predicting each race only from earlier races
* Eiben & Smith, [*Introduction to Evolutionary Computing*](https://link.springer.com/book/10.1007/978-3-662-44874-8) (2nd ed., 2015): the general EA scheme and operators

## GenAI use

I used Claude to scrape the data from TFRRS and to draft the Python code because it was too advanced for me to understand and write on my own. I also used Claude to draft the website and link it to my portfolio site. I wrote the README.md myself after Claude made an outline because the rubric allowed it. I chose the topic and question based on my personal background, and I decided to exclude the tempo meet. I also had to troubleshoot the late-season fix because runners get fitter throughout a season, and I reviewed the draft and final results. However, I relied on Claude a lot for the code so I had to figure out how everything worked afterward.
I also used AI to help find relevant links so that I could understand the code better.
