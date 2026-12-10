"""
xc_ea.py — Evolving cross-country course difficulty factors with a genetic algorithm
===================================================================================

THE IDEA (in plain words)
-------------------------
A 25:00 8k at a hilly course might be a better run than a 24:30 on a flat one.
Each course (and each race day) gets a "difficulty factor" f:

        adjusted time = Riegel-standardized time / f

f = 1.03 means "this course runs 3% slow." If the factors are right, a runner's
adjusted times should be about the same at every meet. So we let a genetic
algorithm (GA) search for the set of factors that makes every runner's adjusted
times as CONSISTENT as possible.

EVOLUTIONARY COMPUTING MAPPING
------------------------------
(Class connection: this follows the general EC scheme from class / Eiben & Smith
 ch. 3: representation -> population -> evaluate fitness -> parent selection ->
 recombination + mutation -> survivor selection -> repeat until termination.)
  * Individual / genome : a list of real numbers, one log-difficulty per course
                          (Model B adds one extra gene: weekly fitness improvement)
                          -> a real-valued representation, not a bit string
  * Population          : 300 candidate sets of course factors
  * Fitness             : RMS spread (in %) of each athlete's adjusted times
                          around that athlete's own average  -> MINIMIZE
  * Parent selection    : tournament (size 3)
  * Crossover           : blend crossover (cxBlend) — child genes are mixes of parents
  * Mutation            : Gaussian nudges to a few genes
  * Survivor selection  : generational: eaSimple replaces the whole population
                          with the offspring every generation (no elitism)
  * Hall of Fame        : an archive that remembers the best individual ever
                          seen. It is NOT put back into the population, so it
                          records the best answer but does not steer the search.
  * Termination         : a fixed budget of 250 generations (300 for Model C)

  Anchor: the NESCAC Championship course (Middlebury) is fixed at f = 1.000, so
  every other factor reads as "% slower/faster than NESCACs". Without an anchor
  the problem has no unique answer (scaling ALL factors by 2 changes nothing).

TWO MODELS
----------
  Model A  — one factor per MEET (course + that day's weather/footing).
  Model B  — one factor per VENUE + a season-long improvement rate g (%/week).
             (challenge goal). If every meet has its own factor, a "fast meet"
             and "late-season fitness" look identical, so g can't be learned.
             Venues used twice (Middlebury, Wickham Park, Carleton, Wainwright,
             Hamilton) break that tie.

CHECKING THE GA
---------------
This particular fitness function (squared error in log-time) has an exact
least-squares answer, so we compute it with numpy and confirm the GA finds it.
That is the "is my EA actually working?" sanity check. The GA's value is that the
fitness function can be swapped for something without a closed form (robust
losses, rank-based fitness, per-athlete improvement curves, ...).

Run:  python src/xc_ea.py           (from the project root)
"""
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from deap import algorithms, base, creator, tools

sys.path.insert(0, str(Path(__file__).parent))
from load_data import ROOT, fmt_time, load

FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

ANCHOR_MEET = "28639"            # NESCAC Championship @ Middlebury
# A GA is stochastic: different random seeds give (slightly) different runs.
# Fixing the seed makes every run reproducible, so the figures on the website
# match the code exactly.
SEED = 340 # !! lines 85-95 are the GA settings
# Hyperparameters (class connection: these are the "knobs" of an EA).
#   POP   = population size: more individuals = more exploration, slower runs
#   NGEN  = number of generations (the termination condition)
#   CXPB  = chance a pair of parents is recombined with crossover
#   MUTPB = chance an individual is mutated
POP, NGEN, CXPB, MUTPB = 300, 250, 0.6, 0.35
GENE_RANGE = 0.20                # log-factors start in [-0.20, 0.20]  (~ ±22%)

# palette (validated reference categorical slots 1 & 2; neutral inks)
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.titleweight": "bold", "axes.titlecolor": INK,
})


# ---------------------------------------------------------------------------
# 1. Data -> numpy arrays the fitness function can chew through quickly
# ---------------------------------------------------------------------------
# Why log times? Course factors are multiplicative (adjusted = time / f). Taking
# logs turns that into subtraction: log(adjusted) = log(time) - log(f). The genes
# are log(f), so a gene of 0 means f = 1 (same as NESCACs) and +0.03 means about
# 3% slower. Working in logs also makes "1% slower" mean the same thing for a
# 24-minute runner and a 30-minute runner.
class Problem:  # the problem for Models A and B (data + fitness) -- !! this turns the data into arrays and defines the fitness
    def __init__(self, df: pd.DataFrame, group_col: str, learn_improvement: bool):  # group_col: 'meet_name' (A) or 'venue' (B)
        self.df = df  # the full results table
        self.learn_improvement = learn_improvement  # True only for Model B (adds the improvement gene)
        self.group_col = group_col  # remember which column defines a 'course'
        self.y = np.log(df["std_seconds"].to_numpy())  # log std time
        self.week = df["week"].to_numpy()  # weeks into the season for every result
        # factorize turns each athlete name into an integer code (0, 1, 2, ...)
        # so numpy can group results by athlete quickly (see np.bincount below)
        self.ath_codes, self.athletes = pd.factorize(df["athlete"])
        self.n_ath = len(self.athletes)  # number of runners (529)
        self.ath_counts = np.bincount(self.ath_codes)  # how many races each runner has

        anchor_group = df.loc[df.meet_id == ANCHOR_MEET, group_col].iloc[0]  # the NESCAC course name (the anchor)
        groups = sorted(set(df[group_col]) - {anchor_group})  # every other course, sorted: one gene each
        self.groups = groups  # save the gene order (gene i = groups[i])
        self.anchor_group = anchor_group  # save the anchor's name for the output table
        gidx = {g: i for i, g in enumerate(groups)}  # course name -> gene number
        # -1 = anchor (log-factor fixed at 0)
        self.grp_codes = df[group_col].map(lambda g: gidx.get(g, -1)).to_numpy()  # for each result: which gene its course uses (-1 = anchor)
        self.n_genes = len(groups) + (1 if learn_improvement else 0)  # genome length: courses (+1 improvement gene in B)

    # Genotype -> phenotype (class connection): the genome is just a list of
    # numbers; unpack() decodes it into what the numbers MEAN (one log course
    # factor per meet/venue, plus the improvement rate for Model B).
    def unpack(self, genome):
        g = np.asarray(genome)  # the genome (a list) as a numpy array
        logf = np.append(g[:len(self.groups)], 0.0)  # course genes + a 0 for the anchor; logf[-1] is used when grp_code = -1
        rate = g[-1] if self.learn_improvement else 0.0  # Model B: last gene = improvement per week; A: none
        return logf, rate  # hand back the decoded genome

    def residuals(self, genome):
        """log adjusted time minus that athlete's own mean."""
        logf, rate = self.unpack(genome)  # decode the genome
        # adjusted = std / f, and remove fitness gained since week 0
        adj = self.y - logf[self.grp_codes] + rate * self.week  # log time - course log-factor (+ fitness gained since week 0)
        # np.bincount with weights sums adj for each athlete code; dividing by
        # the number of races gives every athlete's own average adjusted time
        ath_mean = np.bincount(self.ath_codes, adj) / self.ath_counts  # each runner's average adjusted log time
        return adj - ath_mean[self.ath_codes], ath_mean  # how far each race is from that runner's own average

    # THE FITNESS FUNCTION (class connection: the objective the EA minimizes).
    # Root-mean-square of the residuals, reported as a percent. Lower = each
    # runner's adjusted times agree better = the course factors explain more.
    def rms_pct(self, genome):
        r, _ = self.residuals(genome)  # the residuals for this genome
        # correct for degrees of freedom so the number reads like a std. dev.
        # (same idea as Bessel's n-1 correction: each athlete's mean was
        # estimated from their own races, which uses up one data point each)
        dof = len(r) - self.n_ath  # results minus one estimated average per runner
        return 100 * np.sqrt((r ** 2).sum() / dof)  # RMS of the residuals, as a percent = THE FITNESS

    def baseline_rms(self):  # fitness with no course adjustment at all
        return self.rms_pct(np.zeros(self.n_genes))  # all genes 0 = every factor is 1 (the 2.76% baseline)

    # Exact answer for checking the GA (two-way fixed-effects least squares)
    # Class connection: classical optimization vs. evolutionary search. This
    # fitness is a sum of squares that is linear in the genes, so linear algebra
    # can solve it in one step. Comparing the GA's answer to this one is how we
    # know the GA converged to the true optimum and not just a decent guess.
    # X has one column per athlete (their personal average) and one per course
    # (its log factor); lstsq finds the column weights that best fit log time.
    def least_squares(self):
        n = len(self.y)  # number of results (2,375)
        X = np.zeros((n, self.n_ath + self.n_genes))  # one row per result; columns = runners + courses
        X[np.arange(n), self.ath_codes] = 1.0  # a 1 in the column of the runner who ran it
        mask = self.grp_codes >= 0  # results not at the anchor course
        X[np.arange(n)[mask], self.n_ath + self.grp_codes[mask]] = 1.0  # a 1 in the column of that result's course
        if self.learn_improvement:  # Model B only:
            X[:, -1] = -self.week  # last column = weeks, for the improvement rate
        beta, *_ = np.linalg.lstsq(X, self.y, rcond=None)  # solve for the best column weights exactly
        return beta[self.n_ath:]  # keep only the course (and rate) weights = exact genes


# ---------------------------------------------------------------------------
# 2. The genetic algorithm (DEAP)
# ---------------------------------------------------------------------------
# DEAP's creator builds new classes: weights=(-1.0,) means ONE objective that we
# want to MINIMIZE (a positive weight would mean maximize). An Individual is a
# plain Python list of genes with a fitness attached.
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))  # fitness class: one objective, MINIMIZE it (weight -1)
creator.create("Individual", list, fitness=creator.FitnessMin)  # an individual = a list of genes with a fitness


def run_ga(prob: Problem, seed=SEED):  # the GA for Models A and B
    random.seed(seed)  # fixed seed -> same run every time
    np.random.seed(seed)  # numpy's random numbers fixed too
    tb = base.Toolbox()  # DEAP's toolbox: holds the operators by name

    def make_gene(i):  # make the starting value for gene number i
        if prob.learn_improvement and i == prob.n_genes - 1:  # Model B's improvement gene...
            return random.uniform(-0.01, 0.01)            # ±1%/week
        return random.uniform(-GENE_RANGE, GENE_RANGE)  # course genes start between -0.20 and 0.20

    # The Toolbox is DEAP's "menu" of operators that eaSimple will call by name.
    # Initialization: random genomes spread across the allowed range, so the
    # starting population covers many different guesses (exploration).
    tb.register("individual", lambda: creator.Individual(  # one random individual:
        [make_gene(i) for i in range(prob.n_genes)]))  # ...a value for every gene
    tb.register("population", tools.initRepeat, list, tb.individual)  # a population = many individuals
    # DEAP fitness values are tuples, even with a single objective, hence (x,)
    tb.register("evaluate", lambda ind: (prob.rms_pct(ind),))  # fitness = rms_pct (a tuple, DEAP needs that)
    # Recombination: blend crossover (BLX-alpha, Eshelman & Schaffer 1993). Each
    # child gene is drawn between the two parents' genes, extended by alpha=0.3
    # of their gap on each side, so children can land slightly outside the
    # parents too. A standard crossover for real-valued genomes.
    tb.register("mate", tools.cxBlend, alpha=0.3)  # blend crossover between 2 parents
    # Mutation: add Gaussian noise (mean 0, sd 0.01 = about 1% on a factor).
    # indpb = 2/n_genes, so on average only ~2 genes change per mutation: small
    # local steps (exploitation), while crossover makes bigger jumps.
    tb.register("mutate", tools.mutGaussian, mu=0.0, sigma=0.01,  # Gaussian mutation, sd 0.01 (~1%)...
                indpb=2.0 / prob.n_genes)  # ...each gene has a 2/n chance, so ~2 genes change
    # Parent selection: pick 3 at random, keep the fittest; repeat. Bigger
    # tournaments = more selection pressure (faster, but risks converging early).
    tb.register("select", tools.selTournament, tournsize=3)  # parent selection: best of 3 random individuals

    pop = tb.population(n=POP)  # 300 random individuals = generation 0
    # Hall of Fame = archive of the single best individual ever evaluated
    hof = tools.HallOfFame(1)  # archive of the best individual ever seen
    # Statistics recorded every generation -> the "fitness over generations" plot
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])  # record each generation's fitness values
    stats.register("min", np.min)  # best fitness in the population
    stats.register("avg", np.mean)  # average fitness
    stats.register("median", np.median)  # median fitness

    # eaSimple is DEAP's basic generational GA. Each generation it:
    #   1. selects len(pop) parents with tb.select (tournaments)
    #   2. clones them and applies crossover (prob. CXPB) and mutation (MUTPB)
    #   3. evaluates only the offspring whose genes changed
    #   4. replaces the WHOLE population with the offspring
    #   5. updates the Hall of Fame and records the statistics
    pop, log = algorithms.eaSimple(pop, tb, cxpb=CXPB, mutpb=MUTPB, ngen=NGEN,  # run the GA: select -> crossover/mutate -> evaluate -> replace, 250 times
                                   stats=stats, halloffame=hof, verbose=False)  # also fills the Hall of Fame and the log
    return hof[0], pd.DataFrame(log)  # return the best individual and the per-generation log


# ---------------------------------------------------------------------------
# 2b. Model C — "current form": evolve how much recent races should count
# ---------------------------------------------------------------------------
# Models A/B score course factors by how CONSISTENT a runner is all season.
# That treats a September race the same as NCAAs, so late-season improvers
# rank low. Model C adds one gene, a recency half-life h (weeks): a race h weeks
# old counts half as much. Fitness = how well each runner's earlier races
# (weighted by h) PREDICT their next race. Because h sits inside the weights,
# there's no exact least-squares answer here; the GA has to search for it.
# Class connection: this is where an EA earns its keep. It only needs to be
# able to SCORE a candidate, not to differentiate or solve the problem.
# Scoring by "predict the next race from earlier races only" is also a kind of
# out-of-sample validation: a race is never used to predict itself.
class RecencyProblem:  # the problem for Model C
    def __init__(self, df):
        df = df.sort_values(["athlete", "date"]).reset_index(drop=True)  # each runner's races in date order
        self.df = df  # keep the sorted table
        self.y = np.log(df["std_seconds"].to_numpy())  # log std times
        self.week = df["week"].to_numpy()  # weeks into the season
        anchor = df.loc[df.meet_id == ANCHOR_MEET, "meet_name"].iloc[0]  # NESCAC meet name (anchor)
        self.groups = sorted(set(df["meet_name"]) - {anchor})  # every other meet: one gene each (like Model A)
        gidx = {g: i for i, g in enumerate(self.groups)}  # meet name -> gene number
        self.grp_codes = df["meet_name"].map(lambda g: gidx.get(g, -1)).to_numpy()  # which gene each result uses (-1 = anchor)
        self.n_genes = len(self.groups) + 1          # last gene = log2(half-life)
        # every (target race, earlier race) pair for the same runner
        # e.g. a runner with races r0, r1, r2 gives pairs (r1<-r0), (r2<-r0),
        # (r2<-r1): each race is predicted only from the races before it
        tgt, prev = [], []  # lists of (later race, earlier race) row numbers
        for idx in df.groupby("athlete").indices.values():  # idx = one runner's row numbers, in date order
            for k in range(1, len(idx)):  # for each of their races after the first...
                tgt += [idx[k]] * k  # ...the later race, repeated once per earlier race
                prev += list(idx[:k])  # ...paired with every earlier race
        self.tgt, self.prev = np.array(tgt), np.array(prev)  # as numpy arrays
        self.dt = self.week[self.tgt] - self.week[self.prev]  # weeks between each later race and earlier race
        self.targets, self.tinv = np.unique(self.tgt, return_inverse=True)  # the distinct later races, and which one each pair belongs to

    def unpack(self, genome):
        logf = np.append(np.asarray(genome[:-1]), 0.0)  # meet genes + 0 for the anchor
        # The gene is log2(half-life), so the same small Gaussian mutation is a
        # sensible step whether h is 1 week or 30. np.clip keeps h in bounds
        # even if crossover/mutation push the gene outside its starting range.
        half_life = 2.0 ** np.clip(genome[-1], -2, 6)     # 0.25 to 64 weeks
        return logf, half_life  # return course log-factors and half-life (weeks)

    def pred_error_pct(self, genome):
        logf, h = self.unpack(genome)  # decode the genome
        adj = self.y - logf[self.grp_codes]  # course-adjusted log times
        # exponential decay: a race dt weeks before the target gets weight
        # 0.5^(dt/h), i.e. 1 if same week, 0.5 if h weeks old, 0.25 if 2h, ...
        w = 0.5 ** (self.dt / h)  # weight of each earlier race (half-life decay)
        # prediction = weighted average of the earlier adjusted times
        pred = np.bincount(self.tinv, w * adj[self.prev]) / np.bincount(self.tinv, w)  # weighted average of earlier races = the prediction
        return 100 * np.sqrt(np.mean((adj[self.targets] - pred) ** 2))  # RMS % error between predictions and actual = THE FITNESS


def run_ga_recency(prob: RecencyProblem, seed=SEED):  # the GA for Model C (same as run_ga, new fitness)
    random.seed(seed)  # fixed seed
    np.random.seed(seed)  # fixed numpy seed
    tb = base.Toolbox()  # new toolbox
    # Same GA as run_ga(); only the genome (one extra half-life gene, started
    # between 2^0 = 1 and 2^3 = 8 weeks) and the fitness function change.
    tb.register("individual", lambda: creator.Individual(
        [random.uniform(-GENE_RANGE, GENE_RANGE) for _ in prob.groups] + [random.uniform(0, 3)]))
    tb.register("population", tools.initRepeat, list, tb.individual)  # population of individuals
    tb.register("evaluate", lambda ind: (prob.pred_error_pct(ind),))  # fitness = next-race prediction error
    tb.register("mate", tools.cxBlend, alpha=0.3)  # blend crossover
    tb.register("mutate", tools.mutGaussian, mu=0.0, sigma=0.01, indpb=2.0 / prob.n_genes)  # Gaussian mutation, ~2 genes
    tb.register("select", tools.selTournament, tournsize=3)  # tournament of 3
    pop, hof = tb.population(n=POP), tools.HallOfFame(1)  # 300 random individuals + Hall of Fame
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])  # record fitness each generation
    stats.register("min", np.min)  # best fitness
    stats.register("median", np.median)  # median fitness
    pop, log = algorithms.eaSimple(pop, tb, cxpb=CXPB, mutpb=MUTPB, ngen=300,  # run 300 generations
                                   stats=stats, halloffame=hof, verbose=False)
    return hof[0], pd.DataFrame(log)  # best individual + log


def rankings_current_form(prob: RecencyProblem, best, min_races=3):  # Model C rankings
    """Recency-weighted average adjusted time as of NCAAs (the last week)."""
    logf, h = prob.unpack(best)  # decode the best genome
    df = prob.df.assign(adj=prob.y - logf[prob.grp_codes])  # course-adjusted log time for every result
    df["w"] = 0.5 ** ((df["week"].max() - df["week"]) / h)  # weight by how long before the last week (NCAAs) the race was
    df["wa"] = df["w"] * df["adj"]  # weight x adjusted time
    g = df.groupby("athlete").agg(name=("name", "first"), team=("team", "first"),  # one row per runner with their totals
                                  gender=("gender", "first"), races=("meet_id", "nunique"),
                                  w=("w", "sum"), wa=("wa", "sum"))
    g["rating_sec"] = np.exp(g["wa"] / g["w"])  # weighted average, back from log to seconds
    out = []
    for _, sub in g[g.races >= min_races].groupby("gender"):  # rank men and women separately (3+ races only)
        sub = sub.sort_values("rating_sec").drop(columns=["w", "wa"]).copy()  # fastest first
        sub["rank"] = np.arange(1, len(sub) + 1)  # 1, 2, 3, ...
        sub["rating"] = sub["rating_sec"].map(fmt_time)  # seconds -> 'mm:ss.s'
        out.append(sub)
    return pd.concat(out)  # men and women in one table


# ---------------------------------------------------------------------------
# 3. Outputs: tables + figures
# ---------------------------------------------------------------------------
def factor_table(prob, best, lsq):  # table of course factors (GA vs exact)
    logf, rate = prob.unpack(best)  # decode the best genome
    lsq_logf = np.append(lsq[:len(prob.groups)], 0.0)  # exact genes + 0 for the anchor
    names = prob.groups + [prob.anchor_group]  # course names in gene order, anchor last
    col = prob.group_col
    info = prob.df.groupby(col).agg(n_results=("athlete", "size"),  # results count, date and state for each course
                                   date=("date", "min"), state=("state", "first"))
    t = pd.DataFrame({"course": names, "factor_ga": np.exp(logf),  # exp() turns log-factors back into factors
                      "factor_exact": np.exp(lsq_logf)}).set_index("course")
    t = t.join(info).sort_values("factor_ga", ascending=False)  # slowest course first
    t["pct_vs_nescac"] = 100 * (t["factor_ga"] - 1)  # e.g. 1.031 -> +3.1% vs NESCACs
    return t, rate


def rankings(prob, best, min_races=3):  # Model A rankings (season average)
    _, ath_mean = prob.residuals(best)  # each runner's average adjusted log time
    logf, rate = prob.unpack(best)  # improvement rate (0 for Model A)
    df = prob.df
    first = df.groupby("athlete").agg(name=("name", "first"), team=("team", "first"),  # one row per runner
                                     gender=("gender", "first"),
                                     races=("meet_id", "nunique"))
    first = first.loc[prob.athletes]  # same order as the runner codes
    # rating = athlete's average adjusted time on a NESCAC-champs-equivalent course.
    # (with Model B we express it at the date of NESCACs, week 8)
    week_nescac = df.loc[df.meet_id == ANCHOR_MEET, "week"].iloc[0]  # week of NESCACs
    first["rating_sec"] = np.exp(ath_mean - rate * week_nescac)  # rating = average adjusted time, back to seconds
    out = []
    for g, sub in first[first.races >= min_races].groupby("gender"):  # men and women ranked separately (3+ races)
        sub = sub.sort_values("rating_sec").copy()
        sub["rank"] = np.arange(1, len(sub) + 1)
        sub["rating"] = sub["rating_sec"].map(fmt_time)
        out.append(sub)
    return pd.concat(out)


def plot_fitness(logs, baselines, exact):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for (label, log), color in zip(logs.items(), [BLUE, ORANGE]):
        ax.plot(log["gen"], log["min"], color=color, lw=2, label=f"{label}: best")
        ax.plot(log["gen"], log["median"], color=color, lw=1.2, ls="--", alpha=0.8,
                label=f"{label}: population median")
        ax.axhline(exact[label], color=color, lw=0.8, ls=":")
    ax.axhline(baselines["Model A"], color=INK2, lw=1)
    ax.text(NGEN, baselines["Model A"], " no course\n adjustment", va="center",
            fontsize=9, color=INK2)
    ax.set_yscale("log")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness: spread of each runner's\nadjusted times (RMS %, lower = better)")
    ax.set_title("The GA learns course difficulty over generations", loc="left")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    ax.text(0, -0.2, "Dotted lines = exact least-squares optimum (sanity check).",
            transform=ax.transAxes, fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "fitness_over_generations.png", dpi=200)
    plt.close(fig)


def plot_factors(table, fname, title):
    t = table.sort_values("factor_ga")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(t) + 1.4))
    pct = t["pct_vs_nescac"].to_numpy()
    colors = [ORANGE if p > 0 else BLUE for p in pct]
    y = np.arange(len(t))
    ax.barh(y, pct, color=colors, height=0.7)
    ax.scatter(100 * (t["factor_exact"] - 1), y, marker="|", s=120, color=INK, zorder=3,
               label="exact least-squares answer")
    ax.set_yticks(y, [c if len(c) < 42 else c[:40] + "…" for c in t.index], fontsize=9)
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_xlabel("% slower (orange) / faster (blue) than the NESCAC Championship course")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=200)
    plt.close(fig)


def plot_consistency(prob, best, highlight="Nate Roberts (BA)"):
    """Before vs after for a handful of runners — the intuition slide."""
    df = prob.df.copy()
    logf, rate = prob.unpack(best)
    df["adj"] = np.exp(prob.y - logf[prob.grp_codes] + rate * prob.week)  # adjusted times in seconds for the plot
    names = [highlight] + [a for a in ["Dylan Cote (WE)", "Audrey Maclean (MI)",
                                         "Leah White (BA)"] if a in set(df.athlete)]
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.8), sharey=False)
    for ax, name in zip(axes, names):
        s = df[df.athlete == name].sort_values("date")
        x = np.arange(len(s))
        ax.plot(x, s["std_seconds"] / 60, "o-", color="#9c9c9c", lw=1.5, ms=7,
                label="raw (Riegel-standardized)")
        ax.plot(x, s["adj"] / 60, "o-", color=BLUE, lw=2, ms=7, label="course-adjusted")
        ax.set_xticks(x, [d.strftime("%-m/%-d") for d in s["date"]], fontsize=8)
        ax.set_title(name.split(" (")[0], loc="left", fontsize=11)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_time(v * 60)[:-2]))
    axes[0].set_ylabel("8k / 6k equivalent time")
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Adjusted times flatten out: same runner, different courses",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "before_after_runners.png", dpi=200)
    plt.close(fig)


def plot_rankings(rank, n=15):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, (g, label) in zip(axes, [("M", "Men — 8k"), ("F", "Women — 6k")]):
        s = rank[rank.gender == g].head(n).iloc[::-1]
        y = np.arange(len(s))
        # dot plot (not bars): the axis doesn't start at zero, so bars would mislead
        ax.hlines(y, s["rating_sec"].min() - 5, s["rating_sec"], color=GRID, lw=1)
        ax.scatter(s["rating_sec"], y, color=BLUE, s=60, zorder=3,
                   edgecolor="white", linewidth=2)
        ax.set_yticks(y, [f"{r}. {nm} ({t})" for r, nm, t in
                          zip(s["rank"], s["name"], s["team"])], fontsize=9)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt_time(v)[:-2]))
        ax.set_title(f"{label} (NESCAC-course equivalent)", loc="left", fontsize=11)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Course-neutral rankings, 2026 season (NESCAC + MIT + WPI, 3+ races)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "rankings_top15.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    df = load()  # load the data (load_data.py)
    print(f"Data: {len(df)} results, {df.athlete.nunique()} athletes, "
          f"{df.meet_id.nunique()} meets\n")

    models = {
        "Model A": Problem(df, "meet_name", learn_improvement=False),  # Model A: one gene per meet
        "Model B": Problem(df, "venue", learn_improvement=True),  # Model B: one gene per venue + improvement
    }
    logs, baselines, exact, summary, best_by = {}, {}, {}, {}, {}
    for label, prob in models.items():  # run Models A and B
        best, log = run_ga(prob)  # run the GA
        lsq = prob.least_squares()  # the exact answer
        logs[label], best_by[label] = log, best
        baselines[label] = prob.baseline_rms()  # fitness with no adjustment
        exact[label] = prob.rms_pct(lsq)  # fitness of the exact answer
        summary[label] = dict(genes=prob.n_genes,  # numbers saved to summary.json
                              rms_no_adjust_pct=round(baselines[label], 3),
                              rms_ga_pct=round(prob.rms_pct(best), 3),
                              rms_exact_pct=round(exact[label], 3),
                              max_factor_gap_ga_vs_exact=round(float(np.max(np.abs(
                                  np.exp(np.asarray(best[:len(prob.groups)])) -
                                  np.exp(lsq[:len(prob.groups)])))), 4))
        table, rate = factor_table(prob, best, lsq)  # GA factors next to exact factors
        if prob.learn_improvement:
            summary[label]["improvement_pct_per_week_ga"] = round(100 * rate, 3)
            summary[label]["improvement_pct_per_week_exact"] = round(100 * lsq[-1], 3)
        table.to_csv(RES / f"course_factors_{label[-1]}.csv", float_format="%.4f")  # save course factors
        log.to_csv(RES / f"ga_log_{label[-1]}.csv", index=False)  # save the per-generation fitness log
        print(f"== {label} ==")
        print(json.dumps(summary[label], indent=2))

    plot_fitness(logs, baselines, exact)  # figure: fitness over generations
    tA, _ = factor_table(models["Model A"], best_by["Model A"],
                         models["Model A"].least_squares())
    plot_factors(tA, "course_factors_A.png",
                 "Evolved difficulty factor for each 2026 meet (Model A)")
    tB, _ = factor_table(models["Model B"], best_by["Model B"],
                         models["Model B"].least_squares())
    plot_factors(tB, "course_factors_B.png",
                 "Evolved difficulty per venue, with season improvement (Model B)")
    plot_consistency(models["Model A"], best_by["Model A"])  # figure: before vs after for a few runners

    rank = rankings(models["Model A"], best_by["Model A"])  # season-average rankings
    rank.to_csv(RES / "rankings_modelA.csv", float_format="%.1f")
    plot_rankings(rank)  # figure: top 15
    # Model C: current form (evolved recency half-life)
    probC = RecencyProblem(df)  # Model C problem
    bestC, logC = run_ga_recency(probC)  # run the Model C GA
    _, h = probC.unpack(bestC)  # the evolved half-life
    # Baseline for comparison: Model A's factors with h = 2^6 = 64 weeks, i.e.
    # every race counts about equally (a plain season average)
    season_avg = list(best_by["Model A"][:len(probC.groups)]) + [6.0]
    summary["Model C"] = dict(genes=probC.n_genes, half_life_weeks=round(float(h), 2),  # Model C numbers
                              next_race_error_pct=round(probC.pred_error_pct(bestC), 3),
                              next_race_error_modelA_64wk_pct=round(
                                  probC.pred_error_pct(season_avg), 3))
    logC.to_csv(RES / "ga_log_C.csv", index=False)
    rankings_current_form(probC, bestC).to_csv(RES / "rankings_modelC.csv",
                                               float_format="%.1f")
    print("== Model C ==")
    print(json.dumps(summary["Model C"], indent=2))
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))  # save all the numbers

    print("\nTop 10 men / women (Model A):")
    for g in "MF":
        print(rank[rank.gender == g][["rank", "name", "team", "races", "rating"]]
              .head(10).to_string(index=False))
    me = rank[rank.name == "Max Hoffman"]
    if len(me):
        print(f"\nMax Hoffman: #{int(me['rank'].iloc[0])} of "
              f"{(rank.gender == 'M').sum()} men, rating {me['rating'].iloc[0]}")


if __name__ == "__main__":
    main()
