# Premier League Match Outcome Predictor

[![CI](https://github.com/YohannesTH/match-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/YohannesTH/match-predictor/actions/workflows/ci.yml)

Predicts the probability of a **home win, draw or away win** for Premier League matches using two classic models, an **Elo rating system** and a **Dixon-Coles Poisson model**, evaluated with a strict **walk-forward backtest** (every prediction uses only information available before kickoff).

Data: 7,600 matches, seasons 2000-01 to 2019-20, from the open [footballcsv/england](https://github.com/footballcsv/england) dataset. The Dixon-Coles strength model uses match-level xG when `data/xg/matches.csv` is present, with goals retained only as a legacy fallback for result-only data and unit tests.

## Results

| Model | RPS ↓ | Log loss ↓ | Brier ↓ | Accuracy |
|---|---|---|---|---|
| Baseline (historical home/draw/away rates) | 0.2287 | 1.0646 | 0.6431 | 45.7% |
| Elo + logistic regression | 0.1984 | 0.9768 | 0.5797 | 53.7% |
| **Dixon-Coles** | **0.1982** | **0.9750** | **0.5792** | 53.2% |

RPS = ranked probability score (defined below). Lower is better for the first three metrics.

What the numbers say:

- **Both models beat the baseline decisively.** The RPS gap is about 0.030, and a paired bootstrap over matches gives a 95% interval of roughly [−0.035, −0.026]. That is far from zero.
- **Dixon-Coles vs Elo is a statistical tie.** The RPS difference is −0.0002 with a 95% interval of [−0.0016, +0.0011], which includes zero. Two very different models land on essentially the same quality, which suggests the ceiling is set by the information in past results, not the model family.
- **Accuracy is a poor headline metric.** About 25% of matches are draws and a model rarely makes draw the most likely outcome, so ~53% accuracy says little. Probabilistic scores (RPS, log loss) are what matter for forecasts.

### Case study: Leicester City, 2015-16

Using only data available before the season (fit on the previous three years), I simulated the season 10,000 times by sampling a scoreline for every fixture from the Dixon-Coles distribution.

- The model expected Leicester to finish with **about 49 points**, with a roughly 5% chance of relegation.
- Leicester won the title in **0 of 10,000** simulated seasons. They finished with **81 points**, about 32 above expectation.
- The same simulation had Chelsea as a likely top-four side (about 91%). They finished 10th with 50 points.

See `reports/simulation_2015-16.csv` and `reports/figures/simulation_2015-16.png`. One season is an anecdote, not a test of the model. Its value is showing how match probabilities turn into season-level probabilities, and how heavy the tails of football are.

## How it works

### Elo
Each team has a rating R. For a home side with advantage h, the expected score is

E = 1 / (1 + 10^(−(R_home + h − R_away) / 400))

and after a match, R ← R + K · G · (S − E), where S is 1, ½, 0 for win, draw, loss and G grows with the goal margin. The update is zero-sum, so rating points are only transferred between teams. Ratings are regressed 25% toward the mean at each new season, and promoted teams start below average. The pre-match rating difference is then mapped to home/draw/away probabilities by a multinomial logistic regression, refit before each test season.

### Dixon-Coles
Expected goals are modelled as

- home goals ~ Poisson(λ), λ = exp(γ + attack_home − defence_away)
- away goals ~ Poisson(μ), μ = exp(attack_away − defence_home)

Independent Poissons misprice low scores, so the joint probability is multiplied by a correction τ(x, y; λ, μ, ρ), equal to 1 − λμρ for 0-0, 1 + λρ for 0-1, 1 + μρ for 1-0, 1 − ρ for 1-1, and 1 otherwise. Parameters maximise the time-weighted log-likelihood

ℓ = Σ φ(tₘ) · [ log τ + log Pois(xG_homeₘ; λ) + log Pois(xG_awayₘ; μ) ]

with φ(t) = exp(−ξ · age), so recent matches count more (ξ = 0.0019 per day, a half-life of about a year), plus a small ridge penalty that shrinks teams with little data toward average. Fitting uses L-BFGS-B. The probability of each result comes from summing the score matrix: home win below the diagonal, draw on it, away win above it.

The xG input is a CSV at `data/xg/matches.csv` with columns `date`, `home`, `away`, `home_xg`, and `away_xg`. It can be generated from the shot-level xG export used by the first project or populated from Understat. Rows are matched to results by date and normalized team names; backtesting fails if the file is present but any match is missing xG.

### The metric: ranked probability score
For ordered outcomes (home win < draw < away win),

RPS = 1/(r − 1) · Σₖ (Σᵢ≤ₖ pᵢ − Σᵢ≤ₖ oᵢ)²

with r = 3. Unlike log loss it rewards being *close*: predicting a home win when the match was drawn costs less than predicting a home win when the away team won.

## Design decisions worth knowing

- **Walk-forward evaluation.** For each test season, the models see only earlier matches. Dixon-Coles is refit before every calendar month using the previous three years, mimicking real use. Random train/test splits would leak the future.
- **Elo features are pre-match ratings**, computed before each result updates them.
- **Unit tests** cover the maths (Elo expected score, τ correction, RPS known values, parameter recovery on synthetic data) and caught a real bug in the Elo initialisation during development.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/download_data.py        # cached under data/raw/
python scripts/download_odds.py        # run on a laptop; saves data/odds/football_data.csv
python scripts/run_backtest.py         # nested tuning + backtest; writes reports/
python scripts/evaluate_market.py      # market vs model and xG-model/market blends
python scripts/simulate_season.py 2015 # one pre-season simulation
python -m pytest
python predict.py Arsenal Chelsea
streamlit run app.py
```

For common development commands, use `make check`, `make backtest`, `make predict`, or `make app`.

## Project structure

```
src/predictor/  data, elo, dixon_coles, metrics, backtest, simulate
scripts/        download_data.py, run_backtest.py, simulate_season.py
predict.py      command-line fixture prediction
app.py          Streamlit fixture dashboard
tests/          unit tests
reports/        metrics, predictions, simulation tables and figures
```

## Limitations and next steps

- **Bookmaker benchmark.** Closing odds are the standard yardstick for this task and are hard to beat. The repository now downloads odds from [football-data.co.uk](https://www.football-data.co.uk) and compares normalized and Shin probabilities with the model.
- xG coverage and provider calibration determine how much the shot-quality model improves over goals; the repository does not redistribute a third-party shot-level feed.
- **Bookmaker benchmark.** `scripts/download_odds.py` downloads the Premier League CSVs from football-data.co.uk, preferring closing odds where supplied. `scripts/evaluate_market.py` reports normalized-overround probabilities, Shin probabilities, and Dixon-Coles/market blends at 25%, 50%, and 75% market weight. Run it only after the odds file and `reports/backtest_predictions.csv` exist.
- Ratings are not adjusted for injuries, squad changes or schedule congestion.
- Hyperparameters are selected with nested walk-forward validation using only seasons before each outer test season. The candidate scores are saved in `reports/hyperparameter_tuning.csv`, with the ξ diagnostic at `reports/figures/rps_against_xi.png`.
- The backtest reports draw-specific reliability in `reports/draw_calibration.csv` and `reports/figures/calibration_draw.png`, alongside the overall outcome metrics.
- A bivariate Poisson model with a shared latent goal component and a gradient-boosted stacker using pre-match rest, recent form and promotion context are evaluated with the same walk-forward split.
- The data stops at 2019-20, and the open dataset's 2020-21 file has no results.
