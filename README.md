# TSP_Search_Optimisation

Travelling Salesman Problem project for the module AI for Search and Optimisation (UWE Bristol).

## Project overview

The Travelling Salesman Problem (TSP) asks for the shortest route that visits every city exactly once and returns to the starting city. This project solves the TSP for 10, 20, 30, 40, and 50 cities from `cities.csv` and compares single-solution search with a genetic algorithm.

- Stage 1: hill climbing (simple, steepest ascent, stochastic, random restart, iterated local search), simulated annealing and tabu search were implemented, tuned, and compared. Simulated annealing was selected.
- Stage 2: a steady-state genetic algorithm was implemented with permutation operators (PMX, OX, swap and inversion mutation, tournament selection) and compared with simulated annealing.

## Problem formulation

- Representation: a route is a permutation of city names, with City_1 always first.
- Objective: minimise the total Euclidean length of the closed route.
- Constraint: every city is visited exactly once; any permutation respects this, so no repair is needed.

## Experimental protocol

- 30 independent runs per algorithm and problem size, with seeds 0 to 29.
- Same stopping rule for every algorithm: 30,000 route evaluations, counted by a shared `Evaluator`.
- Paired design: run k starts from the same route for every algorithm.
- Tuning on separate seeds (100 to 104) on 50 cities.
- Python `random` and NumPy are both seeded, so distances are reproducible (runtimes depend on the computer).
- Statistics: Shapiro-Wilk, Friedman and Wilcoxon signed-rank tests (Bonferroni correction).

## Main results

Mean +/- standard deviation of the route length over 30 runs, and the best route found with the algorithms that reached it:

| Cities | Hill climbing | Tabu search | Simulated annealing | Genetic algorithm | Best found (reached by) |
|---|---|---|---|---|---|
| 10 | 290.3 +/- 0.0 | 290.3 +/- 0.0 | 290.3 +/- 0.0 | 290.3 +/- 0.0 | 290.31 (all) |
| 20 | 393.1 +/- 20.3 | 386.4 +/- 0.0 | 386.4 +/- 0.0 | 392.6 +/- 18.4 | 386.43 (all) |
| 30 | 479.1 +/- 19.2 | 462.4 +/- 15.8 | 454.6 +/- 6.1 | 475.5 +/- 19.0 | 451.77 (SA, TS, GA) |
| 40 | 523.8 +/- 25.3 | 499.8 +/- 15.8 | 491.9 +/- 2.6 | 524.3 +/- 24.5 | 489.73 (SA, TS) |
| 50 | 602.9 +/- 20.6 | 577.2 +/- 9.7 | 578.5 +/- 9.7 | 602.0 +/- 19.7 | 559.86 (SA) |

- Simulated annealing is significantly better than the genetic algorithm from 20 cities (p < 0.0001).
- Shortest route found on 50 cities: 559.86 (simulated annealing).
- Recommendation: simulated annealing (geometric cooling, T0 = 10, alpha = 0.9999, inversion move).

## Repository structure

    TSP_Search_Optimisation/
    |-- TSP.ipynb            full notebook: Stage 1, Stage 2, results
    |-- cities.csv           city coordinates (50 cities)
    |-- src/                 algorithm functions as a Python module
    |-- tests/               unit tests (pytest)
    |-- results/             run results (CSV) and best_routes.txt
    |-- figures/             figures saved by the notebook
    |-- requirements.txt
    |-- README.md

## Setup

Python 3.10 or later.

    git clone https://github.com/O-umayma/TSP_Search_Optimisation.git
    cd TSP_Search_Optimisation
    pip install -r requirements.txt

`requirements.txt`:

    numpy
    pandas
    matplotlib
    scipy
    jupyter
    pytest

## Usage

1. Open the notebook: `jupyter notebook TSP.ipynb`
2. Keep `cities.csv` in the same folder as the notebook.
3. Run all cells (Kernel, Restart and Run All).

Outputs:

- The shortest distance for each problem size is printed to the console (sections 8.6 and 12.5).
- The best route of each size is written to `results/best_routes.txt`.
- All run results are saved as CSV files in `results/` and all figures in `figures/`.

To solve one problem size from the command line:

    python src/tsp.py --cities 50 --algorithm sa --seed 0

It prints the shortest distance and saves the best route to `results/best_route.txt`. Algorithms: `hc`, `sa`, `ts`, `ga`.

To run the tests:

    pytest tests/

## Use of generative AI

ChatGPT and Claude were used to refine the code and fix errors. Claude also suggested methods to test (inversion, geometric cooling, tournament selection) and helped find supporting articles. All code was run and checked by the author, and all results come from the author's own runs, since AI output can be wrong.

## Licences and data

Python, NumPy, pandas, SciPy and Matplotlib are open-source with permissive licences that allow academic use. The data and module worksheets were provided by the module (UWE Bristol) for this assessment, and the data contain no personal information.

## Author

Oumayma Chatibi, MSc Artificial Intelligence, UWE Bristol