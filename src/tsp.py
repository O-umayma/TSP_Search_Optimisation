"""Travelling Salesman Problem: single-solution search and a genetic algorithm.

The functions are the same as in TSP.ipynb. Running this file solves one
problem size with one algorithm, prints the shortest distance to the
console and writes the best route to a text file.

Example:
    python src/tsp.py --cities 50 --algorithm sa --seed 0
"""

import argparse
import itertools
import math
import os
import random
import time

import pandas as pd
from numpy import exp
from numpy.random import choice, rand, seed

BUDGET = 30000      # route evaluations per run
CHECKPOINT = 300    # record the best distance every 300 evaluations

cities = {}         # city name -> (x, y), set by make_problem


# Data and problem formulation
def load_cities(csv_path):
    """Read the city file and check it has the columns City, X and Y."""
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{csv_path} not found: check the path to the city file.")
    missing = {"City", "X", "Y"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")
    if df[["X", "Y"]].isna().any().any():
        raise ValueError("Some coordinates are missing.")
    return df


def make_problem(cities_df, n):
    """Use the first n cities of the file and return their names."""
    global cities
    if not 2 < n <= len(cities_df):
        raise ValueError(f"n must be between 3 and {len(cities_df)}")
    first_cities = cities_df.head(n)
    cities = {
        name: (x, y)
        for name, x, y in zip(
            first_cities["City"], first_cities["X"], first_cities["Y"]
        )
    }
    return list(cities.keys())


def distance(city1, city2):
    """Return the straight-line distance between two cities."""
    x1, y1 = cities[city1]
    x2, y2 = cities[city2]
    return math.dist((x1, y1), (x2, y2))


def score(route):
    """Return the total route distance, including the return to start."""
    total = 0
    for i in range(len(route)):
        total += distance(route[i], route[(i + 1) % len(route)])
    return total


def random_route(city_names, run_seed):
    """Return a random route that starts at the first city."""
    rng = random.Random(run_seed)
    return [city_names[0]] + rng.sample(city_names[1:],
                                        len(city_names) - 1)


def is_valid_route(route, city_names):
    """Check that every city is visited exactly once, start city first."""
    return (len(route) == len(city_names)
            and set(route) == set(city_names)
            and route[0] == city_names[0])


class Evaluator:
    """Objective function that counts evaluations and records progress."""

    def __init__(self, budget, checkpoint=CHECKPOINT):
        self.budget = budget
        self.checkpoint = checkpoint
        self.used = 0
        self.best = float("inf")
        self.curve = []

    def __call__(self, route):
        """Return the route distance and update the counters."""
        self.used += 1
        route_distance = score(route)
        if route_distance < self.best:
            self.best = route_distance
        if self.used % self.checkpoint == 0:
            self.curve.append(self.best)
        return route_distance

    def exhausted(self):
        """Return True when the budget is used up."""
        return self.used >= self.budget


# Neighbourhood moves
def apply_move(route, i, j, move="swap"):
    """Return a neighbour of route, changed between positions i and j."""
    new_route = route.copy()
    if move == "swap":
        new_route[i], new_route[j] = new_route[j], new_route[i]
    elif move == "inversion":
        new_route[i:j + 1] = new_route[i:j + 1][::-1]
    else:
        raise ValueError(f"Unknown move: {move}")
    return new_route


def all_pairs(n):
    """Return every pair of positions (i, j) that can be changed."""
    return list(itertools.combinations(range(1, n), 2))


def random_pair(n):
    """Return one random pair of positions, i < j, start city excluded."""
    i, j = choice(range(1, n), 2, replace=False)
    return min(i, j), max(i, j)


# Stage 1: single-solution search
def hill_climb(start, objective, variant="simple", move="swap",
               perturb_size=3):
    """Hill climbing under an evaluation budget.

    variant is "simple", "steepest", "stochastic", "random_restart" or
    "iterated". Returns (best route, best distance).
    """
    n = len(start)
    pairs = all_pairs(n)
    current = start.copy()
    current_eval = objective(current)
    best, best_eval = current, current_eval

    while not objective.exhausted():
        improved = False

        if variant == "stochastic":
            # one random neighbour, kept if it is better
            i, j = random_pair(n)
            candidate = apply_move(current, i, j, move)
            candidate_eval = objective(candidate)
            if candidate_eval < current_eval:
                current, current_eval = candidate, candidate_eval
            improved = True  # never declares a local optimum

        elif variant == "steepest":
            # check every neighbour, keep the best one
            best_nb, best_nb_eval = None, current_eval
            for i, j in pairs:
                if objective.exhausted():
                    break
                candidate = apply_move(current, i, j, move)
                candidate_eval = objective(candidate)
                if candidate_eval < best_nb_eval:
                    best_nb, best_nb_eval = candidate, candidate_eval
            if best_nb is not None:
                current, current_eval = best_nb, best_nb_eval
                improved = True

        else:
            # simple, random_restart and iterated: first improvement
            for i, j in pairs:
                if objective.exhausted():
                    break
                candidate = apply_move(current, i, j, move)
                candidate_eval = objective(candidate)
                if candidate_eval < current_eval:
                    current, current_eval = candidate, candidate_eval
                    improved = True
                    break

        if current_eval < best_eval:
            best, best_eval = current, current_eval

        # local optimum: stop, restart or kick
        if not improved and not objective.exhausted():
            if variant == "random_restart":
                current = [start[0]] + random.sample(start[1:], n - 1)
            elif variant == "iterated":
                current = best.copy()
                for _ in range(perturb_size):
                    i, j = random_pair(n)
                    current = apply_move(current, i, j, "swap")
            else:
                break
            current_eval = objective(current)
            if current_eval < best_eval:
                best, best_eval = current, current_eval

    return best, best_eval


def simulated_annealing_budget(start, objective, temp, schedule="geometric",
                               alpha=0.9998, move="swap"):
    """Simulated annealing that stops when the budget is used.

    schedule is "fast" (T0 / (i + 1)) or "geometric" (T0 * alpha ** i).
    Returns (best route, best distance).
    """
    n = len(start)
    best = start.copy()
    best_eval = objective(best)
    curr, curr_eval = best, best_eval
    i = 0
    while not objective.exhausted():
        # take a step
        a, b = random_pair(n)
        candidate = apply_move(curr, a, b, move)
        candidate_eval = objective(candidate)
        # check for new best solution
        if candidate_eval < best_eval:
            best, best_eval = candidate, candidate_eval
        diff = candidate_eval - curr_eval
        # temperature for this iteration
        if schedule == "fast":
            t = temp / float(i + 1)
        else:
            t = temp * alpha ** i
        # keep the new point if better, or by the metropolis criterion
        if diff < 0 or rand() < exp(-diff / t):
            curr, curr_eval = candidate, candidate_eval
        i += 1
    return best, best_eval


def tabu_search_budget(start, objective, tenure, n_candidates=None,
                       move="swap"):
    """Tabu search with short-term memory that stops when the budget is used.

    n_candidates None checks the whole neighbourhood; a number checks only
    that many random neighbours. Returns (best route, best distance).
    """
    n = len(start)
    pairs = all_pairs(n)
    tabu_time = {}  # pair of positions -> last tabu iteration
    current = start.copy()
    current_eval = objective(current)
    best, best_eval = current, current_eval

    iteration = 1
    while not objective.exhausted():
        if n_candidates is None or n_candidates >= len(pairs):
            moves = pairs
        else:
            moves = random.sample(pairs, n_candidates)

        neighbours = []
        for i, j in moves:
            if objective.exhausted():
                break
            candidate = apply_move(current, i, j, move)
            neighbours.append((objective(candidate), (i, j), candidate))

        # admissible move: best non-tabu neighbour, or aspiration
        neighbours.sort(key=lambda x: x[0])
        for move_value, pair, candidate in neighbours:
            is_tabu = tabu_time.get(pair, 0) >= iteration
            if not is_tabu or move_value < best_eval:
                current, current_eval = candidate, move_value
                if not is_tabu:
                    tabu_time[pair] = iteration + tenure
                if current_eval < best_eval:
                    best, best_eval = current, current_eval
                break
        iteration += 1

    return best, best_eval


# Stage 2: genetic algorithm
def generate_chromosome(start):
    """Return a random route with the start city fixed first."""
    return [start[0]] + random.sample(start[1:], len(start) - 1)


def order_crossover(parent1, parent2):
    """OX: copy a slice of parent1, fill the rest in parent2's order."""
    n = len(parent1)
    a, b = sorted(random.sample(range(1, n), 2))
    middle = parent1[a:b + 1]
    used = set(middle)
    rest = [city for city in parent2[1:] if city not in used]
    return [parent1[0]] + rest[:a - 1] + middle + rest[a - 1:]


def pmx_crossover(parent1, parent2):
    """PMX: copy a slice of parent1, place parent2's cities by mapping."""
    n = len(parent1)
    a, b = sorted(random.sample(range(1, n), 2))
    child = [None] * n
    child[0] = parent1[0]
    child[a:b + 1] = parent1[a:b + 1]
    used = set(child[a:b + 1])
    for i in range(a, b + 1):
        city = parent2[i]
        if city in used:
            continue
        pos = i
        while a <= pos <= b:  # follow the mapping out of the slice
            pos = parent2.index(parent1[pos])
        child[pos] = city
        used.add(city)
    for i in range(1, n):
        if child[i] is None:
            child[i] = parent2[i]
    return child


CROSSOVERS = {"OX": order_crossover, "PMX": pmx_crossover}


def perform_crossover(parent1, parent2, method="PMX"):
    """Return two children, one from each order of the parents."""
    cross = CROSSOVERS[method]
    return cross(parent1, parent2), cross(parent2, parent1)


def perform_mutation(chromosome, rate, move="inversion"):
    """With probability rate, apply one swap or inversion move."""
    if random.random() < rate:
        i, j = sorted(random.sample(range(1, len(chromosome)), 2))
        chromosome = apply_move(chromosome, i, j, move)
    return chromosome


def select_parents(population, distances, method="tournament", k=3):
    """Pick two parents: the two best (workbook) or two tournaments."""
    if method == "best_two":
        order = sorted(range(len(population)), key=distances.__getitem__)
        return population[order[0]], population[order[1]]
    parents = []
    for _ in range(2):
        group = random.sample(range(len(population)), k)
        parents.append(population[min(group, key=distances.__getitem__)])
    return parents


def genetic_algorithm(start, objective, pop_size=50, mutation_rate=0.3,
                      crossover="PMX", mutation="inversion",
                      selection="tournament"):
    """Steady-state GA: two children replace the two worst routes.

    Stops when the Evaluator budget is used and returns
    (best route, best distance).
    """
    population = [start.copy()] + [generate_chromosome(start)
                                   for _ in range(pop_size - 1)]
    distances = [objective(route) for route in population]

    while not objective.exhausted():
        parent1, parent2 = select_parents(population, distances, selection)
        child1, child2 = perform_crossover(parent1, parent2, crossover)
        child1 = perform_mutation(child1, mutation_rate, mutation)
        child2 = perform_mutation(child2, mutation_rate, mutation)

        # replace the worst route by each child
        for child in (child1, child2):
            if objective.exhausted():
                break
            worst = max(range(pop_size), key=distances.__getitem__)
            population[worst] = child
            distances[worst] = objective(child)

    best = min(range(pop_size), key=distances.__getitem__)
    return population[best], distances[best]


# Tuned settings (sections 6.5 and 11.3 of the notebook)
ALGORITHMS = {
    "hc": (hill_climb, {"variant": "stochastic", "move": "inversion"}),
    "sa": (simulated_annealing_budget,
           {"temp": 10, "schedule": "geometric", "alpha": 0.9999,
            "move": "inversion"}),
    "ts": (tabu_search_budget,
           {"tenure": 10, "n_candidates": 200, "move": "inversion"}),
    "ga": (genetic_algorithm,
           {"pop_size": 50, "mutation_rate": 0.3, "crossover": "PMX",
            "mutation": "inversion", "selection": "tournament"}),
}


def run_algorithm(name, cities_df, n, run_seed, budget=BUDGET):
    """Run one tuned algorithm once and return (route, distance, runtime)."""
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {name}. "
                         f"Choose from {list(ALGORITHMS)}")
    city_names = make_problem(cities_df, n)
    start = random_route(city_names, run_seed)
    random.seed(run_seed)
    seed(run_seed)
    objective = Evaluator(budget)
    function, params = ALGORITHMS[name]

    t0 = time.perf_counter()
    route, route_distance = function(start, objective, **params)
    runtime = time.perf_counter() - t0

    if not is_valid_route(route, city_names):
        raise RuntimeError(f"{name} returned an invalid route")
    return route, route_distance, runtime


def save_route(route, route_distance, path):
    """Write the route, closed back to the start city, to a text file."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"Distance: {route_distance:.2f}\n")
        f.write(" -> ".join(route + [route[0]]) + "\n")


def main():
    """Read the arguments, solve the problem and report the result."""
    parser = argparse.ArgumentParser(description="Solve the TSP.")
    parser.add_argument("--csv", default="cities.csv",
                        help="path to the city file")
    parser.add_argument("--cities", type=int, default=50,
                        help="number of cities (first n of the file)")
    parser.add_argument("--algorithm", default="sa",
                        choices=list(ALGORITHMS),
                        help="hc, sa, ts or ga (default sa)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--output", default="results/best_route.txt",
                        help="file for the best route")
    args = parser.parse_args()

    cities_df = load_cities(args.csv)
    route, route_distance, runtime = run_algorithm(
        args.algorithm, cities_df, args.cities, args.seed, args.budget)
    save_route(route, route_distance, args.output)

    print(f"Shortest distance ({args.cities} cities, {args.algorithm}): "
          f"{route_distance:.2f}")
    print(f"Runtime: {runtime:.2f} s")
    print(f"Best route saved to {args.output}")


if __name__ == "__main__":
    main()
