"""Unit tests for src/tsp.py. Run with: pytest tests/"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import tsp  # noqa: E402

CSV = os.path.join(os.path.dirname(__file__), "..", "cities.csv")


@pytest.fixture
def cities_df():
    """The city file used in every test."""
    return tsp.load_cities(CSV)


def test_load_cities_missing_file():
    """A missing file gives a clear error."""
    with pytest.raises(FileNotFoundError):
        tsp.load_cities("no_such_file.csv")


def test_make_problem_size(cities_df):
    """make_problem keeps the first n cities and rejects bad sizes."""
    assert len(tsp.make_problem(cities_df, 10)) == 10
    with pytest.raises(ValueError):
        tsp.make_problem(cities_df, 2)


def test_score_square():
    """A unit square has a closed tour of length 4."""
    tsp.cities = {"A": (0, 0), "B": (1, 0), "C": (1, 1), "D": (0, 1)}
    assert tsp.score(["A", "B", "C", "D"]) == pytest.approx(4.0)


def test_moves_keep_valid_route(cities_df):
    """Swap and inversion keep every city once with the start city first."""
    names = tsp.make_problem(cities_df, 10)
    route = tsp.random_route(names, 0)
    for move in ["swap", "inversion"]:
        assert tsp.is_valid_route(tsp.apply_move(route, 2, 7, move), names)
    with pytest.raises(ValueError):
        tsp.apply_move(route, 2, 7, "unknown")


def test_crossovers_give_valid_children(cities_df):
    """OX and PMX always return a valid route."""
    names = tsp.make_problem(cities_df, 20)
    tsp.random.seed(0)
    for _ in range(200):
        p1 = tsp.generate_chromosome(names)
        p2 = tsp.generate_chromosome(names)
        assert tsp.is_valid_route(tsp.order_crossover(p1, p2), names)
        assert tsp.is_valid_route(tsp.pmx_crossover(p1, p2), names)


def test_evaluator_counts_budget(cities_df):
    """The Evaluator counts calls and reports when the budget is used."""
    names = tsp.make_problem(cities_df, 10)
    objective = tsp.Evaluator(budget=3)
    for _ in range(3):
        objective(names)
    assert objective.used == 3
    assert objective.exhausted()


@pytest.mark.parametrize("name", ["hc", "sa", "ts", "ga"])
def test_algorithms_find_optimum_on_10_cities(cities_df, name):
    """Every tuned algorithm finds the 10-city optimum (290.31)."""
    route, route_distance, _ = tsp.run_algorithm(name, cities_df, 10,
                                                 run_seed=0, budget=5000)
    assert route_distance == pytest.approx(290.31, abs=0.01)
    assert route_distance == pytest.approx(tsp.score(route))


def test_same_seed_same_result(cities_df):
    """A run is reproducible from its seed."""
    first = tsp.run_algorithm("sa", cities_df, 20, run_seed=3, budget=3000)
    second = tsp.run_algorithm("sa", cities_df, 20, run_seed=3, budget=3000)
    assert first[1] == second[1]
