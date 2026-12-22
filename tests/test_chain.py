import random

import pytest

from matrix_chain_multiplication import (
    MatrixChainError,
    min_multiplication_cost,
    optimal_parenthesization,
)


def _brute_force_cost(dimensions: list[int]) -> int:
    n = len(dimensions) - 1

    def cost(i: int, j: int) -> int:
        if i == j:
            return 0
        best = None
        for k in range(i, j):
            total = (
                cost(i, k)
                + cost(k + 1, j)
                + dimensions[i] * dimensions[k + 1] * dimensions[j + 1]
            )
            if best is None or total < best:
                best = total
        return best

    return cost(0, n - 1)


class TestValidation:
    def test_fewer_than_two_dimensions_raises(self):
        with pytest.raises(MatrixChainError):
            min_multiplication_cost([10])

    def test_a_non_positive_dimension_raises(self):
        with pytest.raises(MatrixChainError):
            min_multiplication_cost([10, -5, 3])


class TestMinMultiplicationCost:
    def test_the_classic_textbook_example(self):
        assert min_multiplication_cost([40, 20, 30, 10, 30]) == 26000

    def test_a_single_matrix_costs_nothing(self):
        assert min_multiplication_cost([10, 20]) == 0

    def test_two_matrices_cost_exactly_their_single_multiplication(self):
        assert min_multiplication_cost([10, 20, 30]) == 10 * 20 * 30


class TestOptimalParenthesization:
    def test_the_classic_textbook_example_parenthesization(self):
        assert optimal_parenthesization([40, 20, 30, 10, 30]) == "((A(BC))D)"

    def test_a_single_matrix_has_no_parentheses(self):
        assert optimal_parenthesization([10, 20]) == "A"

    def test_the_parenthesization_actually_achieves_the_minimum_cost(self):
        """A parenthesization is only meaningful if it actually
        corresponds to the cost min_multiplication_cost reports -
        checked here by parsing the returned grouping with a simple
        recursive-descent reader and independently computing its
        real multiplication cost from scratch, then confirming it
        matches the reported minimum exactly."""
        dimensions = [10, 20, 30, 40, 30]
        parenthesization = optimal_parenthesization(dimensions)
        position = [0]

        def read_expression() -> tuple[int, int, int]:
            """Returns (cost_so_far, row_count, col_count) for the
            matrix produced by the expression starting at
            `position[0]`, advancing `position[0]` past it."""
            char = parenthesization[position[0]]
            if char != "(":
                index = ord(char) - ord("A")
                position[0] += 1
                return 0, dimensions[index], dimensions[index + 1]

            position[0] += 1  # consume '('
            left_cost, left_rows, left_cols = read_expression()
            right_cost, right_rows, right_cols = read_expression()
            position[0] += 1  # consume ')'
            assert left_cols == right_rows
            multiply_cost = left_rows * left_cols * right_cols
            return left_cost + right_cost + multiply_cost, left_rows, right_cols

        total_cost, _, _ = read_expression()
        assert total_cost == min_multiplication_cost(dimensions)


class TestRandomStressAgainstBruteForce:
    def test_many_random_chains_match_a_brute_force_search_over_all_parenthesizations(self):
        """The core correctness property: across many random
        dimension chains, the DP's reported minimum cost must match
        a brute-force search trying every possible way to
        parenthesize the chain - the only way to be confident the
        DP's split-point recurrence genuinely finds the true
        optimum."""
        rng = random.Random(1)
        for _ in range(100):
            n = rng.randint(1, 6)
            dimensions = [rng.randint(1, 20) for _ in range(n + 1)]
            assert min_multiplication_cost(dimensions) == _brute_force_cost(dimensions)
