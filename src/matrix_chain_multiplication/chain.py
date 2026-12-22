"""Matrix chain multiplication order optimization, built from
scratch: given the dimensions of a chain of matrices to multiply,
finds the parenthesization that minimizes the total number of
scalar multiplications - matrix multiplication is associative, so
the result is the same regardless of grouping, but the cost of
getting there can differ enormously depending on the order."""

from __future__ import annotations

__all__ = ["MatrixChainError", "min_multiplication_cost", "optimal_parenthesization"]


class MatrixChainError(ValueError):
    pass


def _validate(dimensions: list[int]) -> None:
    if len(dimensions) < 2:
        raise MatrixChainError("need at least 2 dimensions (1 matrix) to describe a chain")
    if any(d <= 0 for d in dimensions):
        raise MatrixChainError("all dimensions must be positive")


def _build_tables(dimensions: list[int]) -> tuple[list[list[int]], list[list[int]]]:
    """`dimensions` has n+1 entries describing n matrices, where
    matrix i has shape `dimensions[i] x dimensions[i+1]`.
    `cost[i][j]` is the minimum number of scalar multiplications
    needed to compute the product of matrices i through j
    (inclusive), and `split[i][j]` records which matrix index the
    optimal split happens after - built bottom-up by increasing
    chain length, since the best way to multiply a longer chain is
    always built from the best ways to multiply its sub-chains."""
    n = len(dimensions) - 1
    cost = [[0] * n for _ in range(n)]
    split = [[0] * n for _ in range(n)]

    for chain_length in range(2, n + 1):
        for i in range(n - chain_length + 1):
            j = i + chain_length - 1
            cost[i][j] = float("inf")
            for k in range(i, j):
                # Multiplying (matrices i..k) by (matrices k+1..j)
                # costs their own sub-chain costs plus one more
                # multiplication of the two resulting matrices,
                # whose shape is dimensions[i] x dimensions[k+1] by
                # dimensions[k+1] x dimensions[j+1].
                candidate = (
                    cost[i][k]
                    + cost[k + 1][j]
                    + dimensions[i] * dimensions[k + 1] * dimensions[j + 1]
                )
                if candidate < cost[i][j]:
                    cost[i][j] = candidate
                    split[i][j] = k

    return cost, split


def min_multiplication_cost(dimensions: list[int]) -> int:
    """The minimum total number of scalar multiplications needed
    to compute the product of the matrix chain described by
    `dimensions` (n+1 entries for n matrices)."""
    _validate(dimensions)
    n = len(dimensions) - 1
    if n == 1:
        return 0
    cost, _ = _build_tables(dimensions)
    return cost[0][n - 1]


def optimal_parenthesization(dimensions: list[int]) -> str:
    """A fully parenthesized expression (using matrix labels
    A, B, C, ...) showing the multiplication order that achieves
    `min_multiplication_cost` - reconstructed by recursively
    following the recorded optimal split points."""
    _validate(dimensions)
    n = len(dimensions) - 1
    if n == 1:
        return "A"

    _, split = _build_tables(dimensions)

    def label(index: int) -> str:
        if index < 26:
            return chr(ord("A") + index)
        return f"M{index}"

    def build(i: int, j: int) -> str:
        if i == j:
            return label(i)
        k = split[i][j]
        return f"({build(i, k)}{build(k + 1, j)})"

    return build(0, n - 1)
