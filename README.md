# matrix-chain-multiplication

Optimal matrix chain multiplication order, built entirely from
scratch: matrix multiplication is associative, so `A*B*C*D` gives
the same result no matter how it's parenthesized, but the number of
scalar multiplications needed to get there can differ dramatically
depending on the grouping chosen. This finds the parenthesization
that minimizes that cost, via dynamic programming.

## Decisions worth knowing

- **The DP table is built bottom-up by increasing chain length**,
  since the optimal way to multiply a longer sub-chain is always
  built from the optimal ways to multiply its shorter sub-chains -
  computing every shorter chain's cost first is what makes each
  longer chain's cost a simple lookup-and-combine over its possible
  split points, rather than needing to recompute sub-chain costs
  from scratch.
- **A separate `split` table records, for every sub-chain, which
  matrix index the optimal split happens after.** This is what
  makes `optimal_parenthesization` possible without re-deriving the
  minimum cost: it just follows the recorded splits recursively to
  build the actual grouping, reusing the DP's own work rather than
  searching for the best split again.
- **The textbook example makes the stakes concrete**: for
  dimensions `[40, 20, 30, 10, 30]`, the optimal order costs 26,000
  scalar multiplications, while simply multiplying left-to-right
  costs 48,000 - nearly double, for the exact same final result.
  This is the entire reason the problem matters: association is
  free mathematically, but far from free computationally.

## Usage

```python
from matrix_chain_multiplication import min_multiplication_cost, optimal_parenthesization

min_multiplication_cost([40, 20, 30, 10, 30])    # 26000
optimal_parenthesization([40, 20, 30, 10, 30])   # '((A(BC))D)'
```

## Tests

`pytest` (9 tests) plus an end-to-end demo: the classic textbook
example compared directly against the naive left-to-right order,
confirming the returned parenthesization's own actual cost matches
the DP's reported minimum, rejecting invalid input, and 200 random
dimension chains all matching between the two.

- `test_many_random_chains_match_a_brute_force_search_over_all_parenthesizations`
  cross-checks the DP against an exhaustive brute-force search over
  every possible parenthesization, and the demo independently
  parses and re-evaluates the returned expression's real cost - two
  different ways of confirming the DP's split-point recurrence
  finds a genuine optimum, not just a plausible-looking one.

## Known limitations

- This only determines the optimal *order* of multiplication (which
  pairs to multiply first) and its cost in scalar multiplications;
  it does not actually perform any matrix multiplication itself.
- The DP runs in O(n³) time and O(n²) space for a chain of n
  matrices, which is efficient for realistic chain lengths but
  would not scale to chains of many thousands of matrices.
