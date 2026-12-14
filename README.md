# Two-Brain Steiner Solver

A classical heuristic for the QOBLIB `04-steiner` benchmark class
(multi-net Steiner tree packing on VLSI-style grid instances).

Submitted to QOBLIB as
[PR #117](https://github.com/ZIB-AOPT/QOBLIB/pull/117):
4 solo best-known results and 6 ties across 10 instances,
all runs on 2 CPU cores, no GPU, no quantum hardware.

## Method

The "Two-Brain" design pairs a fast approximate search core with an
exact verifier/polish stage:

1. **Exact lower bounds and tie-breaking** — unit-weight Dreyfus–Wagner
   (Dial-BFS, terminal count t ≤ 6) computes independent-net lower
   bounds (`LB_ind`) and lexicographic tie-breaking for net ordering.
2. **Constructive search** — Takahashi–Matsuyama path finding with
   localised cluster polish, exhaustive small-net rip-up, and
   excess-first ruin-and-recreate.
3. **MILP polish** — a HiGHS mixed-integer program (directed
   arborescence multi-commodity flow with warm-start RINS) re-optimises
   colliding clusters exactly.

## Results (QOBLIB 04-steiner)

| Instance | Objective | Status vs main + open PRs at submission |
|---|---:|---|
| `stp_s060_l3_t4_h0_rs123` | 1760 | Solo best |
| `stp_s060_l4_t3_h2_rs24098` | 1961 | Solo best |
| `stp_s070_l5_t4_h1_rs24098` | 1511 | Solo best |
| `stp_s100_l2_t4_h3_rs24098` | 2729 | Solo best |
| `stp_s050_l3_t4_h0_rs24098` | 1016 | Tie for best |
| `stp_s060_l2_t4_h1_rs24098` | 1242 | Tie for best |
| `stp_s060_l3_t3_h2_rs97531` | 1130 | Tie for best |
| `stp_s070_l2_t6_h1_rs37235` | 1635 | Tie for best |
| `stp_s080_l4_t4_h0_rs97531` | 1633 | Tie for best |
| `stp_s090_l2_t3_h2_rs97531` | 1624 | Tie for best |

No optimality is claimed for any instance. `LB_ind` values are exact
independent-net lower bounds, reported for reference only.

## Files

- `two_brain_steiner_v2.cpp` — main solver (v2.3): Dreyfus–Wagner
  bounds, constructive search, cluster polish.
- `two_brain_steiner_milp_lns.py` — HiGHS MILP polish stage.
- `two_brain_qoblib_steiner.cpp` — earlier v1 solver, kept for reference.

## Build

```bash
g++ -O3 -std=c++17 -o steiner_v2 two_brain_steiner_v2.cpp
python3 two_brain_steiner_milp_lns.py   # requires highspy
```

Instance data (`arcs.dat` / `terms.dat`) comes from the official
[QOBLIB repository](https://github.com/ZIB-AOPT/QOBLIB).

## AI disclosure

`generated` — the solver code and documentation were predominantly
generated with Gemini (Gemini 4 Neon, Deeper Analysis) under the
direction of Max, who is responsible for this work. All submitted
solutions were independently re-verified from the instance files
before submission.

## License

MIT — see `LICENSE`.
