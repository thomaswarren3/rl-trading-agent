# evaluation/selection_test.py
#
# Tests the quarterly model-selection rule. Each quarter the rolling loop
# trains PPO, A2C and DDPG, picks one by its Sharpe on the previous quarter,
# and logs what all three would have earned. This compares the actual pick
# against simpler rules that a live trader could also have followed:
#
#   always PPO / A2C / DDPG   no selection at all
#   equal-weight blend        a third of capital in each model
#   trailing best (N)         the algorithm with the best realised trade
#                             return over the previous N quarters
#   oracle                    best algorithm in hindsight (upper bound, not
#                             achievable — shows how much selection could add)
#
#   python evaluation/selection_test.py evaluation/rolling/run9_seed0

import os
import sys

import numpy as np
import pandas as pd

ALGOS = ["PPO", "A2C", "DDPG"]


def compound(returns_pct):
    return (np.prod(1 + np.asarray(returns_pct) / 100) - 1) * 100


def main(run_dirs):
    rows = []
    for d in run_dirs:
        log = pd.read_csv(os.path.join(d, "quarter_log.csv"))
        trade = log[[f"trade_return_{a}" for a in ALGOS]].copy()
        trade.columns = ALGOS

        rules = {"selected (actual)": log["quarter_return"]}
        # The same picks with the circuit breaker ignored, so it's like-for-like
        picked = log["selected_algo"]
        rules["selected, no breaker"] = [trade.loc[i, a] for i, a in picked.items()]
        for a in ALGOS:
            rules[f"always {a}"] = trade[a]
        rules["equal-weight blend"] = trade.mean(axis=1)
        for n in [1, 2, 4]:
            trailing = trade.rolling(n).sum().shift(1)
            # No history yet in the first quarters -> defaults to PPO
            pick = trailing.fillna(-np.inf).idxmax(axis=1)
            rules[f"trailing best ({n}q)"] = [trade.loc[i, a] for i, a in pick.items()]
        rules["oracle (hindsight)"] = trade.max(axis=1)

        for name, r in rules.items():
            r = pd.Series(list(r), dtype=float)
            rows.append({"run": os.path.basename(d.rstrip("/\\")), "rule": name,
                         "total_%": compound(r), "mean_q_%": r.mean(),
                         "worst_q_%": r.min(), "quarters": len(r)})

        hit = (picked == trade.idxmax(axis=1)).mean()
        print(f"{d}: selection picked the quarter's best algorithm "
              f"{hit:.0%} of the time (chance = 33%)")

    table = pd.DataFrame(rows)
    print()
    print(table.pivot(index="rule", columns="run", values="total_%").round(1)
          .assign(mean=lambda t: t.mean(axis=1)).sort_values("mean", ascending=False)
          .to_string())
    print("\nTotal compounded return (%) over the traded quarters. Selection "
          "only earns its keep if it beats 'always X' and the blend.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__ or "usage: selection_test.py RUN_DIR [RUN_DIR ...]")
    main(sys.argv[1:])
