"""Tie-aware offline queue and ranking evaluation for Wortzeit (NumPy/Pandas only, CI-safe).

Evaluates how accurately forgetting-risk policies prioritize forgotten words within:
  - Daily unique-word queues: (user_id, utc_day) taking the first review of each lexeme per day
    (mirrors Wortzeit's once-per-day card queue with a daily review budget such as top-10).
  - Exact simultaneous sessions: (user_id, timestamp) (100% unique lexemes, zero within-group time drift).
  - Pooled events (global AUROC and PR-AUC).

All within-group metrics handle score ties via exact analytical expectation under uniform random
tie-breaking (for AUROC, Precision@k, Recall@k, NDCG@k, Capture@k) and deterministic tie-broken
averaging for Average Precision (PR-AUC). Uncertainty is quantified via user-cluster bootstrap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def binary_auroc(y: np.ndarray, score: np.ndarray) -> float:
    """Exact tie-aware AUROC (Mann-Whitney U via midranks) in pure NumPy."""
    y_arr = np.asarray(y, dtype=np.int8)
    s_arr = np.asarray(score, dtype=np.float64)
    n = len(y_arr)
    P = int(y_arr.sum())
    if P == 0 or P == n:
        return float("nan")
    order = np.argsort(s_arr, kind="mergesort")
    s_sorted = s_arr[order]
    y_sorted = y_arr[order]

    # Assign 1-indexed midranks for ties
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = s_sorted[1:] != s_sorted[:-1]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], n]
    midranks = np.empty(n, dtype=np.float64)
    for st, en in zip(starts, ends):
        midranks[st:en] = 0.5 * ((st + 1) + en)

    sum_pos_ranks = float(midranks[y_sorted == 1].sum())
    return (sum_pos_ranks - P * (P + 1) / 2.0) / (P * (n - P))


def binary_pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    """Exact Average Precision (matching sklearn.metrics.average_precision_score) in pure NumPy."""
    y_arr = np.asarray(y, dtype=np.int8)
    s_arr = np.asarray(score, dtype=np.float64)
    P = int(y_arr.sum())
    if P == 0:
        return float("nan")
    order = np.argsort(-s_arr, kind="mergesort")
    s_sorted = s_arr[order]
    y_sorted = y_arr[order]

    # Distinct threshold indices (last index of each score value)
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct].astype(np.float64)
    fps = (distinct + 1).astype(np.float64) - tps
    prec = tps / (tps + fps)
    rec = tps / P
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def tie_aware_group_metrics(
    y: np.ndarray,
    score: np.ndarray,
    ks: tuple[int, ...] = (5, 10, 20),
    rng: np.random.Generator | None = None,
    ap_tie_draws: int = 8,
) -> dict | None:
    """Compute exact tie-averaged ranking metrics for a single queue group.

    Higher `score` means higher forgetting risk (placed earlier in the study queue).
    `y` is binary (1 = forgotten / missed attempt, 0 = recalled).
    """
    n = len(y)
    if n < 2:
        return None
    P = int(y.sum())

    order = np.argsort(-score, kind="mergesort")
    s_sorted = score[order]
    y_sorted = y[order].astype(np.float64)

    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = s_sorted[1:] != s_sorted[:-1]
    starts = np.flatnonzero(change)
    ends = np.r_[starts[1:], n]

    exp_y = np.empty(n, dtype=np.float64)
    has_ties = len(starts) < n
    for st, en in zip(starts, ends):
        if en - st == 1:
            exp_y[st] = y_sorted[st]
        else:
            exp_y[st:en] = y_sorted[st:en].mean()

    cum_exp_y = np.cumsum(exp_y)
    discounts = 1.0 / np.log2(np.arange(2, n + 2, dtype=np.float64))
    cum_dcg = np.cumsum(exp_y * discounts)

    res: dict[str, float | int] = {"n": n, "P": P}

    if 0 < P < n:
        mid_ranks = np.empty(n, dtype=np.float64)
        for st, en in zip(starts, ends):
            mid_ranks[st:en] = 0.5 * ((n - en + 1) + (n - st))
        sum_pos_ranks = float(mid_ranks[y_sorted == 1.0].sum())
        res["auroc"] = (sum_pos_ranks - P * (P + 1) / 2.0) / (P * (n - P))

        if not has_ties:
            pos_idx = np.flatnonzero(y_sorted == 1.0)
            res["pr_auc"] = float(np.mean(np.arange(1, P + 1, dtype=np.float64) / (pos_idx + 1.0)))
        else:
            if rng is None:
                rng = np.random.default_rng(0)
            aps = []
            if len(starts) == 1:
                for _ in range(ap_tie_draws):
                    perm_pos = np.sort(rng.choice(n, size=P, replace=False)) + 1.0
                    aps.append(float(np.mean(np.arange(1, P + 1, dtype=np.float64) / perm_pos)))
            else:
                for _ in range(ap_tie_draws):
                    y_perm = y_sorted.copy()
                    for st, en in zip(starts, ends):
                        if en - st > 1:
                            rng.shuffle(y_perm[st:en])
                    pos_idx = np.flatnonzero(y_perm == 1.0)
                    aps.append(float(np.mean(np.arange(1, P + 1, dtype=np.float64) / (pos_idx + 1.0))))
            res["pr_auc"] = float(np.mean(aps))
    else:
        res["auroc"] = float("nan")
        res["pr_auc"] = float("nan")

    for k in ks:
        kk = min(k, n)
        caught = float(cum_exp_y[kk - 1])
        res[f"caught@{k}"] = caught
        res[f"precision@{k}"] = caught / kk
        if P > 0:
            res[f"recall@{k}"] = caught / P
            idcg = float(discounts[: min(kk, P)].sum())
            res[f"ndcg@{k}"] = float(cum_dcg[kk - 1]) / idcg if idcg > 0 else float("nan")
        else:
            res[f"recall@{k}"] = float("nan")
            res[f"ndcg@{k}"] = float("nan")

    return res


def daily_first_encounter_indices(frame: pd.DataFrame) -> np.ndarray:
    """Return positional row indices of each (user_id, utc_day, lexeme_id)'s first encounter."""
    work = pd.DataFrame(
        {
            "_pos": np.arange(len(frame), dtype=np.int64),
            "user_id": frame["user_id"].to_numpy(),
            "utc_day": pd.to_datetime(frame["timestamp"], unit="s", utc=True).dt.strftime("%Y-%m-%d").to_numpy(),
            "lexeme_id": frame["lexeme_id"].to_numpy(),
            "timestamp": frame["timestamp"].to_numpy(),
            "source_row": frame["source_row"].to_numpy() if "source_row" in frame.columns else np.arange(len(frame)),
        }
    )
    work = work.sort_values(["user_id", "utc_day", "timestamp", "source_row"], kind="mergesort")
    dedup = work.drop_duplicates(subset=["user_id", "utc_day", "lexeme_id"], keep="first")
    return np.sort(dedup["_pos"].to_numpy(dtype=np.int64))


def evaluate_queue_groups(
    frame: pd.DataFrame,
    group_cols: list[str],
    score_dict: dict[str, np.ndarray],
    target: np.ndarray,
    ks: tuple[int, ...] = (5, 10, 20),
    ap_tie_draws: int = 8,
) -> dict[str, pd.DataFrame]:
    """Compute per-group ranking metrics for multiple risk-scoring policies on identical groups."""
    y_all = np.asarray(target, dtype=np.int8)
    group_ids, _ = pd.factorize(pd.MultiIndex.from_frame(frame[group_cols]), sort=False)
    order = np.argsort(group_ids, kind="mergesort")
    g_sorted = group_ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(g_sorted)) + 1]
    ends = np.r_[starts[1:], len(g_sorted)]

    users_sorted = frame["user_id"].to_numpy()[order]
    group_users = users_sorted[starts]

    results: dict[str, pd.DataFrame] = {}
    for name, scores in score_dict.items():
        rng = np.random.default_rng(42)
        s_ord = np.asarray(scores, dtype=np.float64)[order]
        y_ord = y_all[order]
        rows = []
        for g_idx, (st, en) in enumerate(zip(starts, ends)):
            m = tie_aware_group_metrics(y_ord[st:en], s_ord[st:en], ks=ks, rng=rng, ap_tie_draws=ap_tie_draws)
            if m is not None:
                m["group_idx"] = g_idx
                m["user_id"] = group_users[g_idx]
                rows.append(m)
        results[name] = pd.DataFrame(rows)
    return results


def summarize_group_metrics(gdf: pd.DataFrame, ks: tuple[int, ...] = (5, 10, 20)) -> dict:
    """Aggregate per-group metrics into point estimates."""
    if gdf.empty:
        return {"n_groups_ge2": 0, "n_mixed_groups": 0}
    mixed = gdf["auroc"].notna()
    out: dict[str, float | int] = {
        "n_groups_ge2": int(len(gdf)),
        "n_mixed_groups": int(mixed.sum()),
        "auroc_macro": float(gdf.loc[mixed, "auroc"].mean()) if mixed.any() else float("nan"),
        "pr_auc_macro": float(gdf.loc[mixed, "pr_auc"].mean()) if mixed.any() else float("nan"),
    }
    for k in ks:
        c_all = gdf["n"] > k
        c_pos = c_all & (gdf["P"] > 0)
        out[f"n_constrained_{k}"] = int(c_all.sum())
        out[f"n_constrained_pos_{k}"] = int(c_pos.sum())
        out[f"precision@{k}"] = float(gdf.loc[c_all, f"precision@{k}"].mean()) if c_all.any() else float("nan")
        out[f"recall@{k}"] = float(gdf.loc[c_pos, f"recall@{k}"].mean()) if c_pos.any() else float("nan")
        out[f"ndcg@{k}"] = float(gdf.loc[c_pos, f"ndcg@{k}"].mean()) if c_pos.any() else float("nan")
        denom = float(gdf.loc[c_pos, "P"].sum())
        out[f"capture@{k}"] = float(gdf.loc[c_pos, f"caught@{k}"].sum() / denom) if denom > 0 else float("nan")
        pos_all = gdf["P"] > 0
        denom_all = float(gdf.loc[pos_all, "P"].sum())
        out[f"capture@{k}_all"] = (
            float(gdf.loc[pos_all, f"caught@{k}"].sum() / denom_all) if denom_all > 0 else float("nan")
        )
    return out


def _user_cluster_bootstrap_ratio(
    users: np.ndarray,
    num: np.ndarray,
    den: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Fast vectorized user-cluster bootstrap CI for sum(num) / sum(den)."""
    df = pd.DataFrame({"u": users, "num": num, "den": den})
    grp = df.groupby("u", sort=False).sum()
    u_num = grp["num"].to_numpy(dtype=np.float64)
    u_den = grp["den"].to_numpy(dtype=np.float64)
    n_users = len(u_num)
    point = float(u_num.sum() / u_den.sum()) if u_den.sum() > 0 else float("nan")
    if n_users < 2 or u_den.sum() <= 0:
        return {"mean": point, "ci95": [point, point], "users": int(n_users), "replicates": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_users, size=(n_boot, n_users))
    boot_num = u_num[idx].sum(axis=1)
    boot_den = u_den[idx].sum(axis=1)
    valid = boot_den > 0
    vals = boot_num[valid] / boot_den[valid]
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"mean": point, "ci95": [float(lo), float(hi)], "users": int(n_users), "replicates": int(valid.sum())}


def bootstrap_queue_metrics(
    gdf: pd.DataFrame,
    k: int = 10,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """User-cluster bootstrap 95% CIs for key queue ranking metrics of one policy."""
    out = {}
    mixed = gdf["auroc"].notna().to_numpy()
    if mixed.any():
        u = gdf.loc[mixed, "user_id"].to_numpy()
        ones = np.ones(int(mixed.sum()), dtype=np.float64)
        out["auroc_macro"] = _user_cluster_bootstrap_ratio(u, gdf.loc[mixed, "auroc"].to_numpy(), ones, n_boot, seed)
        out["pr_auc_macro"] = _user_cluster_bootstrap_ratio(u, gdf.loc[mixed, "pr_auc"].to_numpy(), ones, n_boot, seed)

    c_all = (gdf["n"] > k).to_numpy()
    if c_all.any():
        u = gdf.loc[c_all, "user_id"].to_numpy()
        ones = np.ones(int(c_all.sum()), dtype=np.float64)
        out[f"precision@{k}"] = _user_cluster_bootstrap_ratio(
            u, gdf.loc[c_all, f"precision@{k}"].to_numpy(), ones, n_boot, seed
        )

    c_pos = c_all & (gdf["P"] > 0).to_numpy()
    if c_pos.any():
        u = gdf.loc[c_pos, "user_id"].to_numpy()
        ones = np.ones(int(c_pos.sum()), dtype=np.float64)
        out[f"recall@{k}"] = _user_cluster_bootstrap_ratio(
            u, gdf.loc[c_pos, f"recall@{k}"].to_numpy(), ones, n_boot, seed
        )
        out[f"ndcg@{k}"] = _user_cluster_bootstrap_ratio(
            u, gdf.loc[c_pos, f"ndcg@{k}"].to_numpy(), ones, n_boot, seed
        )
        out[f"capture@{k}"] = _user_cluster_bootstrap_ratio(
            u,
            gdf.loc[c_pos, f"caught@{k}"].to_numpy(),
            gdf.loc[c_pos, "P"].to_numpy(dtype=np.float64),
            n_boot,
            seed,
        )
    return out


def bootstrap_paired_diff(
    gdf_a: pd.DataFrame,
    gdf_b: pd.DataFrame,
    k: int = 10,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """User-cluster bootstrap 95% CIs for paired differences (policy A minus policy B)."""
    assert (gdf_a["group_idx"].to_numpy() == gdf_b["group_idx"].to_numpy()).all()
    out = {}
    mixed = gdf_a["auroc"].notna().to_numpy()
    if mixed.any():
        u = gdf_a.loc[mixed, "user_id"].to_numpy()
        ones = np.ones(int(mixed.sum()), dtype=np.float64)
        out["auroc_macro"] = _user_cluster_bootstrap_ratio(
            u,
            gdf_a.loc[mixed, "auroc"].to_numpy() - gdf_b.loc[mixed, "auroc"].to_numpy(),
            ones,
            n_boot,
            seed,
        )
        out["pr_auc_macro"] = _user_cluster_bootstrap_ratio(
            u,
            gdf_a.loc[mixed, "pr_auc"].to_numpy() - gdf_b.loc[mixed, "pr_auc"].to_numpy(),
            ones,
            n_boot,
            seed,
        )

    c_all = (gdf_a["n"] > k).to_numpy()
    if c_all.any():
        u = gdf_a.loc[c_all, "user_id"].to_numpy()
        ones = np.ones(int(c_all.sum()), dtype=np.float64)
        out[f"precision@{k}"] = _user_cluster_bootstrap_ratio(
            u,
            gdf_a.loc[c_all, f"precision@{k}"].to_numpy() - gdf_b.loc[c_all, f"precision@{k}"].to_numpy(),
            ones,
            n_boot,
            seed,
        )

    c_pos = c_all & (gdf_a["P"] > 0).to_numpy()
    if c_pos.any():
        u = gdf_a.loc[c_pos, "user_id"].to_numpy()
        ones = np.ones(int(c_pos.sum()), dtype=np.float64)
        out[f"recall@{k}"] = _user_cluster_bootstrap_ratio(
            u,
            gdf_a.loc[c_pos, f"recall@{k}"].to_numpy() - gdf_b.loc[c_pos, f"recall@{k}"].to_numpy(),
            ones,
            n_boot,
            seed,
        )
        out[f"ndcg@{k}"] = _user_cluster_bootstrap_ratio(
            u,
            gdf_a.loc[c_pos, f"ndcg@{k}"].to_numpy() - gdf_b.loc[c_pos, f"ndcg@{k}"].to_numpy(),
            ones,
            n_boot,
            seed,
        )
        out[f"capture@{k}"] = _user_cluster_bootstrap_ratio(
            u,
            gdf_a.loc[c_pos, f"caught@{k}"].to_numpy() - gdf_b.loc[c_pos, f"caught@{k}"].to_numpy(),
            gdf_a.loc[c_pos, "P"].to_numpy(dtype=np.float64),
            n_boot,
            seed,
        )
    return out


def per_user_ranking_summary(
    gdf_model: pd.DataFrame,
    baselines: dict[str, pd.DataFrame],
    k: int = 10,
    min_constrained_groups: int = 1,
) -> dict:
    """Compute per-user win/tie/loss rates and quantile distributions of AUROC and Capture@k."""
    # Per-user AUROC on mixed groups
    m_mix = gdf_model["auroc"].notna()
    u_auroc_m = gdf_model.loc[m_mix].groupby("user_id")["auroc"].mean()

    # Per-user Capture@k on constrained groups with P > 0
    m_cap = (gdf_model["n"] > k) & (gdf_model["P"] > 0)
    u_cap_grp = gdf_model.loc[m_cap].groupby("user_id").agg(
        groups=("n", "size"), caught=(f"caught@{k}", "sum"), P=("P", "sum")
    )
    u_cap_grp = u_cap_grp[u_cap_grp["groups"] >= min_constrained_groups]
    u_cap_m = u_cap_grp["caught"] / u_cap_grp["P"]

    summary: dict[str, object] = {
        "n_users_with_mixed_groups": int(len(u_auroc_m)),
        "model_user_auroc_quantiles": {
            f"q{int(q * 100)}": float(v) for q, v in u_auroc_m.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).items()
        }
        if len(u_auroc_m)
        else {},
        "n_users_with_constrained_groups": int(len(u_cap_m)),
        "model_user_capture_quantiles": {
            f"q{int(q * 100)}": float(v) for q, v in u_cap_m.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).items()
        }
        if len(u_cap_m)
        else {},
        "vs_baselines": {},
    }

    for bname, gdf_b in baselines.items():
        u_auroc_b = gdf_b.loc[gdf_b["auroc"].notna()].groupby("user_id")["auroc"].mean()
        common_u = u_auroc_m.index.intersection(u_auroc_b.index)
        diff_a = u_auroc_m.loc[common_u] - u_auroc_b.loc[common_u]

        b_cap_grp = gdf_b.loc[(gdf_b["n"] > k) & (gdf_b["P"] > 0)].groupby("user_id").agg(
            groups=("n", "size"), caught=(f"caught@{k}", "sum"), P=("P", "sum")
        )
        common_c = u_cap_m.index.intersection(b_cap_grp.index)
        diff_c = u_cap_m.loc[common_c] - (b_cap_grp.loc[common_c, "caught"] / b_cap_grp.loc[common_c, "P"])

        summary["vs_baselines"][bname] = {
            "auroc_users": int(len(common_u)),
            "auroc_win_rate": float((diff_a > 1e-12).mean()) if len(common_u) else float("nan"),
            "auroc_loss_rate": float((diff_a < -1e-12).mean()) if len(common_u) else float("nan"),
            "auroc_tie_rate": float((diff_a.abs() <= 1e-12).mean()) if len(common_u) else float("nan"),
            "auroc_median_diff": float(diff_a.median()) if len(common_u) else float("nan"),
            f"capture@{k}_users": int(len(common_c)),
            f"capture@{k}_win_rate": float((diff_c > 1e-12).mean()) if len(common_c) else float("nan"),
            f"capture@{k}_loss_rate": float((diff_c < -1e-12).mean()) if len(common_c) else float("nan"),
            f"capture@{k}_tie_rate": float((diff_c.abs() <= 1e-12).mean()) if len(common_c) else float("nan"),
            f"capture@{k}_median_diff": float(diff_c.median()) if len(common_c) else float("nan"),
        }
    return summary
