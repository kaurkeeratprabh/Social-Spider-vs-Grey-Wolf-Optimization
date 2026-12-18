"""Run the complete SSO vs GWO feature-selection experiment.

Real data :  python main.py                      (needs data/student-mat.csv)
Smoke test:  python main.py --demo --runs 2 --pop 10 --max-evals 100   (SYNTHETIC data, code check only)
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd

from src.preprocessing import load_raw, prepare, split_data, data_report
from src.fitness import FitnessEvaluator
from src.sso import run_sso
from src.gwo import run_gwo
from src.evaluation import test_metrics, convergence_evals, summarise, significance
from src import eda, visualization as viz

ALGOS = {"SSO": run_sso, "GWO": run_gwo}


def one_run(algo, seed, Xtr, ytr, Xte, yte, a):
    ev = FitnessEvaluator(Xtr, ytr, a.model, a.alpha, 1 - a.alpha, a.cv, seed=42)  # same folds for all runs
    res = ALGOS[algo](ev, pop_size=a.pop, max_evals=a.max_evals, seed=seed)
    met, pred = test_metrics(Xtr, ytr, Xte, yte, res["best_mask"], a.model)
    k = int(res["best_mask"].sum())
    row = {"algorithm": algo, "seed": seed, "best_fitness": res["best_fitness"], "n_features": k,
           "pct_features": 100 * k / ev.D, "time_s": res["time"], "n_evals": res["n_evals"],
           "evals_to_converge": convergence_evals(res["history"]), **met}
    return row, res, pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/student-mat.csv")
    p.add_argument("--demo", action="store_true", help="use SYNTHETIC data (smoke test only)")
    p.add_argument("--model", default="rf", choices=["rf", "dt", "svr"])
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--pop", type=int, default=20)
    p.add_argument("--max-evals", type=int, default=600, help="fitness-evaluation budget per run (same for both)")
    p.add_argument("--alpha", type=float, default=0.95, help="weight of prediction error; beta = 1 - alpha")
    p.add_argument("--cv", type=int, default=3)
    p.add_argument("--use-prior-grades", action="store_true", help="keep G1 and G2 as input features")
    p.add_argument("--sensitivity", action="store_true", help="also run alpha sensitivity analysis")
    p.add_argument("--sens-runs", type=int, default=3)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    root = Path(__file__).parent
    out = root / (a.out or ("results_DEMO_SYNTHETIC" if a.demo else "results"))
    gdir = out / "graphs"; gdir.mkdir(parents=True, exist_ok=True)
    tag = "[SYNTHETIC DEMO - NOT REAL]" if a.demo else ""

    # ---------- data ----------
    if a.demo:
        from src.demo_data import make_demo
        raw = make_demo(); print("!! USING SYNTHETIC DEMO DATA - results are meaningless !!")
    else:
        path = root / a.data
        if not path.exists():
            raise SystemExit(f"Dataset not found at {path}. Download student-mat.csv (see README) and retry.")
        raw = load_raw(path)
    rep = data_report(raw); print("Dataset:", rep)
    X, y = prepare(raw, a.use_prior_grades)
    names = list(X.columns)
    Xtr, Xte, ytr, yte = split_data(X, y)
    print(f"Features after encoding: {len(names)} | train={len(Xtr)} test={len(Xte)} | model={a.model}")
    eda.run_eda(raw, X, y, gdir, tag)
    eda.feature_importance_plot(Xtr, ytr, names, gdir, tag)

    # ---------- baseline: all features ----------
    base, _ = test_metrics(Xtr, ytr, Xte, yte, np.ones(len(names), bool), a.model)
    base_ev = FitnessEvaluator(Xtr, ytr, a.model, a.alpha, 1 - a.alpha, a.cv)
    base_fit = a.alpha * base_ev.cv_error(np.ones(len(names), bool)) + (1 - a.alpha)
    print("Baseline (all features):", {k: round(v, 4) for k, v in base.items()}, "fitness", round(base_fit, 4))

    # ---------- main experiment ----------
    rows, hist, masks, best_pred = [], {"SSO": [], "GWO": []}, {"SSO": [], "GWO": []}, {}
    best_seen = {}
    for seed in range(a.runs):
        for algo in ("SSO", "GWO"):
            row, res, pred = one_run(algo, seed, Xtr, ytr, Xte, yte, a)
            rows.append(row); hist[algo].append(res["history"]); masks[algo].append(res["best_mask"])
            if algo not in best_seen or res["best_fitness"] < best_seen[algo]:   # choose by TRAIN fitness, not test
                best_seen[algo] = res["best_fitness"]; best_pred[algo] = pred
            print(f"[seed {seed}] {algo}: fit={row['best_fitness']:.4f} k={row['n_features']} "
                  f"RMSE={row['RMSE']:.3f} R2={row['R2']:.3f} t={row['time_s']:.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv(out / "all_runs.csv", index=False)
    summ = summarise(df); summ.to_csv(out / "comparison_results.csv", index=False)
    sig = significance(df); sig.to_csv(out / "stat_tests.csv", index=False)
    pd.concat([pd.DataFrame([{"setting": "all_features_baseline", **base, "fitness": base_fit, "n_features": len(names)}])]).to_csv(
        out / "baseline_all_features.csv", index=False)

    freq = pd.DataFrame({al: np.mean(masks[al], axis=0) for al in masks}, index=names)
    freq.index.name = "feature"; freq.sort_values("SSO", ascending=False).to_csv(out / "selected_features.csv")
    json.dump({k: [[list(map(float, pt)) for pt in h] for h in v] for k, v in hist.items()}, open(out / "histories.json", "w"))
    json.dump(vars(a), open(out / "run_config.json", "w"), indent=2)

    # ---------- graphs ----------
    viz.convergence_plots(hist, a.max_evals, a.pop, gdir, tag)
    viz.metric_plot(df, "best_fitness", "Best fitness (lower is better)", "SSO vs GWO: Best Fitness", "08_fitness_comparison.png", gdir, tag=tag)
    viz.metric_plot(df, "MAE", "Test MAE (grade points)", "SSO vs GWO: MAE", "09_mae_comparison.png", gdir, base["MAE"], tag)
    viz.metric_plot(df, "RMSE", "Test RMSE (grade points)", "SSO vs GWO: RMSE", "10_rmse_comparison.png", gdir, base["RMSE"], tag)
    viz.metric_plot(df, "R2", "Test R²", "SSO vs GWO: R²", "11_r2_comparison.png", gdir, base["R2"], tag)
    viz.metric_plot(df, "n_features", "Number of selected features", "SSO vs GWO: Selected Features", "12_selected_feature_count.png", gdir, len(names), tag)
    viz.metric_plot(df, "time_s", "Execution time per run (s)", "SSO vs GWO: Execution Time", "13_execution_time.png", gdir, tag=tag)
    viz.actual_vs_pred(best_pred, yte, gdir, tag)
    viz.selected_features_plot(freq, gdir, tag)

    # ---------- optional sensitivity ----------
    if a.sensitivity:
        srows = []
        for alpha in (0.99, 0.95, 0.90, 0.80):
            b = argparse.Namespace(**{**vars(a), "alpha": alpha})
            for seed in range(a.sens_runs):
                for algo in ("SSO", "GWO"):
                    r, _, _ = one_run(algo, 100 + seed, Xtr, ytr, Xte, yte, b); r["alpha"] = alpha; srows.append(r)
        sdf = pd.DataFrame(srows).groupby(["algorithm", "alpha"], as_index=False)[["RMSE", "R2", "n_features", "time_s"]].mean()
        sdf.to_csv(out / "sensitivity_alpha.csv", index=False); viz.sensitivity_plot(sdf, gdir, tag)

    print("\n=== SUMMARY (mean ± std) ===")
    for algo, g in df.groupby("algorithm"):
        print(algo, {c: f"{g[c].mean():.4f}±{g[c].std(ddof=1):.4f}" for c in ["best_fitness", "n_features", "MAE", "RMSE", "R2", "time_s"]})
    print("\nStatistical tests:\n", sig.round(4).to_string(index=False))
    print(f"\nAll outputs saved in: {out}")


if __name__ == "__main__":
    main()
