# SSO vs GWO for Feature Selection in Student Performance Prediction

Binary Social Spider Optimization (SSO) and binary Grey Wolf Optimizer (GWO) select features for a
Random Forest regressor predicting final grade G3 (UCI Student Performance, `student-mat.csv`).
Contains: batch experiment (`main.py`), **live Streamlit dashboard** (`dashboard/app.py`), live notebook.

## 1. Windows + VS Code setup (once)
1. Install Python 3.10+ from python.org (tick **Add python.exe to PATH**). Install VS Code + the *Python* and *Jupyter* extensions.
2. Download the dataset from https://archive.ics.uci.edu/dataset/320/student+performance , unzip, and copy **student-mat.csv** into the `data` folder.
3. VS Code: *File > Open Folder* -> this project folder. Open a terminal (Ctrl + `) and run:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
(If PowerShell blocks activation: `Set-ExecutionPolicy -Scope Process Bypass` and retry.)

## 2. Launch the live dashboard
```
streamlit run dashboard/app.py
```
or double-click **run_dashboard.bat**. The browser opens at http://localhost:8501.
Click **START SIMULATION**; both optimisers run side by side and the convergence curves, feature grids,
population plots ("How the Algorithms Think") and metrics update every iteration.
Buttons: START / PAUSE / RESUME / RESET / RUN SSO ONLY / RUN GWO ONLY / RUN BOTH. Parameters (population 12,
budget 300 evaluations, 5 runs, 3 CV folds, alpha, predictor, seed, animation delay) are in the sidebar and apply when you start.
When all runs finish, the final comparison, the "Which Algorithm Performed Better?" section and the export buttons appear;
files are also saved in `results/dashboard/`.

How it stays responsive and honest:
* `src/sso.py` / `src/gwo.py` are the same algorithms as before, written as generators (`sso_iter`, `gwo_iter`) that yield after each iteration; `run_sso` / `run_gwo` just drain them (verified bit-identical to the original on a fixed seed). No values are simulated for display.
* The optimiser state lives in `st.session_state`, so Streamlit reruns (clicks, widget changes) never restart the optimisation. Pause stops the loop; Resume continues the same generators.
* Fairness: same data split, predictor, CV folds, fitness, population and evaluation budget; the algorithm with fewer evaluations used moves next. SSO's mating step is budgeted so it may finish a few evaluations short of GWO (the exact count is stored in `all_runs.csv`).
* Live values are VALIDATION fitness (CV on the training set). The held-out TEST set is used only once per run, after optimisation finishes.
* The verdict text is generated from measured results with a Mann-Whitney test. With fewer than 5 runs per algorithm a significant result is nearly impossible, so use **at least 5 (ideally 10) runs** for the final submission.

## 3. Notebook
Open `AAT_Live_Simulation.ipynb` in VS Code, select the `.venv` kernel, run all cells (live matplotlib version of the same simulation).
`AAT_Demo_Notebook.ipynb` just calls `main.py`.

## 4. Batch experiment (no browser)
```
python main.py                       # 10 seeds, pop 20, 600 evaluations -> results/
python main.py --sensitivity         # alpha sensitivity
python main.py --model svr --out results_svr
python main.py --demo --runs 2 --pop 10 --max-evals 100   # SYNTHETIC smoke test, never report
```

## 5. Design summary
* One fixed 80/20 split (seed 42); optimisers see only the training part.
* Fitness = alpha * (3-fold CV RMSE / std(y_train)) + (1-alpha) * (selected / total), alpha = 0.95 (minimise).
* Binary conversion (both): positions in [0,1], S-shaped transfer P(1)=1/(1+exp(-10(x-0.5))), stochastic bit; empty mask repaired with one random feature.
* SSO distances are divided by sqrt(D) (documented adaptation so exp(-d^2) is usable in high dimension).
* G1/G2 are dropped by default (they nearly duplicate G3); tick the sidebar box to include them.

## Troubleshooting
* "Dataset not found": copy `student-mat.csv` into `data/` (semicolon-separated original file).
* `streamlit` not recognised: activate the venv, or use `python -m streamlit run dashboard/app.py`.
* Page looks stale after code edits: press R in the browser or restart Streamlit.
* Too slow for a live demo: lower the evaluation budget (e.g. 150) or runs (e.g. 2).
* Sidebar parameters greyed out: a simulation is active; press RESET.
