from typing import List, Tuple
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_object_dtype, CategoricalDtype
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from lightgbm import LGBMClassifier, LGBMRegressor

TRIM_LOW, TRIM_HIGH = 0.02, 0.98
HAVE_LGBM = True

def is_categorical(series: pd.Series) -> bool:
    return bool(is_object_dtype(series) or isinstance(series.dtype, CategoricalDtype))

def make_ohe():
    # zgodność wersji sklearn: preferuj sparse_output=False, w starszych użyj sparse=False
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def build_preprocessor(df: pd.DataFrame, features: List[str]) -> Tuple[ColumnTransformer, List[str], List[str]]:
    num_cols = [c for c in features if c in df.columns and is_numeric_dtype(df[c])]
    cat_cols = [c for c in features if c in df.columns and is_categorical(df[c])]
    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", make_ohe(), cat_cols),
        ],
        remainder="drop",
    )
    return pre, num_cols, cat_cols

def ipw_ate(y, t, e, trim=(TRIM_LOW, TRIM_HIGH)):
    e = np.clip(e, trim[0], trim[1])
    w_t = t / e
    w_c = (1 - t) / (1 - e)
    return (w_t * y).sum() / w_t.sum() - (w_c * y).sum() / w_c.sum()



def estimate(df, features, seed=42, n_folds=5):
    df = df.reset_index(drop=True)
    y = df["y_returned"].values
    t = df["treatment"].values
    N = len(df)

    # ===================== 1) PROPENSITY e(x) — OOF =======================
    if HAVE_LGBM:
        prop = LGBMClassifier(
            force_row_wise=True,
            n_estimators=60, learning_rate=0.05,
            num_leaves=31, min_data_in_leaf=200,
            subsample=0.8, colsample_bytree=0.8,
            objective="binary", random_state=seed, n_jobs=2, verbose=-1
        )
    else:
        from sklearn.ensemble import GradientBoostingClassifier
        prop = GradientBoostingClassifier(random_state=seed)

    e_hat = np.zeros(N)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    aucs = []
    for tr_idx, ho_idx in skf.split(df[features], t):
        tr = df.iloc[tr_idx]; ho = df.iloc[ho_idx]
        pre_p, _, _ = build_preprocessor(tr, features)
        pipe_p = Pipeline([("pre", pre_p), ("clf", prop)])
        pipe_p.fit(tr[features], tr["treatment"])
        e_hat[ho_idx] = pipe_p.predict_proba(ho[features])[:,1]
        aucs.append(roc_auc_score(ho["treatment"], e_hat[ho_idx]))
    print(f"[Propensity] AUC folds: {np.round(np.array(aucs),4)}  | mean={np.mean(aucs):.4f}")

    e_clip = np.clip(e_hat, TRIM_LOW, TRIM_HIGH)

    # ===================== 2) μ0(x), μ1(x) — OOF ==========================
    if HAVE_LGBM:
        mu_clf = lambda: LGBMClassifier(
            force_row_wise=True,
            n_estimators=60, learning_rate=0.05,
            num_leaves=63, min_data_in_leaf=200,
            subsample=0.8, colsample_bytree=0.8,
            objective="binary", random_state=seed, n_jobs=2, verbose=-1
        )
    else:
        from sklearn.ensemble import GradientBoostingClassifier
        mu_clf = lambda: GradientBoostingClassifier(random_state=seed)

    mu0_oof = np.zeros(N)
    mu1_oof = np.zeros(N)

    skf2 = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed+1)
    for tr_idx, ho_idx in skf2.split(df[features], t):
        tr = df.iloc[tr_idx]; ho = df.iloc[ho_idx]

        # μ1 na treated (TRAIN → fit, HO → predict)
        tr_treat = tr.loc[tr["treatment"] == 1]
        pre1, _, _ = build_preprocessor(tr_treat, features)
        mu1_model = mu_clf()
        mu1_pipe  = Pipeline([("pre", pre1), ("clf", mu1_model)])
        mu1_pipe.fit(tr_treat[features], tr_treat["y_returned"])
        mu1_oof[ho_idx] = mu1_pipe.predict_proba(ho[features])[:,1]

        # μ0 na control (TRAIN → fit, HO → predict)
        tr_ctrl = tr.loc[tr["treatment"] == 0]
        pre0, _, _ = build_preprocessor(tr_ctrl, features)
        mu0_model = mu_clf()
        mu0_pipe  = Pipeline([("pre", pre0), ("clf", mu0_model)])
        mu0_pipe.fit(tr_ctrl[features], tr_ctrl["y_returned"])
        mu0_oof[ho_idx] = mu0_pipe.predict_proba(ho[features])[:,1]

    # ===================== 3) Pseudo-outcomes D1/D0 (OOF) =================
    D1 = np.zeros(N); D0 = np.zeros(N)
    D1[t==1] = y[t==1] - mu0_oof[t==1]     # treated
    D0[t==0] = mu1_oof[t==0] - y[t==0]     # control

    # ===================== 4) τ1(x), τ0(x) — OOF z IPW ====================
    if HAVE_LGBM:
        tau_reg = lambda: LGBMRegressor(
            force_row_wise=True,
            n_estimators=60, learning_rate=0.05,
            num_leaves=63, min_data_in_leaf=200,
            subsample=0.8, colsample_bytree=0.8,
            objective="regression", random_state=seed, n_jobs=2, verbose=-1
        )
    else:
        from sklearn.ensemble import GradientBoostingRegressor
        tau_reg = lambda: GradientBoostingRegressor(random_state=seed)

    tau1_oof = np.zeros(N)
    tau0_oof = np.zeros(N)

    sw_t_all = 1.0 / e_clip
    sw_c_all = 1.0 / (1.0 - e_clip)

    skf3 = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed+2)
    for tr_idx, ho_idx in skf3.split(df[features], t):
        tr = df.iloc[tr_idx]; ho = df.iloc[ho_idx]

        # τ1: uczymy na treated z TRAIN
        tr_treat_idx = tr.index[tr["treatment"] == 1].to_numpy()
        pre_t1, _, _ = build_preprocessor(df.iloc[tr_treat_idx], features)
        tau1_model = tau_reg()
        tau1_pipe  = Pipeline([("pre", pre_t1), ("reg", tau1_model)])
        tau1_pipe.fit(
            df.iloc[tr_treat_idx][features],
            D1[tr_treat_idx],
            reg__sample_weight=sw_t_all[tr_treat_idx]
        )
        tau1_oof[ho_idx] = tau1_pipe.predict(df.iloc[ho_idx][features])

        # τ0: uczymy na control z TRAIN
        tr_ctrl_idx = tr.index[tr["treatment"] == 0].to_numpy()
        pre_t0, _, _ = build_preprocessor(df.iloc[tr_ctrl_idx], features)
        tau0_model = tau_reg()
        tau0_pipe  = Pipeline([("pre", pre_t0), ("reg", tau0_model)])
        tau0_pipe.fit(
            df.iloc[tr_ctrl_idx][features],
            D0[tr_ctrl_idx],
            reg__sample_weight=sw_c_all[tr_ctrl_idx]
        )
        tau0_oof[ho_idx] = tau0_pipe.predict(df.iloc[ho_idx][features])

    # ===================== 5) Agregacja i kalibracja τ =====================
    tau_raw = e_clip * tau0_oof + (1 - e_clip) * tau1_oof

    ate_diff = y[t==1].mean() - y[t==0].mean()
    ate_ipw  = ipw_ate(y, t, e_hat)
    shift    = float(ate_ipw - np.mean(tau_raw))
    tau_cal  = tau_raw + shift
    return tau_cal, float(ate_ipw)


def run(seed=42):
    rng = np.random.default_rng(seed)
    n = 8000
    x = rng.random(n)
    t = rng.binomial(1, 0.25 + 0.5*x)
    effect = np.where(x < 0.5, 0.16, -0.04)
    y = rng.binomial(1, 0.15 + 0.35*x + t*effect)
    frame = pd.DataFrame(dict(x=x, treatment=t, y_returned=y))
    tau, ate = estimate(frame, ["x"], seed)
    margin, cost = 100.0, 5.0
    selected = tau * margin > cost
    return dict(ipw_ate=ate, true_ate=effect.mean(), selected=selected.mean(),
                simulated_value_per_person=np.mean(selected * (effect * margin - cost)),
                call_all_value_per_person=np.mean(effect * margin - cost))


if __name__ == "__main__":
    print(run())
