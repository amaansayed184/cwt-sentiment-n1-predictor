"""Train and validate the three model families.

Models
------
1. ``naive``      - predict "price at n+1 = price at n" (the bar's own close).
                    Any model that cannot beat this has no edge.
2. ``ridge``      - linear regression with L2 regularisation on standardised
                    features; stable on small samples.
3. ``gbm``        - gradient boosting (LightGBM, or sklearn's fallback) which
                    can pick up non-linear interactions.

Each learned model is trained twice: **with** sentiment features and
**without**, so the report can answer the real question - does sentiment add
anything beyond price history?

Everything is evaluated out-of-sample with the walk-forward splitter; nothing
is tuned on the test folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import Config
from src.features.build import ALL_FEATURES, PRICE_FEATURES
from src.logutil import get_logger
from src.model.validate import walk_forward_splits

log = get_logger("model")


def _make_model(name: str, cfg: Config):
    """Instantiate a fresh estimator for one fold."""
    m = cfg.model_cfg
    if name == "ridge":
        return Pipeline([
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=float(m.get("ridge_alpha", 1.0)))),
        ])
    if name == "gbm":
        try:
            from lightgbm import LGBMRegressor

            return LGBMRegressor(
                n_estimators=int(m.get("gbm_estimators", 200)),
                learning_rate=float(m.get("gbm_learning_rate", 0.05)),
                max_depth=int(m.get("gbm_max_depth", 3)),
                min_child_samples=10,
                subsample=0.9,
                verbose=-1,
                random_state=42,
            )
        except Exception:                       # lightgbm not installed
            from sklearn.ensemble import GradientBoostingRegressor

            return GradientBoostingRegressor(
                n_estimators=int(m.get("gbm_estimators", 200)),
                learning_rate=float(m.get("gbm_learning_rate", 0.05)),
                max_depth=int(m.get("gbm_max_depth", 3)),
                random_state=42,
            )
    raise ValueError(f"unknown model {name}")


def metrics(pred_price: np.ndarray, actual_price: np.ndarray,
            pred_ret: np.ndarray, actual_ret: np.ndarray,
            has_direction: bool = True) -> dict:
    """Out-of-sample error and directional accuracy.

    ``rmse_pct`` is RMSE expressed as a percentage of the average price. It is
    the fair way to compare across tickers: a 10,000 KRW error is trivial for
    Samsung and enormous for HSBC, so pooling raw price errors across exchanges
    would let the most expensive stock decide the result.
    """
    err = pred_price - actual_price
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    pct_err = err / actual_price
    mape = float(np.mean(np.abs(pct_err)) * 100)
    # Pooled normalised error: RMSE of percentage errors. Dividing a pooled RMSE
    # by a pooled average price would let Samsung's KRW price dominate HSBC's.
    rmse_pct = float(np.sqrt(np.mean(pct_err ** 2)) * 100)
    if has_direction:
        directional = np.sign(pred_ret) == np.sign(actual_ret)
        dir_acc = float(np.mean(directional) * 100)
    else:
        # The naive model predicts a zero return, so it has no direction to be
        # right about; reporting a number here would be misleading.
        dir_acc = float("nan")
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "mape": round(mape, 4),
            "rmse_pct": round(rmse_pct, 4),
            "dir_acc": round(dir_acc, 2) if has_direction else None,
            "n_preds": int(len(err))}


def run_validation(table: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward evaluation of every model variant.

    Returns ``(predictions, metrics_table)``.
    """
    if table.empty:
        return pd.DataFrame(), pd.DataFrame()

    m = cfg.model_cfg
    n_times = table["bar_start_utc"].nunique()
    # Adapt the windows to the data we actually have, and say so.
    min_train = int(m.get("min_train_bars", 60))
    test_window = int(m.get("test_window_bars", 20))
    if n_times <= min_train + test_window:
        min_train = max(8, int(n_times * 0.5))
        test_window = max(2, int(n_times * 0.1))
        log.warning("only %d bars: shrinking walk-forward to min_train=%d, test_window=%d",
                    n_times, min_train, test_window)

    splits = walk_forward_splits(table["bar_start_utc"], min_train, test_window)
    if not splits:
        log.error("not enough bars for a single walk-forward fold - no model results")
        return pd.DataFrame(), pd.DataFrame()
    log.info("walk-forward: %d folds, %d bars", len(splits), n_times)

    variants = [
        ("naive", None),
        ("ridge", "with"),
        ("ridge", "without"),
        ("gbm", "with"),
        ("gbm", "without"),
    ]

    pred_frames: list[pd.DataFrame] = []
    metric_rows: list[dict] = []

    for model_name, sentiment in variants:
        cols = ALL_FEATURES if sentiment == "with" else PRICE_FEATURES
        oos: list[pd.DataFrame] = []

        for fold, (train_idx, test_idx) in enumerate(splits, start=1):
            train = table.iloc[train_idx]
            test = table.iloc[test_idx]
            if test.empty:
                continue

            if model_name == "naive":
                pred_ret = np.zeros(len(test))
            else:
                model = _make_model(model_name, cfg)
                # Impute NaNs with 0 (a missing sentiment/volume value means "no news").
                X_train = train[cols].astype(float).fillna(0.0)
                y_train = train["next_ret"].astype(float)
                X_test = test[cols].astype(float).fillna(0.0)
                try:
                    model.fit(X_train, y_train)
                    pred_ret = model.predict(X_test)
                except Exception as exc:
                    log.warning("%s fold %d failed: %s", model_name, fold, exc)
                    continue

            fold_df = test[["ticker", "exchange", "bar_start_utc", "close", "next_close",
                            "next_ret"]].copy()
            fold_df["model"] = model_name
            fold_df["sentiment"] = sentiment or "n/a"
            fold_df["fold"] = fold
            fold_df["pred_ret"] = pred_ret
            fold_df["pred_close"] = fold_df["close"] * (1.0 + fold_df["pred_ret"])
            oos.append(fold_df)

        if not oos:
            continue
        result = pd.concat(oos, ignore_index=True)
        pred_frames.append(result)
        row = {"model": model_name, "sentiment_features": sentiment or "n/a"}
        row.update(metrics(result["pred_close"].to_numpy(), result["next_close"].to_numpy(),
                           result["pred_ret"].to_numpy(), result["next_ret"].to_numpy(),
                           has_direction=(model_name != "naive")))
        metric_rows.append(row)
        log.info("  %-6s sentiment=%-7s RMSE%%=%.4f dir=%s",
                 model_name, sentiment, row["rmse_pct"],
                 "n/a" if row["dir_acc"] is None else f"{row['dir_acc']:.1f}%")

    predictions = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    metrics_df = pd.DataFrame(metric_rows)
    return predictions, metrics_df


def metrics_by_ticker(predictions: pd.DataFrame) -> pd.DataFrame:
    """Same metrics, computed per ticker.

    Pooled metrics mix a 195,000 KRW stock with a 130 HKD stock, so one ticker
    can dominate. Per-ticker numbers show where a model actually helps.
    """
    if predictions.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    for (model, sentiment, ticker), g in predictions.groupby(
            ["model", "sentiment", "ticker"]):
        row = {"model": model, "sentiment_features": sentiment, "ticker": ticker}
        row.update(metrics(g["pred_close"].to_numpy(), g["next_close"].to_numpy(),
                           g["pred_ret"].to_numpy(), g["next_ret"].to_numpy(),
                           has_direction=(model != "naive")))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["ticker", "model", "sentiment_features"])


def next_bar_forecast(table: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Fit on *all* history and predict the genuinely unknown next bar.

    This is the "live" n+1 number shown in the report; it is never used for
    validation (there is no actual value to compare it with yet).
    """
    if table.empty:
        return pd.DataFrame()
    rows: list[dict] = []
    for ticker, g in table.groupby("ticker"):
        g = g.sort_values("bar_start_utc")
        latest = g.iloc[-1]
        out = {
            "ticker": ticker,
            "exchange": latest.get("exchange"),
            "last_bar_end_utc": latest["bar_end_utc"],
            "last_close": float(latest["close"]),
        }
        for name in ("ridge", "gbm"):
            try:
                model = _make_model(name, cfg)
                model.fit(g[ALL_FEATURES].astype(float).fillna(0.0),
                          g["next_ret"].astype(float))
                pred_ret = float(model.predict(latest[ALL_FEATURES].astype(float)
                                               .fillna(0.0).to_frame().T)[0])
            except Exception as exc:
                log.warning("forecast %s failed for %s: %s", name, ticker, exc)
                pred_ret = 0.0
            out[f"{name}_pred_ret"] = round(pred_ret, 6)
            out[f"{name}_pred_close"] = round(out["last_close"] * (1 + pred_ret), 3)
        rows.append(out)
    return pd.DataFrame(rows)
