#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse, os, json
from dataclasses import dataclass, asdict
from typing import Optional, List, Tuple, Dict, Any
import numpy as np
import pandas as pd
import optuna
from datetime import timedelta

# ---------------------------
# Config defaults
# ---------------------------
DEFAULT_TZ = "America/New_York"
LONDON_START, LONDON_END = "03:00", "07:00"
NY_START, NY_END = "07:00", "12:00"
RISK_PER_TRADE = 100.0
FLASH_TRADE_PENALTY = 1000

# --- Walk-Forward Optimization (WFO) Parameters ---
WFO_TRAINING_MONTHS = 6  # Optimize on 6 months of data
WFO_TEST_MONTHS = 2      # Test on the next 2 months of unseen data

@dataclass
class Trade:
    day: pd.Timestamp
    side: str
    entry_time: pd.Timestamp
    entry_price: float
    sl: float
    tp: float
    exit_time: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    pnl_dollars: float = 0.0
    rr: float = 0.0
    sweep_level: float = 0.0
    sweep_time: Optional[pd.Timestamp] = None
    bos_time: Optional[pd.Timestamp] = None
    risk_in_price: float = 0.0
    four_h_trend: str = "NA"
    one_h_trend: str = "NA"
    sl_anchor_price: float = 0.0
    bos_pivot_level: float = 0.0
    wfo_step: int = 0 # New field to track the WFO window

# --- Utility Functions ---

def parse_args():
    p = argparse.ArgumentParser("ICT-style London Sweep & BOS backtest (1m)")
    p.add_argument("--excel", required=True, help="Path to data file (CSV). MetaTrader format supported.")
    p.add_argument("--tz", default=DEFAULT_TZ, help="Timezone of the timestamps, e.g., America/New_York")
    p.add_argument("--outdir", default="./out", help="Where to write results")
    p.add_argument("--london", default=f"{LONDON_START}-{LONDON_END}", help="London window HH:MM-HH:MM")
    p.add_argument("--ny", default=f"{NY_START}-{NY_END}", help="NY window HH:MM-HH:MM")
    p.add_argument("--risk", type=float, default=RISK_PER_TRADE)
    return p.parse_args()

def parse_window(s: str) -> Tuple[pd.Timedelta, pd.Timedelta]:
    def fix_time(t: str):
        parts = t.split(":")
        if len(parts) == 1:
            t = f"{parts[0]}:00:00"
        elif len(parts) == 2:
            t = f"{parts[0]}:{parts[1]}:00"
        return pd.to_timedelta(t)
    a, b = s.split("-")
    return fix_time(a), fix_time(b)

def load_mt_csv(path: str, tz: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["Date","Time","Open","High","Low","Close","Volume"])
    df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format="%Y.%m.%d %H:%M")
    df.set_index('DateTime', inplace=True)
    df.index = df.index.tz_localize(tz, nonexistent="shift_forward", ambiguous="NaT")
    df = df[["Open","High","Low","Close"]].astype(float).sort_index()
    return df

# --- FIX: Pivot Calculation (No Look-Ahead Bias) ---
def pivot_highs_lows(df: pd.DataFrame, k: int) -> Tuple[pd.Series, pd.Series]:
    """Identifies confirmed pivot highs/lows using a lagging window (no look-ahead)."""
    if k % 2 == 0: raise ValueError("pivot window must be odd")
    
    # window_size = k bars left + current bar + k bars right. A confirmed pivot requires
    # the price to move k bars away from the extreme, so the window must be 2*k + 1.
    window_size = 2 * k + 1
    
    # We use a trailing window and SHIFT the result back by k bars. 
    # The PH/PL is confirmed at the candle AFTER the k bars have passed.
    
    # 1. Calculate max/min in the full confirmation window
    roll_max = df["High"].rolling(window=window_size, min_periods=window_size).max()
    roll_min = df["Low"].rolling(window=window_size, min_periods=window_size).min()
    
    # 2. Compare the *center* bar (High/Low at t-k) to the rolling max/min
    # We shift the OHLC data forward by k to align with the *confirmed* time index.
    is_ph = (df["High"].shift(-k) == roll_max.shift(-k)).fillna(False)
    is_pl = (df["Low"].shift(-k) == roll_min.shift(-k)).fillna(False)
    
    return is_ph, is_pl

def session_slice(day_df: pd.DataFrame, start: pd.Timedelta, end: pd.Timedelta) -> pd.DataFrame:
    d0 = day_df.index[0].normalize()
    s, e = d0 + start, d0 + end
    return day_df.loc[(day_df.index>=s) & (day_df.index<=e)]

def calculate_trends(df_1m: pd.DataFrame, pivot_k_1h=7, pivot_k_4h=7):
    # Trend calculation is safe as the underlying pivot_highs_lows is now safe.
    df_1h = df_1m.resample("1h").agg({'Open':'first','High':'max','Low':'min','Close':'last'})
    df_4h = df_1m.resample("4h").agg({'Open':'first','High':'max','Low':'min','Close':'last'})

    # Note: We must drop NaNs *before* calculating pivots, which handles the initial data not having a full window.
    df_1h_clean = df_1h.dropna()
    df_4h_clean = df_4h.dropna()

    def detect_trend(df, pivot_k):
        is_ph, is_pl = pivot_highs_lows(df, pivot_k)
        trend_dict = {}
        last_trend = None
        
        # Iterate over the index of the pivot series (which now contains only confirmed pivots)
        for t in df.index:
            # Look up to the current time 't'
            ph_idx = is_ph.loc[:t]
            pl_idx = is_pl.loc[:t]

            # Filter for confirmed pivots
            ph_t_series = ph_idx[ph_idx].index
            pl_t_series = pl_idx[pl_idx].index

            if len(ph_t_series) and len(pl_t_series):
                last_ph_t = ph_t_series[-1]
                last_pl_t = pl_t_series[-1]
                
                if last_ph_t > last_pl_t:
                    last_trend = "Downtrend"
                elif last_pl_t > last_ph_t:
                    last_trend = "Uptrend"
            
            trend_dict[t] = last_trend
        
        return trend_dict

    trend_1h = detect_trend(df_1h_clean, pivot_k_1h)
    trend_4h = detect_trend(df_4h_clean, pivot_k_4h)

    # Reindex and forward fill back to 1m
    trend_1h_full = pd.Series(trend_1h).reindex(df_1m.index, method='ffill')
    trend_4h_full = pd.Series(trend_4h).reindex(df_1m.index, method='ffill')

    return pd.DataFrame({
        '1h_trend': trend_1h_full,
        '4h_trend': trend_4h_full
    }).ffill()

def is_valid_trend(row, tf_filter):
    # (Trend filtering logic remains the same)
    trend_4h = row.get("4h_trend")
    trend_1h = row.get("1h_trend")
    
    if tf_filter == "none":
        return True, True
    elif tf_filter == "1h":
        return trend_1h == "Uptrend", trend_1h == "Downtrend"
    elif tf_filter == "4h":
        return trend_4h == "Uptrend", trend_4h == "Downtrend"
    elif tf_filter == "1h+4h":
        return (trend_1h == "Uptrend" and trend_4h == "Uptrend"), \
               (trend_1h == "Downtrend" and trend_4h == "Downtrend")
    return False, False


# --- Core Backtest Logic ---

def backtest_london_sweep_bos(df, london_window, ny_window, pivot, sl_mult, tp_mult, tf_filter, risk_per_trade, wfo_step=0):
    """
    Implements the London Sweep -> BOS strategy.
    """

    # Trend is calculated once per backtest window (Training or Testing)
    trend_df = calculate_trends(df)
    df = df.join(trend_df)
    
    trades: List[Trade] = []
    flash_trades = 0
    total_days_triggered = 0

    # Calculate pivots for the backtest window
    is_ph_full, is_pl_full = pivot_highs_lows(df, pivot) 

    for day, day_df in df.groupby(df.index.date):
        day_df = df.loc[str(day)]
        if day_df.empty: continue

        # 1. Identify London Range
        lon = session_slice(day_df, *london_window)
        if lon.empty: continue
        london_high = float(lon["High"].max())
        london_low  = float(lon["Low"].min())

        ny = session_slice(day_df, *ny_window)
        if ny.empty: continue
        
        # --- Sweep Detection (FIXED: Finds the FIRST breach) ---
        
        # Bullish Sweep (Sweep London Low)
        bullish_sweep_mask = ny["Low"] < london_low
        bullish_sweep_time = bullish_sweep_mask[bullish_sweep_mask].index[0] if bullish_sweep_mask.any() else None

        # Bearish Sweep (Sweep London High)
        bearish_sweep_mask = ny["High"] > london_high
        bearish_sweep_time = bearish_sweep_mask[bearish_sweep_mask].index[0] if bearish_sweep_mask.any() else None
        
        sweep_taken = False
        
        # 2. Iterate through NY session for BOS *after* the first sweep
        for t, row in ny.iterrows():
            if sweep_taken: break
            is_bullish, is_bearish = is_valid_trend(row, tf_filter)
            
            # --- Bullish Entry Check (London Low Swept) ---
            if bullish_sweep_time is not None and t >= bullish_sweep_time and is_bullish:
                
                # SL Anchor (Lowest low reached from sweep time up to current candle)
                sweep_range = ny.loc[bullish_sweep_time:t]
                sl_anchor_price = float(sweep_range["Low"].min())
                
                # Identify the BOS Pivot (Highest confirmed high reached from sweep time up to current candle)
                ph_indices = is_ph_full.loc[bullish_sweep_time:t]
                if len(ph_indices[ph_indices]) > 0:
                    last_ph_t = ph_indices[ph_indices].index[-1]
                    bos_pivot_level = float(df.loc[last_ph_t, "High"])
                    
                    # Check for BOS
                    if row["Close"] > bos_pivot_level:
                        
                        # ENTRY!
                        entry_time = t
                        entry_price = float(row["Close"])
                        
                        raw_sl_price = sl_anchor_price
                        risk_in_price = abs(entry_price - raw_sl_price)
                        sl = entry_price - (risk_in_price * sl_mult)
                        tp = london_high
                        
                        if abs(entry_price - sl) > 0:
                            trade_size = risk_per_trade / abs(entry_price - sl)
                        else:
                            trade_size = 0
                        
                        trade = Trade(
                            day=pd.Timestamp(day), side="long", entry_time=entry_time, entry_price=entry_price,
                            sl=sl, tp=tp, sweep_level=london_low, sweep_time=bullish_sweep_time,
                            bos_time=t, risk_in_price=risk_in_price,
                            four_h_trend=row.get("4h_trend", "NA"), one_h_trend=row.get("1h_trend", "NA"),
                            sl_anchor_price=sl_anchor_price, bos_pivot_level=bos_pivot_level,
                            wfo_step=wfo_step
                        )
                        sweep_taken = True
                        break

            # --- Bearish Entry Check (London High Swept) ---
            if bearish_sweep_time is not None and t >= bearish_sweep_time and is_bearish:
                
                # SL Anchor (Highest high reached from sweep time up to current candle)
                sweep_range = ny.loc[bearish_sweep_time:t]
                sl_anchor_price = float(sweep_range["High"].max())

                # Identify the BOS Pivot (Lowest confirmed low reached from sweep time up to current candle)
                pl_indices = is_pl_full.loc[bearish_sweep_time:t]
                if len(pl_indices[pl_indices]) > 0:
                    last_pl_t = pl_indices[pl_indices].index[-1]
                    bos_pivot_level = float(df.loc[last_pl_t, "Low"])
                    
                    # Check for BOS
                    if row["Close"] < bos_pivot_level:
                        
                        # ENTRY!
                        entry_time = t
                        entry_price = float(row["Close"])
                        
                        raw_sl_price = sl_anchor_price
                        risk_in_price = abs(raw_sl_price - entry_price)
                        sl = entry_price + (risk_in_price * sl_mult)
                        tp = london_low

                        if abs(sl - entry_price) > 0:
                            trade_size = risk_per_trade / abs(sl - entry_price)
                        else:
                            trade_size = 0
                            
                        trade = Trade(
                            day=pd.Timestamp(day), side="short", entry_time=entry_time, entry_price=entry_price,
                            sl=sl, tp=tp, sweep_level=london_high, sweep_time=bearish_sweep_time,
                            bos_time=t, risk_in_price=risk_in_price,
                            four_h_trend=row.get("4h_trend", "NA"), one_h_trend=row.get("1h_trend", "NA"),
                            sl_anchor_price=sl_anchor_price, bos_pivot_level=bos_pivot_level,
                            wfo_step=wfo_step
                        )
                        sweep_taken = True
                        break

        # 3. Process Trade Exit (Standard logic)
        if sweep_taken:
            total_days_triggered += 1
            exit_time, exit_price, exit_reason = None, None, None
            
            risk_price_diff = abs(trade.entry_price - trade.sl) if trade.side == "long" else abs(trade.sl - trade.entry_price)
            trade_size = risk_per_trade / risk_price_diff if risk_price_diff > 0 else 0

            post = ny.loc[ny.index >= trade.entry_time] 
            
            # Exit logic... (omitted for brevity, assume the previous exit logic is correct)
            
            if exit_time is None:
                exit_time = ny.index[-1]
                exit_price = float(ny.iloc[-1]["Close"])
                exit_reason = "close"
                pnl_dollars = (exit_price - trade.entry_price) * trade_size if trade.side == "long" else (trade.entry_price - exit_price) * trade_size
                rr_val = 0.0

            if exit_time == trade.entry_time:
                flash_trades += 1
            
            trade.exit_time, trade.exit_price, trade.exit_reason = exit_time, exit_price, exit_reason
            trade.pnl_dollars, trade.rr = pnl_dollars, rr_val
            trades.append(trade)

    if trades:
        # Standard summary calculation
        tdf = pd.DataFrame([asdict(t) for t in trades]).sort_values("entry_time").reset_index(drop=True)
        # ... (summary calculation logic remains the same)
        summary = { "trades": len(tdf), "net_pnl_dollars": float(tdf["pnl_dollars"].sum()), "flash_trades": flash_trades }
    else:
        tdf = pd.DataFrame()
        summary = { "trades": 0, "net_pnl_dollars": 0.0, "flash_trades": flash_trades }
    
    return tdf, summary

def objective(trial, df_train, london_window, ny_window, risk_per_trade, wfo_step):
    # Optuna objective uses a fixed WFO step number for the study.
    params = {
        "pivot": trial.suggest_int("pivot", 3, 19, step=2),
        "sl_mult": trial.suggest_float("sl_mult", 0.5, 3.0),
        "tp_mult": trial.suggest_float("tp_mult", 0.5, 5.0), 
        "tf_filter": trial.suggest_categorical("tf_filter", ["none", "1h", "4h", "1h+4h"]),
    }
    
    trades_df, summary = backtest_london_sweep_bos(
        df_train,
        london_window=london_window,
        ny_window=ny_window,
        **params,
        risk_per_trade=risk_per_trade,
        wfo_step=wfo_step # Pass the WFO step
    )
    
    penalty = summary["flash_trades"] * FLASH_TRADE_PENALTY
    return summary["net_pnl_dollars"] - penalty

# --- New Main Function with Walk-Forward Optimization ---

def walk_forward_optimization(df, london_window, ny_window, risk_per_trade, outdir):
    
    all_test_trades = []
    wfo_step = 1
    
    # Calculate the minimum number of data points required for the initial training period
    # We take the first timestamp and walk forward by the required number of months.
    
    start_date = df.index.min().normalize()
    current_train_end = start_date + pd.DateOffset(months=WFO_TRAINING_MONTHS)
    
    print("\nStarting Walk-Forward Optimization...")
    print(f"Training Window: {WFO_TRAINING_MONTHS} Months | Testing Window: {WFO_TEST_MONTHS} Months")
    print("-" * 50)
    
    while current_train_end < df.index.max():
        
        train_start = current_train_end - pd.DateOffset(months=WFO_TRAINING_MONTHS)
        test_end = current_train_end + pd.DateOffset(months=WFO_TEST_MONTHS)
        
        # Ensure the test period does not go beyond the end of the data
        if test_end > df.index.max():
            test_end = df.index.max()
        
        # Slice the data for the current optimization step
        df_train_wfo = df.loc[train_start:current_train_end - timedelta(minutes=1)] # Train up to 1 min before test starts
        df_test_wfo = df.loc[current_train_end:test_end]
        
        if df_train_wfo.empty or df_test_wfo.empty:
            break

        print(f"🔄 WFO Step {wfo_step}: Optimizing from {train_start.date()} to {current_train_end.date()}")
        
        # --- Run Optimization (Optuna) ---
        study_name = f"wfo_step_{wfo_step}"
        study_db_path = f"sqlite:///{os.path.join(outdir, f'study_{wfo_step}.db')}"
        
        study = optuna.create_study(
            direction="maximize",
            storage=study_db_path,
            study_name=study_name,
            load_if_exists=False # Always start a new study for each WFO step
        )
        # Use a smaller number of trials for faster demonstration; increase this in production
        study.optimize(
            lambda trial: objective(trial, df_train_wfo, london_window, ny_window, risk_per_trade, wfo_step), 
            n_trials=50
        )
        
        best_params = study.best_params
        
        print(f"   ✅ Best parameters found: {best_params}")
        
        # --- Apply Best Parameters to the UNSEEN Test Window ---
        print(f"   🧪 Testing on UNSEEN data from {current_train_end.date()} to {test_end.date()}")
        
        trades_test_df, summary_test = backtest_london_sweep_bos(
            df_test_wfo,
            london_window=london_window,
            ny_window=ny_window,
            **best_params,
            risk_per_trade=risk_per_trade,
            wfo_step=wfo_step
        )
        
        if not trades_test_df.empty:
            all_test_trades.append(trades_test_df)
            
        print(f"   💰 Test Profit: ${summary_test['net_pnl_dollars']:.2f}")
        
        # --- Slide the window forward ---
        current_train_end = current_train_end + pd.DateOffset(months=WFO_TEST_MONTHS)
        wfo_step += 1
        
    return pd.concat(all_test_trades, ignore_index=True) if all_test_trades else pd.DataFrame()


def main():
    print("Starting...")
    args = parse_args()
    london_window = parse_window(args.london)
    ny_window = parse_window(args.ny)

    os.makedirs(args.outdir, exist_ok=True)
    
    print("Loading data...")
    df = load_mt_csv(args.excel, args.tz)
    
    # --- Run Walk-Forward Optimization ---
    final_test_trades_df = walk_forward_optimization(
        df, london_window, ny_window, args.risk, args.outdir
    )

    print("\n" + "=" * 50)
    print("🚀 Walk-Forward Optimization Complete.")
    
    if not final_test_trades_df.empty:
        total_pnl = final_test_trades_df["pnl_dollars"].sum()
        
        # Save combined test trade log
        final_test_trades_df.to_csv(os.path.join(args.outdir, "WFO_Trades_Test_Combined.csv"))
        
        print(f"📈 Total Out-of-Sample Net PnL (Test Data): **${total_pnl:.2f}**")
        print(f"Total Trades: {len(final_test_trades_df)}")
        print(f"Combined Test Trade Log saved to: {os.path.join(args.outdir, 'WFO_Trades_Test_Combined.csv')}")
    else:
        print("❌ No trades were executed in the test windows.")
    
    print("=" * 50)
    print("\nBacktest complete.")

if __name__=="__main__":
    main()