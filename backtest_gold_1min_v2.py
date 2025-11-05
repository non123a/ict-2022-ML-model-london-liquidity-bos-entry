#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse, os, json
from dataclasses import dataclass, asdict
from typing import Optional, List, Tuple
import numpy as np
import pandas as pd
import optuna

# ---------------------------
# Config defaults
# ---------------------------
DEFAULT_TZ = "America/New_York"
LONDON_START, LONDON_END = "03:00", "07:00"
NY_START, NY_END = "07:00", "12:00"
RISK_PER_TRADE = 100.0
# The penalty for a trade that enters and exits on the same candle.
FLASH_TRADE_PENALTY = 1000

# --- Trade Dataclass (Used for cleaner logging) ---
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
    # New fields for better debug/analysis
    sl_anchor_price: float = 0.0
    bos_pivot_level: float = 0.0


# --- Utility functions (same as your original script) ---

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

def pivot_highs_lows(df: pd.DataFrame, k: int) -> Tuple[pd.Series, pd.Series]:
    if k % 2 == 0: raise ValueError("pivot window must be odd")
    roll_max = df["High"].rolling(k, center=True).max()
    roll_min = df["Low"].rolling(k, center=True).min()
    # Fill NA values (which occur at the edges due to rolling) with False
    return (df["High"]==roll_max).fillna(False), (df["Low"]==roll_min).fillna(False)

def session_slice(day_df: pd.DataFrame, start: pd.Timedelta, end: pd.Timedelta) -> pd.DataFrame:
    d0 = day_df.index[0].normalize()
    s, e = d0 + start, d0 + end
    return day_df.loc[(day_df.index>=s) & (day_df.index<=e)]

def calculate_trends(df_1m: pd.DataFrame, pivot_k_1h=7, pivot_k_4h=7):
    # (Trend calculation logic remains the same)
    df_1h = df_1m.resample("1h").agg({'Open':'first','High':'max','Low':'min','Close':'last'})
    df_4h = df_1m.resample("4h").agg({'Open':'first','High':'max','Low':'min','Close':'last'})

    def detect_trend(df, pivot_k):
        is_ph, is_pl = pivot_highs_lows(df, pivot_k)
        trend_dict = {}
        last_trend = None
        for t in df.index:
            ph_idx = is_ph.loc[:t]
            pl_idx = is_pl.loc[:t]
            if len(ph_idx[ph_idx]) and len(pl_idx[pl_idx]):
                last_ph_t = ph_idx[ph_idx].index[-1]
                last_pl_t = pl_idx[pl_idx].index[-1]
                if last_ph_t > last_pl_t:
                    last_trend = "Downtrend"
                elif last_pl_t > last_ph_t:
                    last_trend = "Uptrend"
            trend_dict[t] = last_trend
        return trend_dict

    trend_1h = detect_trend(df_1h.dropna(), pivot_k_1h)
    trend_4h = detect_trend(df_4h.dropna(), pivot_k_4h)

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


# --- Core Backtest Logic (FIXED SWEEP IDENTIFICATION) ---

def backtest_london_sweep_bos(df, london_window, ny_window, pivot, sl_mult, tp_mult, tf_filter, risk_per_trade):
    """
    Implements the London Sweep -> BOS strategy with a fix to accurately find the 
    time of the FIRST price sweep.
    """

    trend_df = calculate_trends(df)
    df = df.join(trend_df)
    
    trades: List[Trade] = []
    flash_trades = 0
    total_days_triggered = 0

    # Calculate pivots once for the entire dataset for faster lookups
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
        
        # --- NEW SWEEP DETECTION LOGIC ---
        # Look only at the NY session data
        
        # Bullish Sweep (Sweep London Low)
        bullish_sweep_mask = ny["Low"] < london_low
        bullish_sweep_time = bullish_sweep_mask[bullish_sweep_mask].index[0] if bullish_sweep_mask.any() else None

        # Bearish Sweep (Sweep London High)
        bearish_sweep_mask = ny["High"] > london_high
        bearish_sweep_time = bearish_sweep_mask[bearish_sweep_mask].index[0] if bearish_sweep_mask.any() else None

        
        # State tracking for the day
        sweep_taken = False
        bullish_bos_point, bearish_bos_point = None, None
        
        
        # 2. Iterate through NY session for BOS *after* the first sweep
        for t, row in ny.iterrows():
            if sweep_taken: break
            is_bullish, is_bearish = is_valid_trend(row, tf_filter)
            
            # --- Bullish Entry Check (London Low Swept) ---
            if bullish_sweep_time is not None and t >= bullish_sweep_time and is_bullish:
                # 2a. Determine the SL Anchor (Lowest low reached from sweep time up to current candle)
                sweep_range = ny.loc[bullish_sweep_time:t]
                sl_anchor_price = float(sweep_range["Low"].min())
                
                # 2b. Identify the BOS Pivot (Highest high reached from sweep time up to current candle)
                # Find the most recent pivot high *after* the sweep time
                ph_indices = is_ph_full.loc[bullish_sweep_time:t]
                if len(ph_indices[ph_indices]) > 0:
                    last_ph_t = ph_indices[ph_indices].index[-1]
                    bos_pivot_level = float(df.loc[last_ph_t, "High"])
                    
                    # 2c. Check for BOS
                    if row["Close"] > bos_pivot_level:
                        
                        # BOS occurred, ENTRY!
                        entry_time = t
                        entry_price = float(row["Close"]) # Entry at market close
                        
                        raw_sl_price = sl_anchor_price
                        risk_in_price = abs(entry_price - raw_sl_price)
                        sl = entry_price - (risk_in_price * sl_mult)
                        tp = london_high # Target the other side of the London range
                        
                        if abs(entry_price - sl) > 0:
                            trade_size = risk_per_trade / abs(entry_price - sl)
                        else:
                            trade_size = 0
                        
                        trade = Trade(
                            day=pd.Timestamp(day), side="long", entry_time=entry_time, entry_price=entry_price,
                            sl=sl, tp=tp, sweep_level=london_low, sweep_time=bullish_sweep_time,
                            bos_time=t, risk_in_price=risk_in_price,
                            four_h_trend=row.get("4h_trend", "NA"), one_h_trend=row.get("1h_trend", "NA"),
                            sl_anchor_price=sl_anchor_price, bos_pivot_level=bos_pivot_level
                        )
                        sweep_taken = True
                        break # Exit the loop to process trade exit

            # --- Bearish Entry Check (London High Swept) ---
            if bearish_sweep_time is not None and t >= bearish_sweep_time and is_bearish:
                # 2a. Determine the SL Anchor (Highest high reached from sweep time up to current candle)
                sweep_range = ny.loc[bearish_sweep_time:t]
                sl_anchor_price = float(sweep_range["High"].max())

                # 2b. Identify the BOS Pivot (Lowest low reached from sweep time up to current candle)
                # Find the most recent pivot low *after* the sweep time
                pl_indices = is_pl_full.loc[bearish_sweep_time:t]
                if len(pl_indices[pl_indices]) > 0:
                    last_pl_t = pl_indices[pl_indices].index[-1]
                    bos_pivot_level = float(df.loc[last_pl_t, "Low"])
                    
                    # 2c. Check for BOS
                    if row["Close"] < bos_pivot_level:
                        
                        # BOS occurred, ENTRY!
                        entry_time = t
                        entry_price = float(row["Close"]) # Entry at market close
                        
                        raw_sl_price = sl_anchor_price
                        risk_in_price = abs(raw_sl_price - entry_price)
                        sl = entry_price + (risk_in_price * sl_mult)
                        tp = london_low # Target the other side of the London range

                        if abs(sl - entry_price) > 0:
                            trade_size = risk_per_trade / abs(sl - entry_price)
                        else:
                            trade_size = 0
                            
                        trade = Trade(
                            day=pd.Timestamp(day), side="short", entry_time=entry_time, entry_price=entry_price,
                            sl=sl, tp=tp, sweep_level=london_high, sweep_time=bearish_sweep_time,
                            bos_time=t, risk_in_price=risk_in_price,
                            four_h_trend=row.get("4h_trend", "NA"), one_h_trend=row.get("1h_trend", "NA"),
                            sl_anchor_price=sl_anchor_price, bos_pivot_level=bos_pivot_level
                        )
                        sweep_taken = True
                        break # Exit the loop to process trade exit

        # 3. Process Trade Exit (remains largely the same)
        if sweep_taken:
            total_days_triggered += 1
            exit_time, exit_price, exit_reason = None, None, None
            
            # Recalculate trade_size
            risk_price_diff = abs(trade.entry_price - trade.sl)
            if trade.side == "long":
                 risk_price_diff = abs(trade.entry_price - trade.sl)
            else: # short
                 risk_price_diff = abs(trade.sl - trade.entry_price)
            
            if risk_price_diff > 0:
                trade_size = risk_per_trade / risk_price_diff
            else:
                trade_size = 0

            post = ny.loc[ny.index >= trade.entry_time] 

            for tt, rr in post.iterrows():
                # Check for SL
                if trade.side == "long" and rr["Low"] <= trade.sl:
                    exit_time, exit_price, exit_reason = tt, trade.sl, "sl"
                    pnl_dollars = (trade.sl - trade.entry_price) * trade_size
                    rr_val = pnl_dollars / risk_per_trade
                    break
                elif trade.side == "short" and rr["High"] >= trade.sl:
                    exit_time, exit_price, exit_reason = tt, trade.sl, "sl"
                    pnl_dollars = (trade.entry_price - trade.sl) * trade_size
                    rr_val = pnl_dollars / risk_per_trade
                    break

                # Check for TP
                if trade.side == "long" and rr["High"] >= trade.tp:
                    exit_time, exit_price, exit_reason = tt, trade.tp, "tp"
                    pnl_dollars = (trade.tp - trade.entry_price) * trade_size
                    rr_val = pnl_dollars / risk_per_trade
                    break
                elif trade.side == "short" and rr["Low"] <= trade.tp:
                    exit_time, exit_price, exit_reason = tt, trade.tp, "tp"
                    pnl_dollars = (trade.entry_price - trade.tp) * trade_size
                    rr_val = pnl_dollars / risk_per_trade
                    break
            
            # If no exit, close at end of NY session
            if exit_time is None:
                exit_time = ny.index[-1]
                exit_price = float(ny.iloc[-1]["Close"])
                exit_reason = "close"
                if trade.side == "long":
                    pnl_dollars = (exit_price - trade.entry_price) * trade_size
                else: # short
                    pnl_dollars = (trade.entry_price - exit_price) * trade_size
                rr_val = 0.0

            if exit_time == trade.entry_time:
                flash_trades += 1
            
            # Finalize trade
            trade.exit_time = exit_time
            trade.exit_price = exit_price
            trade.exit_reason = exit_reason
            trade.pnl_dollars = pnl_dollars
            trade.rr = rr_val
            trades.append(trade)

    if trades:
        # Convert list of dataclass objects to DataFrame
        tdf = pd.DataFrame([asdict(t) for t in trades]).sort_values("entry_time").reset_index(drop=True)
        wins = int((tdf["exit_reason"] == "tp").sum())
        losses = int((tdf["exit_reason"] == "sl").sum())
        closes = int((tdf["exit_reason"] == "close").sum())
        wr = 100.0 * wins / max(1, wins + losses)
        summary = {
            "trades": len(tdf),
            "wins": wins,
            "losses": losses,
            "closed_no_hit": closes,
            "win_rate_pct": wr,
            "net_pnl_dollars": float(tdf["pnl_dollars"].sum()),
            "days_triggered": total_days_triggered,
            "flash_trades": flash_trades,
        }
    else:
        tdf = pd.DataFrame()
        summary = {
            "trades": 0, "wins": 0, "losses": 0, "closed_no_hit": 0,
            "win_rate_pct": 0.0, "net_pnl_dollars": 0.0, "days_triggered": 0,
            "flash_trades": flash_trades
        }
    
    return tdf, summary

# --- Optuna objective and main() functions remain the same ---
def objective(trial, df_train, london_window, ny_window, risk_per_trade):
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
        risk_per_trade=risk_per_trade
    )
    
    penalty = summary["flash_trades"] * FLASH_TRADE_PENALTY
    return summary["net_pnl_dollars"] - penalty

def main():
    print("Starting...")
    args = parse_args()
    london_window = parse_window(args.london)
    ny_window = parse_window(args.ny)

    # --- Create output directory if it doesn't exist ---
    os.makedirs(args.outdir, exist_ok=True)
    study_db_path = f"sqlite:///{os.path.join(args.outdir, 'study.db')}"

    print("Loading data...")
    df = load_mt_csv(args.excel, args.tz)

    split_idx = int(len(df) * 0.7)
    df_train = df.iloc[:split_idx]
    df_test = df.iloc[split_idx:]

    print(f"Running optimization on {len(df_train)} candles (70% of data)...")
    study = optuna.create_study(
        direction="maximize",
        storage=study_db_path,  # Save study to a file
        study_name="london-sweep-bos-backtest",
        load_if_exists=True
    )
    study.optimize(lambda trial: objective(trial, df_train, london_window, ny_window, args.risk), n_trials=200)

    print("\n✅ Optimization complete.")
    print("📈 Best parameters found:", study.best_params)
    print("📊 Best profit (adjusted for penalties):", study.best_value)

    # --- Get final results for saving ---
    trades_train_df, summary_train = backtest_london_sweep_bos(
        df_train,
        london_window=london_window,
        ny_window=ny_window,
        **study.best_params,
        risk_per_trade=args.risk
    )
    trades_test_df, summary_test = backtest_london_sweep_bos(
        df_test,
        london_window=london_window,
        ny_window=ny_window,
        **study.best_params,
        risk_per_trade=args.risk
    )

    # --- Prepare and save results to files ---
    print("\nSaving detailed results...")
    
    results = {
        "best_parameters": study.best_params,
        "summary_train": summary_train,
        "summary_test": summary_test,
    }
    
    # Clean up results dictionary for JSON saving
    for k, v in results["best_parameters"].items():
        if isinstance(v, np.float64):
            results["best_parameters"][k] = float(v)

    # Save to JSON
    json_path = os.path.join(args.outdir, "results.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=4)
        
    # Save trade logs to CSV
    if not trades_train_df.empty:
        trades_train_df.to_csv(os.path.join(args.outdir, "trades_train.csv"))
    if not trades_test_df.empty:
        trades_test_df.to_csv(os.path.join(args.outdir, "trades_test.csv"))
        
    print("\n🚀 All results saved!")
    print(f"Results summary: {json_path}")
    print(f"Training trade log: {os.path.join(args.outdir, 'trades_train.csv')}")
    print(f"Test trade log: {os.path.join(args.outdir, 'trades_test.csv')}")
    print("\nBacktest complete.")

if __name__=="__main__":
    main()