import yfinance as yf
import pandas as pd

def tot_ret(sym, start, end):
    d = yf.download(sym, start=start, end=end, auto_adjust=True, progress=False)
    if d.empty:
        return None
    c = d['Close']
    if hasattr(c, 'columns'):
        c = c.iloc[:,0]
    first, last = float(c.iloc[0]), float(c.iloc[-1])
    return first, last, (last/first - 1.0)*100, len(c)

# Backtest window per CLAUDE.md: Feb 2024 - Nov 2025
for label, start, end in [
    ("Backtest window Feb2024-Nov2025", "2024-02-01", "2025-11-30"),
    ("Calendar 2024", "2024-01-01", "2024-12-31"),
    ("Calendar 2025 YTD", "2025-01-01", "2025-12-10"),
    ("Trailing 2yr", "2023-12-10", "2025-12-10"),
]:
    r = tot_ret("SPY", start, end)
    if r:
        f,l,ret,n = r
        print(f"{label:38s} SPY {f:8.2f} -> {l:8.2f}  total {ret:+6.1f}%  ({n} days)")
    else:
        print(f"{label}: no data")
