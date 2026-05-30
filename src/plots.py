import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_curve(daily_returns: pd.Series):
    equity = (1 + daily_returns.fillna(0)).cumprod()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(equity.index, equity.values)
    ax.set_title("Strategy Equity Curve")
    ax.set_ylabel("Growth of 1")
    ax.grid(True, alpha=0.3)
    return fig
