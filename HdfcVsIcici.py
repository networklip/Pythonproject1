import yfinance as yf

# Download HDFC and ICICI data
tickers = ["HDFCBANK.NS", "ICICIBANK.NS", "^NSEBANK"]
data = yf.download(tickers, period="5y")
# Save to CSV
data.to_csv("banks_5yrs.csv")
#==============================
# Importing necessary libraries for data manipulation and visualization
#==============================

import matplotlib
#We are specifying the backend for matplotlib to be TkAgg to ensure compatibility with Tkinter GUI
#This is important for rendering plots in certain environments.
matplotlib.use("TkAgg")
#Here we are importing the pyplot module from matplotlib for plotting graphs and visualizations
import matplotlib.pyplot as plt

# ===============================
# get data from CSV
# ===============================

import pandas as pd
# Load filtered CSV
df = pd.read_csv("banks_5yrs.csv", index_col=0, parse_dates=True)
# Convert to numeric (coerce errors to NaN) 
df = df.apply(pd.to_numeric, errors="coerce")
print(df.columns)
# Example: only closing prices
hdfc_close = df["Close"]       # HDFC Bank
icici_close = df["Close.1"]    # ICICI Bank
banknifty_close = df["Close.2"] # Bank Nifty
print(hdfc_close.head())
print(icici_close.head())
print(banknifty_close.head())
df.rename(columns={ 
    "Price": "Date",
    "Close": "HDFC_Close", 
    "Close.1": "ICICI_Close", 
    "Close.2": "BankNifty_Close"
}, inplace=True)

# ==============================
# Plot closing prices
# ==============================

#We are plotting the closing prices of HDFC, ICICI, and Bank Nifty on the same graph for comparison
#This visualization helps to see how the stock prices of all three have changed over time.
plt.figure(figsize=(12,6))
plt.plot(hdfc_close, label="HDFC Bank") 
plt.plot(icici_close, label="ICICI Bank") 
plt.ylabel("Stock Price (INR)")
plt.xlabel("Date") 
plt.legend() 
plt.twinx() 
# second y-axis 
plt.plot(banknifty_close, color="green", label="Bank Nifty") 
plt.ylabel("Index Value") 
plt.legend(loc="lower right") 
plt.title("HDFC vs ICICI vs Bank Nifty (Separate Scales)") 
plt.show()
print(df.dtypes)

# ==============================
# Moving Averages
# ==============================

df["HDFC_MA50"] = df["HDFC_Close"].rolling(window=50).mean()
df["HDFC_MA200"] = df["HDFC_Close"].rolling(window=200).mean()
df["ICICI_MA50"] = df["ICICI_Close"].rolling(window=50).mean()
df["ICICI_MA200"] = df["ICICI_Close"].rolling(window=200).mean()
plt.figure(figsize=(12,6))
plt.plot(df["HDFC_Close"], label="HDFC Close", color="blue", alpha=0.5)
plt.plot(df["ICICI_Close"], label="ICICI Close", color="green", alpha=0.5)
plt.plot(df["ICICI_MA50"], label="ICICI MA50", color="purple")
plt.plot(df["ICICI_MA200"], label="ICICI MA200", color="brown")
plt.plot(df["HDFC_MA50"], label="HDFC MA50", color="orange")
plt.plot(df["HDFC_MA200"], label="HDFC MA200", color="red")
plt.title("HDFC Bank Closing Price with Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price (INR)")
plt.legend()
plt.show()

# ==============================
# Volatility and Returns
# ==============================

import numpy as np 
#Beta vs Bank Nifty
#Beta measures a stock’s sensitivity to market movements.
#It tells you how much a stock tends to move relative to its benchmark index
# Select only the 'Close' prices for all tickers 
close_data = data.loc[:, "Close"]
returns = close_data.pct_change().dropna() 
# Covariance matrix
cov_matrix = returns.cov()
beta_hdfc = cov_matrix.loc["HDFCBANK.NS","^NSEBANK"] / returns["^NSEBANK"].var()
beta_icici = cov_matrix.loc["ICICIBANK.NS","^NSEBANK"] / returns["^NSEBANK"].var() 
beta_banknifty = 1.0  # By definition
print(f"HDFC Bank Beta vs Bank Nifty: {beta_hdfc}")
print(f"ICICI Bank Beta vs Bank Nifty: {beta_icici}")
print(f"Bank Nifty Beta vs Bank Nifty: {beta_banknifty}")
#Beta = 1.0 → Stock moves in line with the index.
#Beta > 1.0 → Stock is more volatile than the index (amplifies moves).
#Beta < 1.0 → Stock is less volatile than the index (defensive).
#Beta < 0 → Stock moves opposite to the index (rare in banking).
#If HDFC Bank Beta ≈ 0.93 → It moves less than Bank Nifty, more stable/defensive.
#If ICICI Bank Beta ≈ 1.01 → It moves more than Bank Nifty, more responsive/aggressive.

# Daily returns 
close_data = data["Close"]
returns = close_data.pct_change().dropna()

#Monthly returns
monthly_returns = close_data.resample("ME").last().pct_change().dropna() 

#Standard deviation of returns
#This measures the volatility of the stock returns over daily and monthly periods
# A higher standard deviation indicates higher volatility.
std_daily = returns.std() 
std_monthly = monthly_returns.std()

#Sharpe Ratio (assuming risk-free rate ~0 for simplicity) 
#The Sharpe Ratio measures the risk-adjusted return of the stock
# A higher Sharpe Ratio indicates better risk-adjusted performance.
sharpe_daily = returns.mean() / returns.std() 
sharpe_monthly = monthly_returns.mean() / monthly_returns.std()
print("\n--- Daily Returns Std Dev ---") 
print(std_daily) 
print("\n--- Monthly Returns Std Dev ---")
print(std_monthly) 
print("\n--- Sharpe Ratio (Daily) ---") 
print(sharpe_daily) 
print("\n--- Sharpe Ratio (Monthly) ---") 
print(sharpe_monthly)

#==============================
#Visualizing Beta
#==============================

assets = ["HDFC Bank", "ICICI Bank", "Bank Nifty"]
beta_values = [beta_hdfc, beta_icici, beta_banknifty]

plt.figure(figsize=(8,8))
plt.plot(assets, beta_values, marker="o", linestyle="-", color="red")
plt.axhline(1.0, color="black", linestyle="--", label="Market Beta = 1")
plt.title("Market Sensitivity: HDFC vs ICICI vs Bank Nifty")
plt.xlabel("Stocks / Index")
plt.ylabel("Beta")
plt.legend()
plt.grid(True)
comment_text = ( "Beta = 1.0 → Stock moves in line with the index\n" 
                "Beta > 1.0 → Stock is more volatile than the index (amplifies moves)\n" 
                "Beta < 1.0 → Stock is less volatile than the index (defensive)\n" 
                "Beta < 0 → Stock moves opposite to the index (rare in banking)" ) 
plt.figtext(0.1, 0.01, comment_text, wrap=True, ha="left", fontsize=10)
plt.tight_layout()
plt.subplots_adjust(bottom=0.15)
plt.show()

# ==============================
# Correlation & Cointegration
# ==============================
#correlation shows short‑term co‑movement, cointegration checks long‑term equilibrium
#Rolling correlation → “They move together most of the time, but correlation dips around macro events (policy changes, crises).”
#Correlation between 0 and +1 → Positive relationship. They tend to move in the same direction (strength depends on how close to +1).
#If correlation = ‑0.5, when HDFC rises, ICICI often falls, but not perfectly.
#Rolling correlation shows when they move together or diverge.
# 30-day rolling correlation
rolling_corr_30 = returns["HDFCBANK.NS"].rolling(30).corr(returns["ICICIBANK.NS"])
# 90-day rolling correlation
rolling_corr_90 = returns["HDFCBANK.NS"].rolling(90).corr(returns["ICICIBANK.NS"])

# Plot
plt.figure(figsize=(10,6))
plt.plot(rolling_corr_30, label="30-day Rolling Correlation", color="blue")
plt.plot(rolling_corr_90, label="90-day Rolling Correlation", color="orange")
plt.title("Rolling Correlation: HDFC vs ICICI")
plt.xlabel("Date")
plt.ylabel("Correlation")
plt.legend()
plt.grid(True)
plt.show()

#Cointegration Test 
#Cointegration shows whether they’re fundamentally tied over the long run.

#Cointegration → “Despite short‑term divergence, they revert to a long‑term equilibrium.”
#If cointegration exists (p‑value < 0.05):
#-Suggests the banks move together long‑term.
#-Useful for pairs trading: if one diverges too far, you expect mean reversion.
#-Confirms they’re exposed to similar macro forces.

#If cointegration does not exist (p‑value > 0.05):
#They may share short‑term correlation but not a stable equilibrium.
#Indicates structural differences (e.g., loan book composition, capital adequacy, management strategy).
#You’d treat them as separate bets rather than interchangeable exposures.

from statsmodels.tsa.stattools import coint
# Run cointegration test
hdfc = close_data["HDFCBANK.NS"]
icici = close_data["ICICIBANK.NS"]
score, pvalue, _ = coint(hdfc, icici)
print(f"Cointegration test p-value: {pvalue:.4f}")

#Together, they give you a short‑term vs long‑term lens on how these banks move in relation to each other.
#High correlation + cointegration → Strong short‑term and long‑term relationship.
#High correlation + no cointegration → Short‑term co‑movement but structural differences long‑term.
#Low correlation + cointegration → Occasional divergence but tied together over time.
#Low correlation + no cointegration → Independent stocks with different drivers.
#This helps in portfolio construction, risk management, and trading strategies.

# ==============================
# Event Impact Analysis
# ==============================

#Measure how news/events affect stocks.
plt.figure(figsize=(12,8)) 
plt.plot(data["Close"]["HDFCBANK.NS"], label="HDFC Bank") 
plt.plot(data["Close"]["ICICIBANK.NS"], label="ICICI Bank") 
event_dates = [
    "2022-05-04",  # Rate hike begins
    "2022-06-08",
    "2022-08-05",
    "2022-09-30",
    "2022-12-07",
    "2023-02-08",
    "2025-02-07",
    "2025-04-09",
    "2025-06-06"
]
for event_date in event_dates:
    plt.axvline(pd.to_datetime(event_date), color="red", linestyle="--", 
                label="RBI Event" if event_date == event_dates[0] else ""  )
plt.title("Event Impact: RBI Policy Change")
plt.legend(loc='upper left')
plt.ylabel("Stock Price (INR)")
plt.xlabel("Date")
plt.subplots_adjust(bottom=0.20)
plt.twinx()
# second y-axis 
plt.plot(data["Close"]["^NSEBANK"], color="green", label="Bank Nifty") 
plt.ylabel("Index Value") 
plt.xlabel("Stock Price (INR)")
plt.legend(loc="lower left")
plt.show()

# ==============================
# Portfolio Simulation
# ==============================

weights = np.array([0.5, 0.5])
prices = pd.concat([hdfc_close, icici_close], axis=1)
prices.columns = ["HDFC", "ICICI"]
daily_returns = prices.pct_change().dropna()
portfolio_returns = daily_returns.dot(weights)
# Calculate cumulative returns, volatility, and Sharpe ratio
cumulative_returns = (1 + portfolio_returns).cumprod()
cumulative_hdfc = (1 + daily_returns["HDFC"]).cumprod()
cumulative_icici = (1 + daily_returns["ICICI"]).cumprod()

# Print results 
plt.figure(figsize=(12,6))
plt.plot(cumulative_returns, label="Portfolio (50-50)")
plt.plot(cumulative_hdfc, label="HDFC Bank")
plt.plot(cumulative_icici, label="ICICI Bank")
plt.title("Cumulative Returns Comparison")
plt.xlabel("Date")
plt.ylabel("Growth of ₹1")
plt.legend()
plt.tight_layout()
plt.show()

#But What if we adjusted out porfolio by changing the weights as 70% ICICI and 30% HDFC?
weights = np.array([0.3, 0.7])
portfolio_returns = daily_returns.dot(weights)
cumulative_returns = (1 + portfolio_returns).cumprod()
plt.figure(figsize=(12,6))
plt.plot(cumulative_returns, label="Portfolio (30% HDFC, 70% ICICI)")
plt.plot(cumulative_hdfc, label="HDFC Bank")
plt.plot(cumulative_icici, label="ICICI Bank")
plt.title("Cumulative Returns Comparison (Adjusted Weights)")
plt.xlabel("Date")
plt.ylabel("Growth of ₹1")
plt.legend()
plt.tight_layout()
plt.show()  











