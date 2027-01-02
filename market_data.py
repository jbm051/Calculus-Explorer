import yfinance as yf

import pandas as pd

def load_adjusted_close(ticker, start, end):
    history = yf.Ticker(ticker).history(
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
    )

    if history.empty:
        raise ValueError(f"No daily price history returned for {ticker}.")

    return history["Close"].rename(ticker)


def load_portfolio_prices(tickers, start, end):
    price_series = []

    for ticker in tickers:
        prices = load_adjusted_close(ticker, start, end)
        price_series.append(prices)

    aligned_prices = pd.concat(price_series, axis=1, join="inner")

    aligned_prices = aligned_prices.dropna()
    
    if len(aligned_prices) < 3:
        raise ValueError ("Not enough shared prices")

    return aligned_prices