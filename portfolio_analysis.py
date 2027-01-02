from market_data import load_portfolio_prices
from finance import (
    calculate_portfolio_inputs,
    generate_frontier_targets,
    calculate_frontier_points,
)
from plotting import create_frontier_plot

from user_input import ask_risk_free_rate

import datetime as dt

ticker_input = input("Enter tickers separated by commas (e.g., AAPL, MSFT): ")
tickers = [ticker.strip().upper() for ticker in ticker_input.split(",") if ticker.strip()]

start = input("Start date (YYYY-MM-DD): ").strip()
end = input("End date (YYYY-MM-DD, excluded): ").strip()

if dt.date.fromisoformat(start) >= dt.date.fromisoformat(end):
    raise ValueError("Start date must be before end date.")

prices = load_portfolio_prices(tickers, start, end)

expected_returns, covariance = calculate_portfolio_inputs(prices)

targets = generate_frontier_targets(expected_returns, covariance)
points = calculate_frontier_points(expected_returns, covariance, targets)

risk_free_rate = ask_risk_free_rate()
figure = create_frontier_plot(
    points, expected_returns, covariance, risk_free_rate, tickers=list(prices.columns)
)

figure.show()