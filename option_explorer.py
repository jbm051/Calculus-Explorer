"""Yahoo Finance snapshots and model calculations for the Streamlit Option Explorer."""

from datetime import date, datetime, time, timezone
from math import isfinite
from zoneinfo import ZoneInfo

import streamlit as st

from finance import (
    calculate_all_call_greeks,
    compare_call_price_change,
    european_call_price,
    solve_call_implied_volatility,
)


@st.cache_data(ttl=60, show_spinner=False)
def load_expirations(symbol):
    import yfinance as yf

    return tuple(yf.Ticker(symbol).options)


@st.cache_data(ttl=60, show_spinner=False)
def load_call_chain(symbol, expiration):
    import yfinance as yf

    chain = yf.Ticker(symbol).option_chain(expiration)
    return chain.calls, chain.underlying, datetime.now(timezone.utc)


def valid_price(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) and value > 0 else None


def expiration_cutoff(expiration):
    return datetime.combine(date.fromisoformat(expiration), time(16), ZoneInfo("America/New_York"))


def remaining_expirations(expirations, now):
    return sorted(day for day in expirations if expiration_cutoff(day) > now)


def show_option_explorer():
    st.header("Option Explorer")
    st.caption("Yahoo Finance snapshots may be delayed. Calculations use a European call model without dividends.")
    symbol = st.text_input("Stock ticker", placeholder="AAPL").strip().upper()
    if not symbol:
        return
    try:
        import yfinance  # Check availability before starting a request.
    except ImportError:
        st.info("Install Yahoo Finance support with: python3 -m pip install yfinance")
        return

    if st.button("Refresh Yahoo Finance data"):
        load_expirations.clear()
        load_call_chain.clear()

    try:
        expirations = remaining_expirations(load_expirations(symbol), datetime.now(timezone.utc))
        if not expirations:
            st.info("Yahoo Finance returned no current option expirations for this ticker.")
            return
        expiration = st.selectbox("Call expiration", expirations)
        calls, underlying, fetched_at = load_call_chain(symbol, expiration)
    except Exception:
        st.warning("Could not load the Yahoo Finance option chain. Check the ticker or try refreshing later.")
        return

    spot = valid_price(underlying.get("regularMarketPrice"))
    if spot is None or calls.empty:
        st.info("Yahoo Finance did not return a usable underlying price and call chain.")
        return

    strikes = sorted({price for value in calls["strike"] if (price := valid_price(value)) is not None})
    if not strikes:
        st.info("No valid strikes are available for this expiration.")
        return
    nearest = min(range(len(strikes)), key=lambda index: abs(strikes[index] - spot))
    strike = st.selectbox("Call strike", strikes, index=nearest)
    call = calls.loc[calls["strike"] == strike].iloc[0]
    bid, ask = valid_price(call["bid"]), valid_price(call["ask"])
    midpoint = bid + (ask - bid) / 2 if bid is not None and ask is not None and bid <= ask else None

    st.write(f"Contract: {call['contractSymbol']} · Underlying: {spot:.2f} · Strike: {strike:g}")
    if midpoint is not None:
        st.write(f"Bid: {bid:.2f} · Ask: {ask:.2f} · Midpoint: {midpoint:.4f}")
    else:
        st.info("No usable bid–ask midpoint. Implied volatility from the quote is unavailable.")
    st.caption(f"Snapshot retrieved {fetched_at:%Y-%m-%d %H:%M:%S UTC}. Last option trade: {call['lastTradeDate']}. The trade time may differ from the bid and ask times.")

    expiry = expiration_cutoff(expiration)
    years = (expiry - datetime.now(timezone.utc)).total_seconds() / (365 * 86400)
    if years <= 0:
        st.info("This expiration has passed under the 4 p.m. Eastern expiry assumption. Choose a later expiration.")
        return
    st.caption("Time to expiry uses calendar years and assumes 4 p.m. Eastern on the expiration date.")
    rate = st.number_input("Annual risk-free rate (%)", value=5.0, step=0.1) / 100
    quoted_vol = None
    if midpoint is not None:
        try:
            quoted_vol = solve_call_implied_volatility(
                spot, strike, years, rate, midpoint, 0.0001, 5.0
            )
            st.metric("Implied volatility from midpoint", f"{quoted_vol:.2%}")
        except (ValueError, RuntimeError, ArithmeticError, TypeError):
            st.info("The model could not match this midpoint within the 0.01%–500% volatility search range.")

    yahoo_vol = valid_price(call["impliedVolatility"])
    if yahoo_vol is not None:
        st.caption(f"Yahoo Finance reported implied volatility: {yahoo_vol:.2%}.")
    initial_vol = quoted_vol if quoted_vol is not None else (yahoo_vol or 0.2)
    volatility = st.number_input(
        "Model volatility (%)", min_value=0.0001, value=100 * initial_vol,
        format="%.6f",
    ) / 100
    try:
        price = float(european_call_price(spot, strike, years, rate, volatility))
        greeks = calculate_all_call_greeks(spot, strike, years, rate, volatility)
        st.metric("Model call price", f"{price:.4f}")
        st.table([
            {"Greek": name, "Value": f"{float(value):.6f}", "Unit": unit}
            for name, value, unit in (
                ("Delta", greeks["delta"], "Price change per $1 of stock price"),
                ("Gamma", greeks["gamma"], "Delta change per $1 of stock price"),
                ("Vega", greeks["vega"] / 100, "Price change per volatility percentage point"),
                ("Theta", greeks["theta"] / 365, "Price change per calendar day"),
                ("Rho", greeks["rho"] / 100, "Price change per rate percentage point"),
            )
        ])
        new_spot = st.number_input("Scenario stock price", min_value=0.0001, value=spot, format="%.4f")
        changes = compare_call_price_change(spot, new_spot, strike, years, rate, volatility)
        st.table([
            {"Method": method, "Change in model price": float(change)}
            for method, change in zip(("Full repricing", "Delta only", "Delta plus gamma"), changes)
        ])
    except (ValueError, TypeError, ArithmeticError):
        st.warning("The model could not calculate results with these inputs.")
