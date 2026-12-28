import sympy as sp

from calculus_engine import (
    calculate_derivatives,
    find_critical_points,
    classify_point,
    calculate_gradient,
    get_vector_magnitude
)


from optimization import (
    solve_constrained_optimization_3d
)


import numpy as np


def get_revenue():
    expression = input("Enter a revenue formula: ")
    return expression


def get_cost():
    expression = input("Enter a cost formula: ")
    return expression


def calculate_profit_margin(profit, revenue):
    if revenue == 0:
        return None
    else:
        profit_margin = (profit / revenue) * 100

    return profit_margin


def get_current_production():
    current_x = float(input("Enter current production quantity of x: "))
    while current_x < 0:
        current_x = float(input("Quantity cannot be negative. Try again: "))
    
    current_y = float(input("Enter current production quantity of y: "))
    while current_y < 0:
        current_y = float(input("Quantity cannot be negative. Try again: "))

    return current_x, current_y
    


def main():
    x, y = sp.symbols("x, y", real=True, nonnegative=True)

    revenue_input = get_revenue()
    cost_input = get_cost()

    revenue = sp.sympify(revenue_input, locals={"x": x, "y": y})
    cost = sp.sympify(cost_input, locals={"x": x, "y": y})

    profit = revenue - cost

    marginal_revenue_x = sp.diff(revenue, x)
    marginal_revenue_y = sp.diff(revenue, y)
    marginal_cost_x = sp.diff(cost, x)
    marginal_cost_y = sp.diff(cost, y)
    
    profit_x, profit_y, profit_xx, profit_yy, profit_xy, profit_D = calculate_derivatives(x, y, profit)

    profit_critical_points = find_critical_points(x, y, profit_x, profit_y)

    optimal_x = profit_critical_points[x]
    optimal_y = profit_critical_points[y]

    point = {x: optimal_x, y: optimal_y}
    
    D_value = profit_D.subs(point)
    profit_xx_value = profit_xx.subs(point)

    classification, point_color = classify_point(D_value, profit_xx_value)

    optimal_revenue = revenue.subs(point)
    optimal_cost = cost.subs(point)
    optimal_profit = profit.subs(point)

    optimal_profit_margin = calculate_profit_margin(optimal_profit, optimal_revenue)
    
    optimal_revenue_x = marginal_revenue_x.subs(point)
    optimal_revenue_y = marginal_revenue_y.subs(point)
    optimal_cost_x = marginal_cost_x.subs(point)
    optimal_cost_y = marginal_cost_y.subs(point)

    marginal_profit_x = optimal_revenue_x - optimal_cost_x
    marginal_profit_y = optimal_revenue_y - optimal_cost_y

    profit_gradient = calculate_gradient(marginal_profit_x, marginal_profit_y)
    profit_gradient_magnitude = get_vector_magnitude(profit_gradient)

    current_x, current_y = get_current_production()

    current_point = {x: current_x, y: current_y}

    current_revenue = current_point

def european_call_price(spot, strike, time_to_expiry, rate, volatility):
    numerator_d1 = sp.log(spot / strike) + (rate + (volatility * volatility) / 2) * time_to_expiry
    denomonator_d1 = volatility * sp.sqrt(time_to_expiry)
    d1 = numerator_d1 / denomonator_d1
    d2 = d1 - (volatility * sp.sqrt(time_to_expiry))
    cdf_d1 = (1 + sp.erf(d1 / sp.sqrt(2))) / 2
    cdf_d2 = (1 + sp.erf(d2 / sp.sqrt(2))) / 2
    
    return spot * cdf_d1 - strike * sp.exp(-rate * time_to_expiry) * cdf_d2


def calculate_call_greeks(spot, strike, time_to_expiry, rate, volatility):
    spot_sym = sp.Symbol("S", positive=True)
    call_price_sym = european_call_price(spot_sym, strike, time_to_expiry, rate, volatility)
    delta = sp.diff(call_price_sym, spot_sym)
    gamma = sp.diff(delta, spot_sym)
    delta = delta.subs(spot_sym, spot)
    gamma = gamma.subs(spot_sym, spot)

    return delta, gamma

def calculate_call_vega(spot, strike, time_to_expiry, rate, volatility):
    volatility_sym = sp.Symbol("V", positive=True)
    call_vega_sym = european_call_price(spot, strike, time_to_expiry, rate, volatility_sym)
    vega = sp.diff(call_vega_sym, volatility_sym)
    vega = vega.subs(volatility_sym, volatility)

    return vega


def calculate_call_theta(spot, strike, time_to_expiry, rate, volatility):
    time_sym = sp.Symbol("T", positive=True)
    call_theta_sym = european_call_price(spot, strike, time_sym, rate, volatility)
    theta = -sp.diff(call_theta_sym, time_sym)
    theta = theta.subs(time_sym, time_to_expiry)

    return theta


def calculate_call_rho(spot, strike, time_to_expiry, rate, volatility):
    rate_sym = sp.Symbol("R", real=True)
    call_rho_sym = european_call_price(spot, strike, time_to_expiry, rate_sym, volatility)
    rho = sp.diff(call_rho_sym, rate_sym)
    rho = rho.subs(rate_sym, rate)

    return rho


def calculate_all_call_greeks(spot, strike, time_to_expiry, rate, volatility):
    delta, gamma = calculate_call_greeks(spot, strike, time_to_expiry, rate, volatility)
    vega = calculate_call_vega(spot, strike, time_to_expiry, rate, volatility)
    theta = calculate_call_theta(spot, strike, time_to_expiry, rate, volatility)
    rho = calculate_call_rho(spot, strike, time_to_expiry, rate, volatility)
    greeks = {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }

    return greeks

def compare_call_price_change(
    spot, new_spot, strike, time_to_expiry, rate, volatility
):
    old_price = european_call_price(spot, strike, time_to_expiry, rate, volatility)
    new_price = european_call_price(new_spot, strike, time_to_expiry, rate, volatility)
    full_change = new_price - old_price
    delta, gamma = calculate_call_greeks(spot, strike, time_to_expiry, rate, volatility)
    spot_change = new_spot - spot
    linear_change = delta * spot_change
    quadratic_change = linear_change + 0.5 * gamma * spot_change**2

    return full_change, linear_change, quadratic_change


def call_price_residual(spot, strike, time_to_expiry, rate, volatility, target_price):
    model_price = european_call_price(spot, strike, time_to_expiry, rate, volatility)
    
    return model_price - target_price


def implied_volatility_bracket(
    spot, strike, time_to_expiry, rate, target_price, lower_vol, upper_vol
):
    if lower_vol <= 0 or upper_vol <= lower_vol:
        raise ValueError("Volatility bounds must be positive and increasing.")
    else:
        lower_residual = call_price_residual(spot, strike, time_to_expiry, rate, lower_vol, target_price)
        upper_residual = call_price_residual(spot, strike, time_to_expiry, rate, upper_vol, target_price)

    return lower_residual <= 0 and upper_residual >= 0


def solve_call_implied_volatility(
    spot, strike, time_to_expiry, rate, target_price,
    lower_vol, upper_vol, price_tolerance=1e-8, max_iterations=100,
):
    implied_volatility = implied_volatility_bracket(spot, strike, time_to_expiry, rate, target_price, lower_vol, upper_vol)
    if not implied_volatility:
        raise ValueError("The volatility range does not bracket the target price.")
    
    for i in range(max_iterations):
        mid_vol = (lower_vol + upper_vol) / 2 
        residual = call_price_residual(spot, strike, time_to_expiry, rate, mid_vol, target_price)

        if abs(residual) <= price_tolerance:
            return mid_vol
        elif residual < 0:
            lower_vol = mid_vol
        else:
            upper_vol = mid_vol
    raise RuntimeError("Implied volatility did not converge within the iteration limit.")


def build_portfolio_variance(weights, covariance_matrix):
    weights_sym = sp.Matrix(weights)
    covariance_matrix_sym = sp.Matrix(covariance_matrix)

    asset_count = weights_sym.rows

    if asset_count == 0 or weights_sym.cols != 1:
        raise ValueError("Weights must be a nonempty column vector.")

    if covariance_matrix_sym.shape != (asset_count, asset_count):
        raise ValueError("The covariance matrix must have one row and column per weight.")
    
    portfolio_variance = weights_sym.T * covariance_matrix_sym * weights_sym

    return portfolio_variance[0, 0]


def find_minimum_variance_weights(covariance_matrix):
    w1 = sp.Symbol("W1", real=True)
    w2 = sp.Symbol("W2", real=True)
    w3 = sp.Symbol("W3", real=True)
    variance = build_portfolio_variance((w1, w2, w3), covariance_matrix)
    constraint = w1 + w2 + w3 - 1
    minimum, _ = solve_constrained_optimization_3d(variance, w1, w2, w3, constraint)

    return minimum


def find_minimum_variance_weights_analytical(covariance_matrix):
    covariance = np.array(covariance_matrix, dtype=float)
    asset_count = covariance.shape[0]
    ones = np.ones(asset_count)

    try:
        relative_weights = np.linalg.solve(covariance, ones)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "The covariance matrix is singular, so this solver cannot determine unique weights."
        ) from error
    
    weights = relative_weights / relative_weights.sum()

    return weights


def find_minimum_variance_on_edge(covariance_matrix, excluded_index):
    if excluded_index not in (0, 1, 2):
        raise ValueError("excluded_index must be 0, 1, or 2.")

    w = sp.Symbol("w", real=True)
    weights = [w, 1 - w]
    weights.insert(excluded_index, 0)

    variance = build_portfolio_variance(weights, covariance_matrix)
    stationary_values = sp.solve(sp.diff(variance, w), w)

    candidates = [sp.Integer(0), sp.Integer(1)]
    for value in stationary_values:
        if value.is_real is True and 0 <= value <= 1:
            candidates.append(value)

    best_w = min(candidates, key=lambda value: variance.subs(w, value))
    best_weights = tuple(sp.sympify(weight).subs(w, best_w) for weight in weights)
    best_variance = variance.subs(w, best_w)

    return (*best_weights, best_variance)


def find_long_only_minimum_variance_weights(covariance_matrix):
    minimum = find_minimum_variance_weights(covariance_matrix)

    if minimum is not None and all(weight >= 0 for weight in minimum[:3]):
        return minimum

    edge_candidates = []
    for excluded_index in range(3):
        candidate = find_minimum_variance_on_edge(
            covariance_matrix, excluded_index
        )
        edge_candidates.append(candidate)

    return min(edge_candidates, key=lambda candidate: candidate[3])


def calculate_daily_returns(price_history):
    prices = np.array(price_history, dtype=float)

    if np.any(prices <= 0) or not np.all(np.isfinite(prices)):
        raise ValueError("All prices must be finite and strictly positive.")
    
    previous_prices = prices[:-1]
    next_prices = prices[1:]
    daily_returns = (next_prices - previous_prices) / previous_prices

    return daily_returns


def calculate_return_covariance(daily_returns):
    returns = np.array(daily_returns, dtype=float)

    if returns.ndim != 2:
        raise ValueError("Returns must be a table with one row per day.")

    rows, columns = returns.shape
    if rows < 2 or columns < 1:
        raise ValueError("Returns must have at least two rows and one asset column.")

    covariance = np.cov(returns, rowvar=False)
    
    return np.atleast_2d(covariance)




if __name__ == "__main__":
    main()