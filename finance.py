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

from scipy.optimize import minimize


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
    
    condition_number = np.linalg.cond(covariance)
    if condition_number > 1e12:
        raise ValueError("The covariance matrix is poorly conditioned.")
    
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


def calculate_expected_asset_returns(daily_returns):
    returns = np.array(daily_returns, dtype=float)

    if returns.ndim != 2:
            raise ValueError("Returns must be a table with one row per day.")
    
    rows, columns = returns.shape
    if rows < 2 or columns < 1:
        raise ValueError("Returns must have at least two rows and one asset column.")

    mean = np.mean(returns, axis=0)

    return mean
    

def calculate_portfolio_volatility(weights, covariance_matrix):
    variance = build_portfolio_variance(weights, covariance_matrix)

    volatility = np.sqrt(float(variance))

    return volatility


def annualize_volatility(daily_volatility, trading_days=252):
    annual_volatility = daily_volatility * np.sqrt(trading_days)

    return annual_volatility


def annualize_expected_return(daily_return, trading_days=252):
    annual_expected_returns = daily_return * trading_days

    return annual_expected_returns


def annualize_covariance(daily_covariance, trading_days=252):
    daily_covariance = np.array(daily_covariance, dtype=float)
    annual_covariance = daily_covariance * trading_days

    return annual_covariance


def calculate_sharpe_ratio(annual_return, annual_volatility, risk_free_rate):
    if annual_volatility <= 0:
        raise ValueError("annual volatility must be positive")

    sharpe_ratio = (annual_return - risk_free_rate) / annual_volatility

    return sharpe_ratio


def calculate_negative_portfolio_sharpe(
    weights, annual_expected_returns, annual_covariance, risk_free_rate
):
    portfolio_return = calculate_expected_portfolio_return(weights, annual_expected_returns)
    portfolio_volatility = calculate_portfolio_volatility(weights, annual_covariance)

    negative_sharpe = - (portfolio_return - risk_free_rate) / portfolio_volatility

    return negative_sharpe


def find_maximum_sharpe_weights(annual_expected_returns, annual_covariance, risk_free_rate
):
    expected_returns = np.array(annual_expected_returns, dtype=float)
    covariance = np.array(annual_covariance, dtype=float)

    if expected_returns.ndim != 1 or expected_returns.size == 0:
        raise ValueError("Expected returns must be a nonempty one-dimensional array.")

    asset_count = expected_returns.size
    if covariance.shape != (asset_count, asset_count):
        raise ValueError("The covariance matrix must match the number of assets.")

    initial_weights = np.ones(asset_count) / asset_count

    def objective(weights):
        return calculate_negative_portfolio_sharpe(
            weights, expected_returns, covariance, risk_free_rate
        )

    def budget_constraint(weights):
        return weights.sum() - 1

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * asset_count,
        constraints=[{"type": "eq", "fun": budget_constraint}],
        options={"ftol": 1e-12},
    )

    if not result.success:
        raise RuntimeError(f"Maximum-Sharpe optimization failed: {result.message}")

    return result.x, -result.fun


def calculate_max_sharpe_point(expected_returns, covariance_matrix, risk_free_rate):
    weights, sharpe_ratio = find_maximum_sharpe_weights(expected_returns, covariance_matrix, risk_free_rate)
    portfolio_return = calculate_expected_portfolio_return(weights, expected_returns)
    volatility = calculate_portfolio_volatility(weights, covariance_matrix)
    
    return portfolio_return, volatility


def calculate_expected_portfolio_return(weights, expected_returns):
    weights = np.array(weights, dtype=float)
    expected_returns = np.array(expected_returns, dtype=float)
    
    if weights.ndim != 1 or expected_returns.ndim != 1:
        raise ValueError("Weights and expected returns must be one-dimensional.")
    if weights.size != expected_returns.size:
        raise ValueError("There must be equal number of weights and returns")
    
    portfolio_return = expected_returns @ weights

    return portfolio_return


def find_long_only_minimum_variance_weights_numerical(
    covariance_matrix, max_weight=1.0, min_weight=0.0,
    expected_returns=None, target_return=None,
):
    covariance = np.array(covariance_matrix, dtype=float)

    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("The covariance matrix must be square.")
    if covariance.shape[0] == 0 or not np.all(np.isfinite(covariance)):
        raise ValueError("The covariance matrix must be nonempty and finite.")

    asset_count = covariance.shape[0]

    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be greater than 0 and at most 1.")

    if not 0 <= min_weight <= max_weight:
        raise ValueError("min_weight must be nonnegative and at most max_weight.")

    if asset_count * max_weight < 1:
        raise ValueError("The allocation cap is too low for the weights to sum to 1.")

    if asset_count * min_weight > 1:
        raise ValueError("The minimum allocation is too high for the weights to sum to 1.")

    initial_weights = np.ones(asset_count) / asset_count

    def portfolio_variance(weights):
        return float(weights @ covariance @ weights)

    def budget_constraint(weights):
        return weights.sum() - 1

    constraints = [{"type": "eq", "fun": budget_constraint}]
    if target_return is not None:
        target_return = float(target_return)
        if not np.isfinite(target_return):
            raise ValueError("The target return must be finite.")
        if expected_returns is None:
            raise ValueError("Expected returns are required when setting a target.")

        returns = np.array(expected_returns, dtype=float)
        if returns.shape != (asset_count,) or not np.all(np.isfinite(returns)):
            raise ValueError("Provide one finite expected return per asset.")

        fixed_return = np.all(returns == returns[0]) or (
            min_weight == 1 / asset_count or max_weight == 1 / asset_count
        )
        if fixed_return:
            if not np.isclose(
                calculate_expected_portfolio_return(initial_weights, returns),
                target_return, atol=1e-12, rtol=0,
            ):
                raise ValueError("The target return is infeasible for these inputs.")
        else:
            def target_constraint(weights):
                return calculate_expected_portfolio_return(weights, returns) - target_return

            constraints.append({"type": "eq", "fun": target_constraint})

    result = minimize(
        portfolio_variance,
        initial_weights,
        method="SLSQP",
        bounds=[(min_weight, max_weight)] * asset_count,
        constraints=constraints,
        options={"ftol": 1e-12},
    )

    if not result.success:
        raise RuntimeError(f"Portfolio optimization failed: {result.message}")

    return result.x, result.fun


def calculate_frontier_points(expected_returns, covariance_matrix, target_returns):
    points = []
    for target in target_returns:
        _, variance = find_long_only_minimum_variance_weights_numerical(
            covariance_matrix,
            expected_returns=expected_returns,
            target_return=target
        )

        volatility = np.sqrt(variance)

        points.append((target, volatility))

    return points


def generate_frontier_targets(expected_returns, covariance_matrix, num_points=20):
    weights, _ = find_long_only_minimum_variance_weights_numerical(covariance_matrix)

    start_return = calculate_expected_portfolio_return(weights, expected_returns)

    end_return = max(expected_returns)
    
    
    
    return np.linspace(start_return, end_return, num_points)


def calculate_portfolio_inputs(price_history, trading_days=252):
    daily_returns = calculate_daily_returns(price_history)
    daily_expected_returns = calculate_expected_asset_returns(daily_returns)
    daily_covariance = calculate_return_covariance(daily_returns)

    expected_returns = annualize_expected_return(
        daily_expected_returns, trading_days
    )
    covariance = annualize_covariance(daily_covariance, trading_days)

    return expected_returns, covariance


if __name__ == "__main__":
    main()
