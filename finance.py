import sympy as sp

from calculus_engine import (
    calculate_derivatives,
    find_critical_points,
    classify_point,
    calculate_gradient,
    get_vector_magnitude
)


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

    
if __name__ == "__main__":
    main()