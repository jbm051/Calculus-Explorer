import numpy as np
import matplotlib.pyplot as plt

from differentiation import tangent_plane


def create_average_value_plot(f, average_value, x_lower, x_upper,
    y_lower, y_upper):
    x_values = np.linspace(x_lower, x_upper, 100)
    y_values = np.linspace(y_lower, y_upper, 100)
    X, Y = np.meshgrid(x_values, y_values)
    Z = f(X, Y)
    Z_average = np.full(X.shape, float(average_value))
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    
    ax.plot_surface(X, Y, Z, cmap="coolwarm", alpha=0.4)
    ax.plot_surface(X, Y, Z_average, color="violet", alpha=0.4)

    ax.set_title(f"Average Value of f(x, y) = {float(average_value):.4f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("f(x, y)")

    return fig, ax


def create_surface(f, minimum = -2, maximum = 2, resolution = 100):
    
    x_values = np.linspace(minimum, maximum, resolution)
    y_values = np.linspace(minimum, maximum, resolution)
   
    X, Y = np.meshgrid(x_values, y_values)
    Z = f(X, Y)
   
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    
    ax.plot_surface(X, Y, Z, cmap="coolwarm", alpha=0.7)

    return fig, ax


def create_contour(f, minimum = -2, maximum = 2, resolution = 100):
    
    x_values = np.linspace(minimum, maximum, resolution)
    y_values = np.linspace(minimum, maximum, resolution)
   
    X, Y = np.meshgrid(x_values, y_values)
    Z = f(X, Y)
   
    fig, ax = plt.subplots()

    ax.contour(X, Y, Z, levels=20, cmap="coolwarm")

    return fig, ax


def plot_convergence(function_values, optimization_name):
    fig, ax = plt.subplots()
    iteration_numbers= range(len(function_values))
    ax.plot(iteration_numbers, function_values, color="blue", linewidth=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Function Value")
    ax.set_title(f"{optimization_name} Convergence")
    ax.grid(True)

    return fig, ax


def create_tangent_plane(ax, a, b, f_value, fx_value, fy_value, radius=1, resolution = 100):
    x_values = np.linspace(a - radius, a + radius, resolution)
    y_values = np.linspace(b - radius, b + radius, resolution)
   
    X, Y = np.meshgrid(x_values, y_values)
    Z_tangent = tangent_plane(X, Y, a, b, f_value, fx_value, fy_value)
    
    ax.plot_surface(X, Y, Z_tangent, color="gold", alpha=0.6)


def add_constraint_curve(ax, g, minimum, maximum, resolution):
    x_values = np.linspace(minimum, maximum, resolution)
    y_values = np.linspace(minimum, maximum, resolution)
    
    X, Y = np.meshgrid(x_values, y_values)
    G = g(X, Y)
    
    ax.contour(X, Y, G, levels=[0], colors="black", linewidths=2)

    return ax


def add_portfolio_weights_table(figure, tickers, minimum_weights, sharpe_weights):
    import plotly.graph_objects as go

    if len(tickers) != len(minimum_weights) or len(tickers) != len(sharpe_weights):
        raise ValueError("Provide one ticker per portfolio weight.")

    table = go.Table(
        header=dict(values=["Ticker", "Minimum variance", "Maximum Sharpe"]),
        cells=dict(values=[
            list(tickers),
            [f"{weight:.2%}" for weight in minimum_weights],
            [f"{weight:.2%}" for weight in sharpe_weights],
        ]),
    )
    figure.add_trace(table, row=1, col=2)


def create_frontier_plot(
    points, expected_returns, covariance_matrix, risk_free_rate, *, tickers=None
):
    from plotly.subplots import make_subplots

    from finance import (
        calculate_expected_portfolio_return,
        calculate_portfolio_volatility,
        find_long_only_minimum_variance_weights_numerical,
        find_maximum_sharpe_weights,
    )

    volatilities = []
    returns = []
    for expected_return, volatility in points:
        volatilities.append(volatility)
        returns.append(expected_return)

    if tickers is None:
        figure = make_subplots(rows=1, cols=1)
    else:
        figure = make_subplots(
            rows=1, cols=2,
            specs=[[{"type": "xy"}, {"type": "table"}]],
            column_widths=[0.62, 0.38],
        )

    figure.add_scatter(
        x=volatilities, y=returns, mode="lines+markers",
        name="Efficient frontier", row=1, col=1,
    )

    if points or tickers is not None:
        minimum_weights, minimum_variance = find_long_only_minimum_variance_weights_numerical(
            covariance_matrix
        )
        min_return = calculate_expected_portfolio_return(minimum_weights, expected_returns)
        figure.add_scatter(
            x=[np.sqrt(minimum_variance)], y=[min_return], mode="markers",
            name="Minimum variance", marker=dict(size=12, symbol="diamond"),
            row=1, col=1,
        )

    sharpe_weights, _ = find_maximum_sharpe_weights(
        expected_returns, covariance_matrix, risk_free_rate
    )
    sharpe_return = calculate_expected_portfolio_return(sharpe_weights, expected_returns)
    sharpe_volatility = calculate_portfolio_volatility(sharpe_weights, covariance_matrix)
    figure.add_scatter(
        x=[sharpe_volatility], y=[sharpe_return], mode="markers",
        name="Maximum Sharpe", marker=dict(size=12, symbol="star"),
        row=1, col=1,
    )

    if tickers is not None:
        add_portfolio_weights_table(figure, tickers, minimum_weights, sharpe_weights)
        figure.update_layout(height=max(480, 165 + 24 * len(tickers)))

    figure.update_layout(title="Efficient Frontier")
    figure.update_xaxes(title_text="Volatility", tickformat=".0%", row=1, col=1)
    figure.update_yaxes(title_text="Expected Return", tickformat=".0%", row=1, col=1)
    return figure
