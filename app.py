import streamlit as st
import sympy as sp
import numpy as np
import plotly.graph_objects as go
from differentiation import (
    create_numerical_function, 
    calculate_derivatives, 
    find_critical_points, 
    process_critical_points, 
    classify_point,
    tangent_plane, calculate_error, calculate_error_reduction, calculate_gradient,
    create_hessian_matrix, displacement_vector, quadratic_term, second_order_taylor,
    get_vector_magnitude, get_unit_vector, calculate_directional_derivative,
    calculate_angle, get_steepest_descent,
)
from integration import (
    calculate_average_value, 
    calculate_double_integral
)

from vector_calculus import (
    calculate_curl,
    calculate_divergence,
    evaluate_vector_field_grid,
    integrate_vector_field_along_path,
)
from optimization import (
    gradient_optimization, calculate_optimization_metrics,
    calculate_optimization_values, solve_constrained_optimization,
)


from vector_calculus import (
    calculate_curl, 
    calculate_divergence
)


def point_input(label, bounds, default):
    x_min, x_max, y_min, y_max = bounds
    return (
        st.number_input(f"{label} x", x_min, x_max, float(default[0])),
        st.number_input(f"{label} y", y_min, y_max, float(default[1])),
    )


def show_approximations(f, derivatives, symbols, bounds, origin, height, slopes):
    x, y = symbols
    a, b = origin
    px, py = point_input("Comparison", bounds, origin)
    _, _, fxx, fyy, fxy, _ = derivatives
    hessian = create_hessian_matrix(fxx, fyy, fxy).subs({x: a, y: b})
    displacement = displacement_vector(a, b, px, py)
    actual = float(f(px, py))
    linear = tangent_plane(px, py, a, b, height, *slopes)
    taylor = second_order_taylor(
        height, calculate_gradient(*slopes), displacement,
        quadratic_term(displacement, hessian),
    )
    linear_error, linear_percent = calculate_error(actual, linear)
    taylor_error, taylor_percent = calculate_error(actual, taylor)
    reduction, percent = calculate_error_reduction(linear_error, taylor_error)
    st.write(f"Actual height: {actual:.6g}")
    st.table([
        {"Method": name, "Height": float(value), "Absolute error": float(error),
         "Percentage error": "Undefined" if relative is None else f"{float(relative):.4f}%"}
        for name, value, error, relative in (
            ("Linear", linear, linear_error, linear_percent),
            ("Second-order Taylor", taylor, taylor_error, taylor_percent),
        )
    ])
    st.write(f"Absolute error reduction: {reduction:.6g}")
    st.write("Percentage error reduction: " + ("Undefined" if percent is None else f"{percent:.4f}%"))


def add_direction_analysis(fig, f, fx, fy, bounds, midpoint):
    px, py = point_input("Evaluation point", bounds, midpoint)
    dx = st.number_input("Direction x", value=1.0)
    dy = st.number_input("Direction y", value=0.0)
    gradient = calculate_gradient(fx(px, py), fy(px, py))
    magnitude = get_vector_magnitude(gradient)
    direction = np.array([dx, dy])
    unit_direction = get_unit_vector(direction, get_vector_magnitude(direction))
    descent = get_steepest_descent(get_unit_vector(gradient, magnitude))
    derivative = calculate_directional_derivative(gradient, unit_direction)
    angle = calculate_angle(gradient, direction)
    st.write(f"Height: {f(px, py):.6g} · Gradient: ({gradient[0]:.6g}, {gradient[1]:.6g}) · Magnitude: {magnitude:.6g}")
    st.write("Directional derivative: " + ("Undefined" if derivative is None else f"{derivative:.6g}"))
    st.write("Angle: " + ("Undefined" if angle is None else f"{angle:.4f}°"))
    scale = 0.15 * min(bounds[1] - bounds[0], bounds[3] - bounds[2])
    for name, vector, color in (
        ("Gradient", get_unit_vector(gradient, magnitude), "black"),
        ("Selected direction", unit_direction, "orange"),
        ("Steepest descent", descent, "purple"),
    ):
        if vector is not None:
            end_x, end_y = np.array([px, py]) + scale * vector
            fig.add_annotation(
                x=end_x, y=end_y, ax=px, ay=py,
                xref="x", yref="y", axref="x", ayref="y",
                text=name, showarrow=True, arrowhead=2, arrowcolor=color,
            )


def add_optimization(fig, f, fx, fy, bounds, midpoint):
    with st.form("gradient_optimization"):
        maximize = st.selectbox("Optimization mode", ["Descent", "Ascent"]) == "Ascent"
        start = point_input("Starting point", bounds, midpoint)
        rate = st.number_input("Learning rate", min_value=0.000001, value=0.1, format="%.6f")
        count = st.number_input("Maximum iterations", min_value=1, max_value=10000, value=100)
        tolerance = st.number_input("Gradient tolerance", min_value=0.000000001, value=0.000001, format="%.9f")
        st.form_submit_button("Update optimization")
    path, status = gradient_optimization(fx, fy, start, rate, count, tolerance, maximize)
    if not np.all(np.isfinite(path)):
        st.warning("The optimization path contains nonfinite coordinates.")
        return
    steps, _, final, initial_value, final_value, improvement = calculate_optimization_metrics(path, f, maximize)
    st.write(f"{status} · {steps} updates · Final point ({final[0]:.6g}, {final[1]:.6g})")
    st.write(f"Initial height: {initial_value:.6g} · Final height: {final_value:.6g} · Improvement: {improvement:.6g}")
    path_xy = np.asarray(path)
    fig.add_scatter(x=path_xy[:, 0], y=path_xy[:, 1], mode="lines+markers", name="Optimization path")
    values = calculate_optimization_values(path, f)
    convergence = go.Figure(data=[go.Scatter(x=list(range(len(values))), y=values)])
    convergence.update_layout(title="Optimization convergence", xaxis_title="Iteration", yaxis_title="f(x, y)")
    st.plotly_chart(convergence)


def add_constraint(fig, f_sym, x, y, X, Y, bounds):
    expression = st.text_input("Constraint expression g(x, y) = 0", placeholder="x**2 + y**2 - 1")
    if not expression.strip():
        return
    try:
        g_sym = sp.sympify(expression, locals={"x": x, "y": y})
        if not isinstance(g_sym, sp.Expr) or g_sym.free_symbols - {x, y} or not g_sym.free_symbols:
            st.warning("Enter a nonconstant constraint in x and y.")
            return
        g = create_numerical_function(x, y, g_sym)
        values = np.broadcast_to(g(X, Y), X.shape)
        if np.any(np.isfinite(values)) and np.nanmin(values) <= 0 <= np.nanmax(values):
            fig.add_contour(
                x=X[0, :], y=Y[:, 0], z=values, autocontour=False,
                contours=dict(start=0, end=0, size=1, coloring="none"),
                line=dict(color="black", width=3), showscale=False, name="Constraint",
            )
        low, high = solve_constrained_optimization(f_sym, x, y, g_sym)
        if low is None:
            st.info("No constrained candidates found.")
            return
        candidates = [("Constrained candidate", low)] if low == high else [
            ("Lowest candidate", low), ("Highest candidate", high),
        ]
        x_min, x_max, y_min, y_max = bounds
        for label, (cx, cy, value) in candidates:
            st.write(f"{label}: ({cx}, {cy}), height {value}")
            if x_min <= cx <= x_max and y_min <= cy <= y_max:
                fig.add_scatter(x=[float(cx)], y=[float(cy)], mode="markers",
                                marker=dict(size=12, symbol="diamond"), name=label)
    except (sp.SympifyError, TypeError, ValueError, KeyError, NotImplementedError, ArithmeticError):
        st.warning("Could not find discrete real candidates for this constraint.")


def parse_vector_expression(text, symbols):
    expression = sp.sympify(text, locals={str(symbol): symbol for symbol in symbols})
    if not isinstance(expression, sp.Expr) or expression.free_symbols - set(symbols):
        raise ValueError("Unexpected symbols in expression")
    return expression


def show_vector_calculus(bounds):
    with st.expander("Vector calculus"):
        p_text = st.text_input("Horizontal component P(x, y)", placeholder="-y")
        q_text = st.text_input("Vertical component Q(x, y)", placeholder="x")
        if not p_text.strip() or not q_text.strip():
            return

        x, y, t = sp.symbols("x y t", real=True)
        try:
            p = parse_vector_expression(p_text, (x, y))
            q = parse_vector_expression(q_text, (x, y))
        except (sp.SympifyError, TypeError, ValueError, SyntaxError):
            st.warning("Enter two valid expressions using x and y.")
            return

        st.latex(r"\nabla \cdot \mathbf{F} = " + sp.latex(calculate_divergence(p, q, x, y)))
        st.latex(r"(\nabla \times \mathbf{F})_z = " + sp.latex(calculate_curl(p, q, x, y)))

        path = None
        if st.checkbox("Calculate a line integral"):
            x_text = st.text_input("Path x(t)", placeholder="cos(t)")
            y_text = st.text_input("Path y(t)", placeholder="sin(t)")
            start_text = st.text_input("Start t", value="0")
            end_text = st.text_input("End t", value="2*pi")
            if all(value.strip() for value in (x_text, y_text, start_text, end_text)):
                try:
                    a = parse_vector_expression(x_text, (t,))
                    b = parse_vector_expression(y_text, (t,))
                    start = parse_vector_expression(start_text, ())
                    end = parse_vector_expression(end_text, ())
                    if not np.all(np.isfinite([float(start), float(end)])):
                        raise ValueError("Nonfinite bounds")
                    result = integrate_vector_field_along_path(p, q, x, y, a, b, t, start, end)
                    st.latex(r"\int_C \mathbf{F} \cdot d\mathbf{r} = " + sp.latex(result))
                    path = (a, b, start, end)
                except (sp.SympifyError, TypeError, ValueError, SyntaxError, ArithmeticError, NotImplementedError):
                    st.warning("Use path expressions in t and finite real bounds.")

        if not st.checkbox("Show vector field plot"):
            return
        x_min, x_max, y_min, y_max = bounds
        if x_min >= x_max or y_min >= y_max:
            st.warning("Each plot maximum must be greater than its minimum.")
            return
        samples = st.number_input("Arrows per axis", min_value=2, max_value=25, value=12)
        X, Y = np.meshgrid(
            np.linspace(x_min, x_max, samples), np.linspace(y_min, y_max, samples)
        )
        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                U, V = evaluate_vector_field_grid(p, q, x, y, X, Y)
            if np.iscomplexobj(U) or np.iscomplexobj(V):
                raise ValueError("Complex field")
            magnitude = np.hypot(U, V)
            valid = np.isfinite(magnitude) & (magnitude > 0)
            spacing = min(x_max - x_min, y_max - y_min) / (samples - 1)
            fig = go.Figure()
            if np.any(valid):
                max_magnitude = np.max(magnitude[valid])
                for px, py, u, v in zip(X[valid], Y[valid], U[valid], V[valid]):
                    fig.add_annotation(
                        x=px + 0.75 * spacing * (u / max_magnitude),
                        y=py + 0.75 * spacing * (v / max_magnitude),
                        ax=px, ay=py, xref="x", yref="y", axref="x", ayref="y",
                        text="", showarrow=True, arrowhead=2, arrowcolor="royalblue",
                    )
            else:
                st.info("No finite nonzero arrows in this view.")
            if path is not None:
                a, b, start, end = path
                T = np.linspace(float(start), float(end), 200)
                path_x = np.broadcast_to(sp.lambdify(t, a, "numpy")(T), T.shape)
                path_y = np.broadcast_to(sp.lambdify(t, b, "numpy")(T), T.shape)
                if np.isrealobj(path_x) and np.isrealobj(path_y):
                    fig.add_scatter(x=path_x, y=path_y, mode="lines", name="Path")
            fig.update_layout(
                title="Vector field",
                xaxis=dict(title="x", range=[x_min, x_max]),
                yaxis=dict(title="y", range=[y_min, y_max], scaleanchor="x"),
            )
            st.plotly_chart(fig)
        except (TypeError, ValueError, ArithmeticError, NameError, NotImplementedError):
            st.warning("Could not plot this field or path over the selected range.")


st.title("Calculus Explorer")

mode = st.sidebar.radio("Engine mode", ("2D", "3D", "Option Explorer"))
if mode == "Option Explorer":
    from option_explorer import show_option_explorer

    show_option_explorer()
    st.stop()
if mode == "3D":
    from dashboard_3d import show_dashboard_3d

    show_dashboard_3d()
    st.stop()

expression = st.text_input("Enter f(x, y)")

st.sidebar.header("Plot settings")
x_min = st.sidebar.number_input("Minimum x", value=-2.0)
x_max = st.sidebar.number_input("Maximum x", value=2.0)
y_min = st.sidebar.number_input("Minimum y", value=-2.0)
y_max = st.sidebar.number_input("Maximum y", value=2.0)
resolution = st.sidebar.number_input("Points per axis", min_value=2, value=50, step=1)
contour_levels = st.sidebar.number_input(
    "Target number of contour levels", min_value=2, value=15, step=1
)

show_vector_calculus((x_min, x_max, y_min, y_max))

show_surface = st.checkbox("Show surface")
show_contour = st.checkbox("Show contour")
show_critical_points = st.checkbox("Mark critical points on contour")
show_average = st.checkbox("Show average height")

show_integral = st.checkbox("Show rectangular double integral")

if show_surface or show_contour or show_integral:
    if x_min >= x_max or y_min >= y_max:
        st.warning("Each maximum must be greater than its minimum.")
        st.stop()
    if expression.strip():
        try:
            x_sym, y_sym = sp.symbols("x y", real=True)
            f_sym = sp.sympify(expression, locals={"x": x_sym, "y": y_sym})
            if not isinstance(f_sym, sp.Expr) or f_sym.free_symbols - {x_sym, y_sym}:
                st.write("Enter a valid function of x and y, such as x**2 + y**2.")
            else:
                st.latex(sp.latex(f_sym))
                f = create_numerical_function(x_sym, y_sym, f_sym)
                bounds = (x_min, x_max, y_min, y_max)
                midpoint = ((x_min + x_max) / 2, (y_min + y_max) / 2)
                if show_integral or (show_surface and show_average):
                    integral = calculate_double_integral(f_sym, x_sym, y_sym, *bounds)
                if show_integral:
                    st.latex(r"\iint_R f(x,y)\,dA = " + sp.latex(integral))
                x_values = np.linspace(x_min, x_max, resolution)
                y_values = np.linspace(y_min, y_max, resolution)
                X, Y = np.meshgrid(x_values, y_values)
                Z = np.broadcast_to(f(X, Y), X.shape)
                if show_surface:
                    fig = go.Figure(data=[go.Surface(x=X, y=Y, z=Z)])
                    fig.update_layout(
                        title="Surface of f(x, y)",
                        scene=dict(
                            xaxis_title="x",
                            yaxis_title="y",
                            zaxis_title="f(x, y)",
                        ),
                    )
                    if show_average:
                        average = calculate_average_value(
                            integral, x_min, x_max, y_min, y_max
                        )
                        st.write(f"Average height: {float(average):.4f}")
                        Z_average = np.full(X.shape, float(average))
                        fig.add_surface(
                            x=X,
                            y=Y,
                            z=Z_average,
                            colorscale=[[0, "violet"], [1, "violet"]],
                            opacity=0.4,
                            showscale=False,
                            hovertemplate="Average height: %{z:.4f}<extra></extra>",
                        )
                    if st.checkbox("Show tangent plane"):
                        tangent_x = st.number_input(
                            "Tangency x",
                            min_value=x_min,
                            max_value=x_max,
                            value=(x_min + x_max) / 2,
                        )
                        tangent_y = st.number_input(
                            "Tangency y",
                            min_value=y_min,
                            max_value=y_max,
                            value=(y_min + y_max) / 2,
                        )
                        st.write(f"Point of tangency: ({tangent_x}, {tangent_y})")
                        derivatives = calculate_derivatives(x_sym, y_sym, f_sym)
                        fx_sym, fy_sym, *_ = derivatives
                        point = {x_sym: tangent_x, y_sym: tangent_y}

                        height = float(f_sym.subs(point))
                        slope_x = float(fx_sym.subs(point))
                        slope_y = float(fy_sym.subs(point))

                        st.write(f"Height: {height:.4f}")
                        st.write(f"Slope in x: {slope_x:.4f}")
                        st.write(f"Slope in y: {slope_y:.4f}")
                        plane_equation = tangent_plane(
                            x_sym, y_sym, tangent_x, tangent_y, height, slope_x, slope_y
                        )
                        st.latex("z = " + sp.latex(plane_equation))
                        if st.checkbox("Compare surface and tangent plane"):
                            show_approximations(
                                f, derivatives, (x_sym, y_sym), bounds,
                                (tangent_x, tangent_y), height, (slope_x, slope_y),
                            )
                        Z_tangent = tangent_plane(
                            X, Y, tangent_x, tangent_y, height, slope_x, slope_y
                        )
                        fig.add_surface(
                            x=X,
                            y=Y,
                            z=Z_tangent,
                            colorscale=[[0, "gold"], [1, "gold"]],
                            opacity=0.5,
                            showscale=False,
                        )
                        fig.add_scatter3d(
                            x=[tangent_x],
                            y=[tangent_y],
                            z=[height],
                            mode="markers",
                            marker=dict(color="black", size=6),
                            name="Point of tangency",
                        )
                    st.plotly_chart(fig)
                if show_contour:
                    contour_fig = go.Figure(
                        data=[go.Contour(x=x_values, y=y_values, z=Z, ncontours=contour_levels)]
                    )
                    contour_fig.update_layout(
                        title="Contours of f(x, y)",
                        xaxis_title="x",
                        yaxis_title="y",
                    )
                    if show_critical_points:
                        fx_sym, fy_sym, fxx_sym, _, _, D_sym = calculate_derivatives(
                            x_sym, y_sym, f_sym
                        )
                        critical_points = find_critical_points(x_sym, y_sym, fx_sym, fy_sym)
                        points = process_critical_points(critical_points, x_sym, y_sym)
                        visible_points = [
                        (px, py) for px, py in points
                        if x_min <= px <= x_max and y_min <= py <= y_max
                        ]
                        if visible_points:
                            labels = []
                            colors = []
                            for px, py in visible_points:
                                coordinates = {x_sym: px, y_sym: py}
                                label, color = classify_point(
                                    D_sym.subs(coordinates),
                                    fxx_sym.subs(coordinates),
                                )
                                labels.append(label)
                                colors.append(color)
                            contour_fig.add_scatter(
                            x=[float(px) for px, py in visible_points],
                            y=[float(py) for px, py in visible_points],
                            mode="markers",
                            text=labels,
                            hovertemplate="%{text}<br>x: %{x}<br>y: %{y}<extra></extra>",
                            marker=dict(color=colors, size=10),
                            name="Critical points",
                            ) 
                    show_direction = st.checkbox("Show gradient and directional derivative")
                    show_optimization = st.checkbox("Show gradient optimization")
                    if show_direction or show_optimization:
                        dx_sym, dy_sym, *_ = calculate_derivatives(x_sym, y_sym, f_sym)
                        fx = create_numerical_function(x_sym, y_sym, dx_sym)
                        fy = create_numerical_function(x_sym, y_sym, dy_sym)
                    if show_direction:
                        add_direction_analysis(contour_fig, f, fx, fy, bounds, midpoint)
                    if show_optimization:
                        add_optimization(contour_fig, f, fx, fy, bounds, midpoint)
                    if st.checkbox("Show constrained optimization"):
                        add_constraint(contour_fig, f_sym, x_sym, y_sym, X, Y, bounds)
                    st.plotly_chart(contour_fig)
        except (sp.SympifyError, TypeError, ValueError, ArithmeticError, NotImplementedError):
            st.write("Enter a valid function of x and y, such as x**2 + y**2.")
