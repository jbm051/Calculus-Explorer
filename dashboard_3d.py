"""Streamlit views for the calculus engine's three-variable tools."""

import ast
import operator

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp

from differentiation import (
    analyze_critical_points_3d,
    calculate_directional_derivative_3d,
    calculate_hessian_3d,
    create_numerical_function_3d,
    evaluate_function_3d,
    evaluate_scalar_grid_3d,
    linear_approximation_3d,
    second_order_taylor_3d,
)
from integration import calculate_average_value_3d, calculate_triple_integral
from optimization import (
    calculate_optimization_metrics,
    calculate_optimization_values,
    gradient_optimization_3d,
    solve_constrained_optimization_3d,
)
from vector_calculus import (
    calculate_curl_3d,
    calculate_divergence_3d,
    calculate_surface_area,
    calculate_surface_flux,
    compare_box_flux_methods,
    evaluate_vector_field_grid_3d,
    integrate_vector_field_along_path_3d,
)

OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}
FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp,
    "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs,
}
INPUT_ERRORS = (SyntaxError, ValueError, TypeError, ArithmeticError, NotImplementedError)


def parse_expression(text, symbols=()):
    names = {str(symbol): symbol for symbol in symbols}
    names.update(pi=sp.pi, E=sp.E)

    def convert(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.sympify(node.value)
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](convert(node.left), convert(node.right))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
            return FUNCTIONS[node.func.id](convert(node.args[0]))
        raise ValueError("Use the listed variables, ordinary arithmetic, and standard math functions.")

    return convert(ast.parse(text.strip().replace("^", "**"), mode="eval").body)


def plot_values(values, shape):
    values = np.broadcast_to(values, shape)
    if np.iscomplexobj(values):
        raise ValueError("The plot requires real values.")
    return np.where(np.isfinite(values), values, np.nan)


def number_point(label):
    return tuple(st.number_input(f"{label} {axis}", value=0.0) for axis in "xyz")


def show_slice(f, bounds):
    z_min, z_max = bounds[2]
    z_value = st.slider("Slice z", z_min, z_max, (z_min + z_max) / 2)
    resolution = st.number_input("Slice points per axis", 2, 150, 50)
    x = np.linspace(*bounds[0], resolution)
    y = np.linspace(*bounds[1], resolution)
    X, Y = np.meshgrid(x, y)
    with np.errstate(all="ignore"):
        heights = plot_values(f(X, Y, z_value), X.shape)
    if not np.any(np.isfinite(heights)):
        raise ValueError("This slice has no finite real values to display.")
    fig = go.Figure(go.Surface(x=x, y=y, z=heights))
    fig.update_layout(
        title=f"Slice at z = {z_value:g}",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="f(x, y, z)"),
    )
    st.plotly_chart(fig)


def show_level_surface(f, bounds):
    resolution = st.number_input("Volume points per axis", 3, 60, 25, step=2)
    with np.errstate(all="ignore"):
        X, Y, Z, values = evaluate_scalar_grid_3d(f, *bounds, resolution)
        values = plot_values(values, X.shape)
    finite_values = values[np.isfinite(values)]
    if not finite_values.size:
        st.info("There are no finite real values in this box.")
        return
    minimum = float(finite_values.min())
    maximum = float(finite_values.max())
    if minimum == maximum:
        st.info(f"All sampled points have value {minimum:g}, so there is no distinct surface to draw.")
        return

    st.caption(f"Sampled values range from {minimum:.6g} to {maximum:.6g}.")
    default_level = 1.0 if minimum < 1.0 < maximum else minimum / 2 + maximum / 2
    level = st.slider(
        "Level value", minimum, maximum, default_level,
        step=(maximum / 500 - minimum / 500) or (maximum - minimum),
        format="%.6g",
    )
    if not minimum < level < maximum:
        st.info("Choose a level strictly between the sampled minimum and maximum.")
        return

    fig = go.Figure(go.Isosurface(
        x=X.ravel(), y=Y.ravel(), z=Z.ravel(), value=values.ravel(),
        isomin=level, isomax=level, surface=dict(count=1),
        caps=dict(x_show=False, y_show=False, z_show=False),
        showscale=False,
        hovertemplate="x: %{x:.3g}<br>y: %{y:.3g}<br>z: %{z:.3g}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Level surface f(x, y, z) = {level:g}",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
    )
    st.plotly_chart(fig)


def show_point_analysis(f_sym, symbols):
    point = number_point("Evaluation point")
    direction = number_point("Direction")
    comparison = number_point("Comparison point")
    height, gradient = evaluate_function_3d(f_sym, *symbols, *point)
    hessian = calculate_hessian_3d(f_sym, *symbols).subs(dict(zip(symbols, point)))
    derivative = calculate_directional_derivative_3d(gradient, direction)
    displacement = np.subtract(comparison, point)
    actual = f_sym.subs(dict(zip(symbols, comparison)))
    linear = linear_approximation_3d(float(height), gradient, displacement)
    quadratic = second_order_taylor_3d(float(height), gradient, hessian, displacement)
    st.write(f"Function value: {height} · Gradient: {gradient}")
    st.latex("H = " + sp.latex(hessian))
    st.write("Directional derivative: " + ("Undefined for a zero direction" if derivative is None else f"{derivative:.6g}"))
    st.write(f"Actual value at the comparison point: {actual}")
    st.table([
        {"Method": name, "Prediction": float(prediction), "Absolute error": abs(float(actual) - float(prediction))}
        for name, prediction in (("Linear", linear), ("Second-order Taylor", quadratic))
    ])


def show_gradient_search(f_sym, f, symbols):
    start = number_point("Starting point")
    maximize = st.radio("Search direction", ["Descent", "Ascent"], horizontal=True) == "Ascent"
    rate = st.number_input("Learning rate", min_value=0.000001, value=0.1, format="%.6f")
    iterations = st.number_input("Iteration limit", 1, 10000, 100)
    tolerance = st.number_input("Gradient tolerance", min_value=1e-9, value=1e-6, format="%.9f")
    if not st.button("Run gradient search"):
        return
    partials = [create_numerical_function_3d(*symbols, sp.diff(f_sym, symbol)) for symbol in symbols]
    path, status = gradient_optimization_3d(*partials, start, rate, iterations, tolerance, maximize)
    steps, _, final, initial, value, improvement = calculate_optimization_metrics(path, f, maximize)
    st.write(f"{status} · {steps} updates · Final point: {tuple(float(v) for v in final)}")
    st.write(f"Initial value: {initial:.6g} · Final value: {value:.6g} · Improvement: {improvement:.6g}")
    px, py, pz = np.asarray(path).T
    fig = go.Figure(go.Scatter3d(x=px, y=py, z=pz, mode="lines+markers"))
    fig.update_layout(title="Optimization path", scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z"))
    st.plotly_chart(fig)
    values = calculate_optimization_values(path, f)
    convergence = go.Figure(go.Scatter(x=list(range(len(values))), y=values))
    convergence.update_layout(title="Optimization convergence", xaxis_title="Iteration", yaxis_title="f(x, y, z)")
    st.plotly_chart(convergence)


def show_box_flux_comparison(field, symbols, bounds):
    limits = tuple(sp.Rational(str(value)) for pair in bounds for value in pair)
    face_fluxes, face_total, divergence_total, difference = compare_box_flux_methods(
        *field, *symbols, *limits
    )
    rows = []
    box = go.Figure()
    for axis_index, axis in enumerate("xyz"):
        first, second = [index for index in range(3) if index != axis_index]
        for side_index, side in enumerate(("lower", "upper")):
            flux = face_fluxes[f"{axis}_{side}"]
            fixed = bounds[axis_index][side_index]
            label = f"{axis} = {fixed:g} ({side})"
            if flux.is_finite is True and flux.is_positive is True:
                direction, color = "Outward", "royalblue"
            elif flux.is_finite is True and flux.is_negative is True:
                direction, color = "Inward", "darkorange"
            elif flux.is_zero is True:
                direction, color = "Zero", "lightgray"
            else:
                direction, color = "Undetermined", "lightgray"
            rows.append({"Face": label, "Signed flux": str(flux), "Net flow": direction})

            coordinates = [None, None, None]
            coordinates[axis_index] = [fixed] * 4
            lo, hi = bounds[first]
            coordinates[first] = [lo, hi, hi, lo]
            lo, hi = bounds[second]
            coordinates[second] = [lo, lo, hi, hi]
            box.add_mesh3d(
                x=coordinates[0], y=coordinates[1], z=coordinates[2],
                i=[0, 0], j=[1, 2], k=[2, 3],
                name=label, color=color, opacity=0.6,
                text=[f"{label}<br>Signed flux: {flux}"] * 4,
                hoverinfo="text",
            )

    st.table(rows)
    st.write(f"Sum of face fluxes: {face_total}")
    st.write(f"Volume integral of divergence: {divergence_total}")
    st.write(f"Difference (face sum minus volume integral): {difference}")
    st.caption("Blue: outward. Orange: inward. Gray: zero or undetermined net flux.")
    box.update_layout(
        title="Net flux through each face",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
    )
    st.plotly_chart(box)


def show_vector_tools(symbols, bounds):
    inputs = [
        st.text_input(f"Field component {name}", value=default)
        for name, default in zip("PQR", ("-y", "x", "0"))
    ]
    field = tuple(parse_expression(text, symbols) for text in inputs)
    divergence = calculate_divergence_3d(*field, *symbols)
    curl = calculate_curl_3d(*field, *symbols)
    st.latex(r"\nabla\cdot\mathbf{F} = " + sp.latex(divergence))
    st.latex(r"\nabla\times\mathbf{F} = " + sp.latex(curl))
    if st.button("Compare box flux methods"):
        show_box_flux_comparison(field, symbols, bounds)
    show_plot = st.checkbox("Show 3D vector field", value=True)
    path_points = None
    if st.checkbox("Calculate a line integral"):
        t = sp.Symbol("t", real=True)
        coordinates = [
            st.text_input(f"Path {axis}(t)", value=default)
            for axis, default in zip("xyz", ("cos(t)", "sin(t)", "0"))
        ]
        start_text = st.text_input("Start t", value="0")
        end_text = st.text_input("End t", value="2*pi")
        if st.button("Integrate along path"):
            path = tuple(parse_expression(text, (t,)) for text in coordinates)
            start = parse_expression(start_text)
            end = parse_expression(end_text)
            if not np.all(np.isfinite([float(start), float(end)])):
                raise ValueError("Enter finite real path bounds.")
            integral = integrate_vector_field_along_path_3d(*field, *symbols, *path, t, start, end)
            st.latex(r"\int_C \mathbf{F}\cdot d\mathbf{r} = " + sp.latex(integral))
            if show_plot:
                T = np.linspace(float(start), float(end), 150)
                path_points = [plot_values(sp.lambdify(t, coord, "numpy")(T), T.shape) for coord in path]
    if show_plot:
        samples = st.number_input("Grid points per axis", 2, 12, 5)
        X, Y, Z = np.meshgrid(*(np.linspace(*pair, samples) for pair in bounds), indexing="ij")
        with np.errstate(all="ignore"):
            U, V, W = evaluate_vector_field_grid_3d(*field, *symbols, X, Y, Z)
        U, V, W = (plot_values(values, X.shape) for values in (U, V, W))
        valid = np.isfinite(U) & np.isfinite(V) & np.isfinite(W) & ((U != 0) | (V != 0) | (W != 0))
        fig = go.Figure()
        if np.any(valid):
            fig.add_cone(x=X[valid], y=Y[valid], z=Z[valid], u=U[valid], v=V[valid], w=W[valid], anchor="tail", showscale=False)
        else:
            st.info("There are no finite nonzero vectors in this view.")
        if path_points is not None:
            px, py, pz = path_points
            fig.add_scatter3d(x=px, y=py, z=pz, mode="lines", name="Path")
        fig.update_layout(title="3D vector field", scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"))
        st.plotly_chart(fig)


def show_parametric_surface(symbols):
    u, v = sp.symbols("u v", real=True)
    with st.form("parametric_surface"):
        coordinate_inputs = [
            st.text_input(f"Surface {axis}(u, v)", value=default)
            for axis, default in zip(
                "xyz", ("sin(u)*cos(v)", "sin(u)*sin(v)", "cos(u)")
            )
        ]
        bound_inputs = [
            st.text_input(label, value=default)
            for label, default in (
                ("Start u", "0"), ("End u", "pi"),
                ("Start v", "0"), ("End v", "2*pi"),
            )
        ]
        resolution = st.number_input("Surface points per parameter", 3, 100, 40)
        show_flux = st.checkbox("Calculate flux", value=True)
        field_inputs = [
            st.text_input(f"Flux field component {component}", value=axis)
            for component, axis in zip("PQR", "xyz")
        ]
        st.caption("Flux orientation follows the cross product of the u tangent with the v tangent.")
        submitted = st.form_submit_button("Plot and calculate")
    if not submitted:
        return

    surface = tuple(parse_expression(text, (u, v)) for text in coordinate_inputs)
    limits = tuple(parse_expression(text) for text in bound_inputs)
    u_start, u_end, v_start, v_end = map(float, limits)
    if not np.all(np.isfinite([u_start, u_end, v_start, v_end])):
        raise ValueError("Enter finite real parameter bounds.")
    if u_start >= u_end or v_start >= v_end:
        raise ValueError("Each end parameter must be greater than its start.")

    U, V = np.meshgrid(np.linspace(u_start, u_end, resolution),
                       np.linspace(v_start, v_end, resolution))
    with np.errstate(all="ignore"):
        X, Y, Z = (
            plot_values(sp.lambdify((u, v), coordinate, "numpy")(U, V), U.shape)
            for coordinate in surface
        )
    if np.any(np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)):
        fig = go.Figure(go.Surface(x=X, y=Y, z=Z, showscale=False))
        fig.update_layout(
            title="Parametric surface",
            scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        )
        st.plotly_chart(fig)
    else:
        st.info("There are no finite real surface points to plot for these parameters.")

    area = calculate_surface_area(*surface, u, v, *limits)
    st.latex(r"\text{Surface area} = " + sp.latex(area))
    if show_flux:
        field = tuple(parse_expression(text, symbols) for text in field_inputs)
        flux = calculate_surface_flux(*field, *symbols, *surface, u, v, *limits)
        st.latex(r"\text{Oriented flux} = " + sp.latex(flux))


def show_dashboard_3d():
    symbols = sp.symbols("x y z", real=True)
    st.sidebar.header("3D bounds")
    bounds = tuple(
        (st.sidebar.number_input(f"Minimum {axis}", value=-2.0),
         st.sidebar.number_input(f"Maximum {axis}", value=2.0))
        for axis in "xyz"
    )
    tool = st.selectbox("3D tool", [
        "Slice viewer", "Level surface viewer", "Point analysis and Taylor approximations", "Critical points",
        "Box integration", "Gradient optimization", "Constrained optimization", "Vector calculus",
        "Parametric surface",
    ])
    try:
        if tool == "Parametric surface":
            show_parametric_surface(symbols)
            return
        if any(not np.all(np.isfinite(pair)) or pair[0] >= pair[1] for pair in bounds):
            st.warning("Each axis needs finite bounds with the minimum below the maximum.")
            return
        if tool == "Vector calculus":
            show_vector_tools(symbols, bounds)
            return
        text = st.text_input("Enter f(x, y, z)", value="x**2 + y**2 + z**2")
        f_sym = parse_expression(text, symbols)
        f = create_numerical_function_3d(*symbols, f_sym)
        if tool == "Slice viewer":
            show_slice(f, bounds)
        elif tool == "Level surface viewer":
            show_level_surface(f, bounds)
        elif tool == "Point analysis and Taylor approximations":
            show_point_analysis(f_sym, symbols)
        elif tool == "Critical points":
            if st.button("Find critical points"):
                points = analyze_critical_points_3d(f_sym, *symbols)
                if points:
                    st.table([
                        {"x": str(x), "y": str(y), "z": str(z), "Classification": label}
                        for (x, y, z), label in points
                    ])
                else:
                    st.info("No isolated real critical points were found.")
        elif tool == "Box integration":
            if st.button("Integrate over box"):
                limits = tuple(value for pair in bounds for value in pair)
                integral = calculate_triple_integral(f_sym, *symbols, *limits)
                average = calculate_average_value_3d(integral, *limits)
                st.latex(r"\iiint_B f\,dV = " + sp.latex(integral))
                st.latex(r"f_{\mathrm{avg}} = " + sp.latex(average))
        elif tool == "Gradient optimization":
            show_gradient_search(f_sym, f, symbols)
        elif tool == "Constrained optimization":
            text = st.text_input("Constraint g(x, y, z) = 0", value="x**2 + y**2 + z**2 - 1")
            if st.button("Find constrained candidates"):
                constraint = parse_expression(text, symbols)
                low, high = solve_constrained_optimization_3d(f_sym, *symbols, constraint)
                if low is None:
                    st.info("No isolated real constrained candidates were found.")
                else:
                    st.write(f"Lowest candidate (x, y, z, f): {low}")
                    if high != low:
                        st.write(f"Highest candidate (x, y, z, f): {high}")
    except INPUT_ERRORS as error:
        st.warning(f"Could not complete the calculation. {error}")
