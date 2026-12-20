import matplotlib.pyplot as plt
import sympy as sp
from differentiation import (
    calculate_angle,
    calculate_derivatives,
    calculate_directional_derivative,
    calculate_error,
    calculate_error_reduction,
    calculate_gradient,
    classify_point,
    create_hessian_matrix,
    create_numerical_function,
    displacement_vector,
    evaluate_function,
    find_critical_points,
    get_steepest_descent,
    get_unit_vector,
    get_vector_magnitude,
    process_critical_points,
    quadratic_term,
    second_order_taylor,
    tangent_plane,
)
from display import (
    display_approximation_results,
    display_directional_results,
    display_results,
)
from integration import calculate_average_value, calculate_double_integral
from plotting import (
    create_average_value_plot,
    create_contour,
    create_surface,
    create_tangent_plane,
    plot_convergence,
    add_constraint_curve
)
from optimization import (
    gradient_optimization,
    extract_coordinates,
    calculate_optimization_metrics,
    display_optimization_metrics,
    calculate_optimization_values,
    solve_constrained_optimization,
)
from user_input import (
    get_approximation_point,
    get_direction_vector,
    get_float,
    get_function_input,
    get_graph_domain,
    get_integer,
    get_integral_bounds,
    get_iteration_limit,
    get_learning_rate,
    get_optimization_mode,
    get_tolerance,
    get_user_input,
    get_constraint_input,
    ask_run_constraint
)

def main(): 
    x, y = get_user_input()
    minimum_coordinate, maximum_coordinate, resolution = get_graph_domain()
    
    x_sym, y_sym, f_sym = get_function_input()

    run_constrained = ask_run_constraint()
    if run_constrained:
        g_sym = get_constraint_input(x_sym, y_sym)
        constrained_min, constrained_max = solve_constrained_optimization(
            f_sym, x_sym, y_sym, g_sym
        )

        if constrained_min is None:
            print("No constrained candidates found.")
        elif constrained_min == constrained_max:
            print(f"Only constrained candidate (x, y, f): {constrained_min}")
        else:
            print(f"Lowest candidate (x, y, f): {constrained_min}")
            print(f"Highest candidate (x, y, f): {constrained_max}")

    x_lower, x_upper, y_lower, y_upper = get_integral_bounds()
    double_integral = calculate_double_integral(f_sym, x_sym, y_sym, x_lower, 
        x_upper, y_lower, y_upper
    )
    print(f"\nDouble Integral of f(x, y) over the region [{x_lower}, {x_upper}] x [{y_lower}, {y_upper}]: {double_integral}")

    average_value = calculate_average_value(double_integral, x_lower, x_upper, y_lower, y_upper)
    print(f"Average Value of f(x, y) over the region [{x_lower}, {x_upper}] x [{y_lower}, {y_upper}]: {average_value}")

    f = create_numerical_function(x_sym, y_sym, f_sym)
    create_average_value_plot(
        f, average_value, x_lower, x_upper, y_lower, y_upper
    )
    
    fx_sym, fy_sym, fxx_sym, fyy_sym, fxy_sym, D_sym = calculate_derivatives(x_sym, y_sym, f_sym)

    H_sym = create_hessian_matrix(fxx_sym, fyy_sym, fxy_sym)
    H_value = H_sym.subs({x_sym: x, y_sym: y})

    fx_numeric = create_numerical_function(x_sym, y_sym, fx_sym)
    fy_numeric = create_numerical_function(x_sym, y_sym, fy_sym)

    start_position = (x, y)
    learning_rate = get_learning_rate()
    iteration_limit = get_iteration_limit()
    tolerance = get_tolerance()
    maximize = get_optimization_mode()
    optimization_name = "Gradient Ascent" if maximize else "Gradient Descent"
    optimization_path, status = gradient_optimization(fx_numeric, fy_numeric, start_position, learning_rate=learning_rate, iterations=iteration_limit, tolerance=tolerance, maximization=maximize)
    path_x, path_y = extract_coordinates(optimization_path)

    (iterations_taken, initial_position, final_position, 
     initial_value, final_value, improvement) = calculate_optimization_metrics(optimization_path, f, maximize)
    
    final_x, final_y = final_position
    final_point = {x_sym: final_x, y_sym: final_y}
    final_D = D_sym.subs(final_point)
    final_fxx = fxx_sym.subs(final_point)
    if status == "Converged":
        final_classification, final_color = classify_point(final_D, final_fxx)
        print(f"\nFinal Point Classification: {final_classification}")
    else:
        final_classification = "Not converged"
        final_color = "gray"


    display_optimization_metrics(iterations_taken, initial_position, final_position, initial_value, final_value, improvement, status, optimization_name)
    function_values = calculate_optimization_values(optimization_path, f)
    fig_convergence, ax_convergence = plot_convergence(function_values, optimization_name)

    f_value, fx_value, fy_value = evaluate_function(f_sym, fx_sym, fy_sym, x_sym, y_sym, x, y)

    gradient_vector = calculate_gradient(fx_value, fy_value)

    gradient_magnitude = get_vector_magnitude(gradient_vector)

    unit_gradient = get_unit_vector(gradient_vector, gradient_magnitude)

    direction_vector = get_direction_vector()
    
    direction_magnitude = get_vector_magnitude(direction_vector)
    
    unit_direction_vector = get_unit_vector(direction_vector, direction_magnitude)

    directional_derivative = calculate_directional_derivative(gradient_vector, unit_direction_vector)
    
    theta_degrees = calculate_angle(gradient_vector, direction_vector)

    steepest_descent = get_steepest_descent(unit_gradient)
    
    display_results(x, y, f_value, fx_value, fy_value, gradient_vector, gradient_magnitude, unit_gradient)

    display_directional_results(direction_vector, unit_direction_vector, directional_derivative, theta_degrees)
    
    fig, ax = create_surface(f, minimum_coordinate, maximum_coordinate, resolution)

    create_tangent_plane(ax, x, y, f_value, fx_value, fy_value)

    ax.scatter(x, y, float(f_value), color="black", s=120, marker="*", label=f"Point of Tangency: ({x:.2f}, {y:.2f}, {float(f_value):.2f})")

    approx_x, approx_y = get_approximation_point()
    linear_approximation = tangent_plane(approx_x, approx_y, x, y, f_value, fx_value, fy_value)
    actual_value = f(approx_x, approx_y)

    h = displacement_vector(x, y, approx_x, approx_y)
    quadratic_term_value = quadratic_term(h, H_value)
    taylor_approximation = second_order_taylor(f_value, gradient_vector, h, quadratic_term_value)

    error, percent_error = calculate_error(actual_value, linear_approximation)
    taylor_error, taylor_percent_error = calculate_error(actual_value, taylor_approximation)
    error_reduction, percent_reduction = calculate_error_reduction(error, taylor_error)
    display_approximation_results(
        actual_value, linear_approximation, taylor_approximation,
        error, taylor_error, percent_error, taylor_percent_error,
        error_reduction, percent_reduction,
    )
    ax.scatter(approx_x, approx_y, float(actual_value), color="cyan", s=80, marker="o", label=f"Actual Point: ({approx_x:.2f}, {approx_y:.2f}, {float(actual_value):.2f})")
    ax.scatter(approx_x, approx_y, float(taylor_approximation), color="magenta", s=80, marker="D", label=f"Approximation Point: ({approx_x:.2f}, {approx_y:.2f}, {float(taylor_approximation):.2f})")
    ax.plot([approx_x, approx_x], [approx_y, approx_y], [float(actual_value), float(taylor_approximation)], color="black", linestyle="--", linewidth=2, label="Absolute Error")
    
    
    fig_contour, ax_contour = create_contour(f, minimum_coordinate, maximum_coordinate, resolution)

    if run_constrained:
        g = create_numerical_function(x_sym, y_sym, g_sym)
        add_constraint_curve(
            ax_contour, g, minimum_coordinate, maximum_coordinate, resolution
        )
        if constrained_min is not None:
            candidate_x, candidate_y, _ = constrained_min
            ax_contour.scatter(
                float(candidate_x), float(candidate_y),
                color="black", marker="o", s=60,
            )
    
    critical_points = find_critical_points(x_sym, y_sym, fx_sym, fy_sym)
    critical_points = process_critical_points(critical_points, x_sym, y_sym)
    
    for critical_x, critical_y in critical_points:
        critical_x = float(critical_x)
        critical_y = float(critical_y)
        critical_z = f(critical_x, critical_y)

        point = {x_sym: critical_x, y_sym: critical_y}
        D_auto = D_sym.subs(point)
        fxx_auto = fxx_sym.subs(point)
        classification, point_color = classify_point(D_auto, fxx_auto)

        print(
            f"({critical_x:5.2f}, {critical_y:5.2f}) | "
            f"D = {float(D_auto):8.4f} | {classification}"
        )
        ax.scatter(
            critical_x, critical_y, critical_z,
            color=point_color,
            s=100,
            label=f"{classification}: ({critical_x:.2f}, {critical_y:.2f}, {critical_z:.2f})",
        )
        
        ax_contour.scatter(critical_x, critical_y, color=point_color, s=100,
            label=f"{classification}: ({critical_x:.2f}, {critical_y:.2f})"
        )

    function_latex = sp.latex(f_sym)

    ax_contour.set_xlabel("x")
    ax_contour.set_ylabel("y")
    ax_contour.set_title(rf"$f(x, y) = {function_latex}$")

    ax_contour.quiver(x, y, gradient_vector[0], gradient_vector[1], color = "black", 
            label= "Gradient Vector", angles="xy", scale_units="xy", scale=1
        )
    
    if unit_direction_vector is not None:
        ax_contour.quiver(x, y, unit_direction_vector[0], unit_direction_vector[1], color = "orange", 
            label= "Unit Direction Vector", angles="xy", scale_units="xy", scale=1
        )

    if steepest_descent is not None:
        ax_contour.quiver(x, y, steepest_descent[0], steepest_descent[1], color = "purple", 
            label= "Steepest Descent", angles="xy", scale_units="xy", scale=1
        )

    ax_contour.plot(path_x, path_y, color="red", linestyle="--",
        linewidth=2, marker="o", markersize=3, label=f"{optimization_name} Path"
    )

    ax_contour.scatter(path_x[0], path_y[0], color=final_color, s=100, marker="s", label=f"Initial Position: {final_classification}", zorder=5)
    ax_contour.scatter(path_x[-1], path_y[-1], color=final_color, s=180, marker="*", label=f"Final Position: {final_classification}", zorder=6)

    ax_contour.set_aspect("equal")
    
    ax.plot(path_x, path_y, f(path_x, path_y), color="red", linestyle="--",
        linewidth=2, marker="o", markersize=3, label=f"{optimization_name} Path"
    )
    ax.scatter(path_x[0], path_y[0], f(path_x[0], path_y[0]), 
        color="green", s=100, marker="s", label=f"Initial Position", zorder=5
    )
    ax.scatter(path_x[-1], path_y[-1], f(path_x[-1], path_y[-1]), 
        color=final_color, s=180, marker="*", label=f"Final Position: {final_classification}", zorder=6
    )
    ax_contour.legend()

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("f(x, y)")
    ax.set_title(rf"$f(x, y) = {function_latex}$")
    ax.legend()
    
    
    plt.show()

if __name__ == "__main__":
    main()
