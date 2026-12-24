import numpy as np
import sympy as sp
from differentiation import calculate_gradient, get_vector_magnitude


def gradient_optimization_step(position, gradient, learning_rate, maximize=False):
    if maximize:
        new_position = position + learning_rate * gradient
    else:
        new_position = position - learning_rate * gradient
    return new_position


def gradient_optimization(fx_numeric, fy_numeric, start_position, learning_rate, iterations, tolerance, maximization):
    position = np.array(start_position, dtype=float)
    path = [position.copy()]
    status = "Maximum iterations reached"
    for i in range(iterations):
        position_x, position_y = position
        fx_value = fx_numeric(position_x, position_y)
        fy_value = fy_numeric(position_x, position_y)
        gradient = calculate_gradient(fx_value, fy_value)
        gradient_magnitude = get_vector_magnitude(gradient)
        gradient_finite = np.isfinite(gradient_magnitude)
        if not gradient_finite:
            print("Gradient magnitude is not finite. Stopping gradient descent.")
            status = "Numerical instability detected"
            break
        if gradient_magnitude < tolerance:
            status = "Converged"
            break
        position = gradient_optimization_step(position, gradient, learning_rate, maximization)
        path.append(position.copy())
        
    return path, status


def extract_coordinates(descent_path):
    descent_path = np.array(descent_path)
    x_coords = descent_path[:, 0]
    y_coords = descent_path[:, 1]
    return x_coords, y_coords


def calculate_optimization_metrics(optimization_path, f, maximization):
    iterations_taken = len(optimization_path) - 1
    initial_position = optimization_path[0]
    final_position = optimization_path[-1]
    initial_value = f(*initial_position)
    final_value = f(*final_position)
    if maximization:
        improvement = final_value - initial_value
    else:
        improvement = initial_value - final_value

    return iterations_taken, initial_position, final_position, initial_value, final_value, improvement


def display_optimization_metrics(iterations_taken, initial_position, final_position, initial_value, final_value, improvement, status, optimization_name):
    print(f"\n{optimization_name} Metrics")
    print(f"Status: {status}")
    print(f"Iterations: {iterations_taken}")
    print(f"Initial Position: ({initial_position[0]:.4f}, {initial_position[1]:.4f})")
    print(f"Final Position: ({final_position[0]:.4f}, {final_position[1]:.4f})")
    print(f"Initial Function Value: {initial_value:.4f}")
    print(f"Final Function Value: {final_value:.4f}")
    print(f"Improvement in Function Value: {improvement:.4f}")


def calculate_optimization_values(optimization_path, f):
    function_values = []
    for position in optimization_path:
        function_value = f(*position)
        function_values.append(function_value)
    return function_values


def build_lagrange_equations(f_sym, x_sym, y_sym, g_sym):
    lagrange_multiplier = sp.symbols("lambda")
    lagrange_equation = f_sym - lagrange_multiplier * g_sym
    lagrange_eq_x = sp.diff(lagrange_equation, x_sym)
    lagrange_eq_y = sp.diff(lagrange_equation, y_sym)
    lagrange_eq_lambda = sp.diff(lagrange_equation, lagrange_multiplier)
    return lagrange_multiplier, lagrange_eq_x, lagrange_eq_y, lagrange_eq_lambda


def solve_lagrange_equations(equations, x_sym, y_sym, lagrange_multiplier):
    solved_equations = sp.solve(equations, (x_sym, y_sym, lagrange_multiplier), dict=True)
    return solved_equations


def evaluate_lagrange_solutions(f_sym, solved_equations, x_sym, y_sym):
    evaluated_solutions = []
    for solution in solved_equations:
        x_value = solution[x_sym]
        y_value = solution[y_sym]
        f_value = f_sym.subs({x_sym: x_value, y_sym: y_value})
        evaluated_solutions.append((x_value, y_value, f_value))
    return evaluated_solutions


def find_candidate_extrema(candidates):
    if not candidates:
        return None, None

    minimum = min(candidates, key=lambda candidate: candidate[2])
    maximum = max(candidates, key=lambda candidate: candidate[2])
    return minimum, maximum


def solve_constrained_optimization(f_sym, x_sym, y_sym, g_sym):
    lagrange_multiplier, lagrange_eq_x, lagrange_eq_y, lagrange_eq_lambda = build_lagrange_equations(f_sym, x_sym, y_sym, g_sym)
    equations = [lagrange_eq_x, lagrange_eq_y, lagrange_eq_lambda]
    solved_equations = solve_lagrange_equations(equations, x_sym, y_sym, lagrange_multiplier)
    evaluated_solutions = evaluate_lagrange_solutions(f_sym, solved_equations, x_sym, y_sym)
    minimum, maximum = find_candidate_extrema(evaluated_solutions)
    return minimum, maximum


def gradient_optimization_3d(
    fx_numeric, fy_numeric, fz_numeric, start_position, learning_rate,
    iterations, tolerance, maximization
):
    position = np.array(start_position, dtype=float)
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise ValueError("The starting point must have three finite coordinates.")
    path = [position.copy()]
    status = "Maximum iterations reached"

    for step in range(iterations + 1):
        gradient = np.array([
            fx_numeric(*position), fy_numeric(*position), fz_numeric(*position),
        ], dtype=float)
        gradient_magnitude = get_vector_magnitude(gradient)
        if not np.isfinite(gradient_magnitude):
            status = "Numerical instability detected"
            break
        if gradient_magnitude < tolerance:
            status = "Converged"
            break
        if step == iterations:
            break
        new_position = gradient_optimization_step(
            position, gradient, learning_rate, maximization
        )
        if not np.all(np.isfinite(new_position)):
            status = "Numerical instability detected"
            break
        position = new_position
        path.append(position.copy())

    return path, status


def solve_constrained_optimization_3d(f_sym, x_sym, y_sym, z_sym, g_sym):
    multiplier = sp.Dummy("lambda", real=True)
    symbols = (x_sym, y_sym, z_sym)
    lagrangian = f_sym - multiplier * g_sym
    equations = [sp.diff(lagrangian, symbol) for symbol in (*symbols, multiplier)]
    solutions = sp.solve(equations, (*symbols, multiplier), dict=True)
    candidates = []

    for solution in solutions:
        if not all(symbol in solution for symbol in symbols):
            continue
        point = tuple(solution[symbol] for symbol in symbols)
        if not all(value.is_real is True and value.is_finite is True for value in point):
            continue
        f_value = sp.sympify(f_sym).subs(dict(zip(symbols, point)))
        if f_value.is_real is True and f_value.is_finite is True:
            candidates.append((*point, f_value))

    if not candidates:
        return None, None
    minimum = min(candidates, key=lambda candidate: candidate[3])
    maximum = max(candidates, key=lambda candidate: candidate[3])
    return minimum, maximum


def extract_coordinates_3d(optimization_path):
    path = np.array(optimization_path)
    return path[:, 0], path[:, 1], path[:, 2]
