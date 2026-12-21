import numpy as np
import sympy as sp


def calculate_derivatives(x_sym, y_sym, f_sym):
    fx_sym = sp.diff(f_sym, x_sym)
    fy_sym = sp.diff(f_sym, y_sym)
    fxx_sym = sp.diff(fx_sym, x_sym)
    fyy_sym = sp.diff(fy_sym, y_sym)
    fxy_sym = sp.diff(fx_sym, y_sym)
    D_sym = fxx_sym * fyy_sym - fxy_sym ** 2

    return fx_sym, fy_sym, fxx_sym, fyy_sym, fxy_sym, D_sym


def calculate_gradient_3d(f_sym, x_sym, y_sym, z_sym):
    fx_sym = sp.diff(f_sym, x_sym)
    fy_sym = sp.diff(f_sym, y_sym)
    fz_sym = sp.diff(f_sym, z_sym)

    return fx_sym, fy_sym, fz_sym


def calculate_hessian_3d(f_sym, x_sym, y_sym, z_sym):
    fx_sym, fy_sym, fz_sym = calculate_gradient_3d(f_sym, x_sym, y_sym, z_sym)
    fxx_sym, fxy_sym, fxz_sym = sp.diff(fx_sym, x_sym), sp.diff(fx_sym, y_sym), sp.diff(fx_sym, z_sym)
    fyx_sym, fyy_sym, fyz_sym = sp.diff(fy_sym, x_sym), sp.diff(fy_sym, y_sym), sp.diff(fy_sym, z_sym)
    fzx_sym, fzy_sym, fzz_sym = sp.diff(fz_sym, x_sym), sp.diff(fz_sym, y_sym), sp.diff(fz_sym, z_sym)
    hessian = sp.Matrix([
        [fxx_sym, fxy_sym, fxz_sym],
        [fyx_sym, fyy_sym, fyz_sym],
        [fzx_sym, fzy_sym, fzz_sym],
    ])

    return hessian


def find_critical_points_3d(f_sym, x_sym, y_sym, z_sym):
    gradient = calculate_gradient_3d(f_sym, x_sym, y_sym, z_sym)
    solutions = sp.solve(gradient, (x_sym, y_sym, z_sym), dict=True)

    return solutions


def classify_point_3d(hessian_at_point, tolerance=1e-9):
    hessian = np.array(hessian_at_point, dtype=float)
    eigenvalues = np.linalg.eigvalsh(hessian)
    positive = eigenvalues > tolerance
    negative = eigenvalues < -tolerance

    if np.all(positive):
        return "Local Minimum"
    if np.all(negative):
        return "Local Maximum"
    if np.any(positive) and np.any(negative):
        return "Saddle Point"
    return "Second Derivative Test inconclusive"


def classify_point(D_auto, fxx_auto):
    if D_auto < 0:
        classification = "Saddle Point"
        point_color = "Green"

    elif D_auto > 0 and fxx_auto > 0:
        classification = "Local Minimum"
        point_color = "Blue"

    elif D_auto > 0 and fxx_auto < 0:
        classification = "Local Maximum"
        point_color = "Red"

    elif D_auto == 0:
        classification = "Second Derivative Test inconclusive"
        point_color = "Grey"

    return classification, point_color


def find_critical_points(x_sym, y_sym, fx_sym, fy_sym):
    critical_points = sp.solve([fx_sym, fy_sym], [x_sym, y_sym])
    
    return critical_points


def evaluate_function(f_sym, fx_sym, fy_sym, x_sym, y_sym, x, y):
    point = {x_sym: x, y_sym: y}
    f_value = f_sym.subs(point)
    fx_value = fx_sym.subs(point)
    fy_value = fy_sym.subs(point)

    return f_value, fx_value, fy_value


def get_unit_vector(vector, magnitude):
    if magnitude == 0:
        return None
    
    unit_vector = np.divide(vector, magnitude)
    
    return unit_vector


def calculate_directional_derivative(gradient_vector, unit_direction_vector):
    if unit_direction_vector is None:
        return None
    else: directional_derivative = np.dot(gradient_vector, unit_direction_vector)

    return directional_derivative


def calculate_angle(vector1, vector2):
    if vector1 is None or vector2 is None:
        return None
    else:
        dot = np.dot(vector1,vector2)
        denominator = get_vector_magnitude(vector1) * get_vector_magnitude(
            vector2
        )
        if denominator == 0:
            return None
        else:
            cos_theta = dot / denominator
            cos_theta = np.clip(cos_theta, -1, 1)
            theta_vector_rad = np.arccos(cos_theta)
            theta_degrees = np.degrees(theta_vector_rad)

    return theta_degrees


def get_steepest_descent(unit_gradient):
    if unit_gradient is None:
        return None
    else:
        steepest_descent = -(unit_gradient)

    return steepest_descent


def tangent_plane(X, Y, a, b, f_value, fx_value, fy_value):
    Z_tangent = f_value + fx_value * (X-a) + fy_value * (Y-b)

    return Z_tangent


def calculate_error(actual_value, approximation):
    error = abs(actual_value - approximation)
    if actual_value == 0:
        return error, None
    else:
        percent_error = (error / abs(actual_value)) * 100

    return error, percent_error


def process_critical_points(critical_points, x_sym, y_sym):
    if isinstance(critical_points, dict):
        if x_sym in critical_points and y_sym in critical_points:
            critical_points = [(critical_points[x_sym], critical_points[y_sym])]
        else:
            print("There is a continuous set of critical points.")
            critical_points = []

    elif not critical_points:
        print("No critical points found.")
    
    return critical_points


def create_hessian_matrix(fxx_sym, fyy_sym, fxy_sym):
    hessian_matrix = sp.Matrix([[fxx_sym, fxy_sym], [fxy_sym, fyy_sym]])
    return hessian_matrix


def displacement_vector(x, y, approx_x, approx_y):
    h = np.array([approx_x - x, approx_y - y], dtype=float)
    return h


def quadratic_term(h, H_value):
    H_value = np.array(H_value, dtype=float)
    quadratic_term_value = 0.5 * (h @ H_value @ h)
    return quadratic_term_value


def second_order_taylor(f_value, gradient_vector, h, quadratic_term_value):
    linear_term = np.dot(gradient_vector, h)
    taylor_approximation = f_value + linear_term + quadratic_term_value
    return taylor_approximation


def calculate_error_reduction(error, taylor_error):
       error_reduction = error - taylor_error
       if error == 0:
           percent_reduction = None
           return error_reduction, None
       else:
           percent_reduction = (error_reduction / error) * 100
       return error_reduction, percent_reduction


def calculate_gradient(fx_value, fy_value):
    gradient_vector = np.array([fx_value, fy_value], dtype=float)

    return gradient_vector


def get_vector_magnitude(vector):
    magnitude = np.linalg.norm(vector)

    return magnitude


def create_numerical_function(x_sym, y_sym, f_sym):
    f_numeric = sp.lambdify((x_sym, y_sym), f_sym, "numpy")
    return f_numeric
