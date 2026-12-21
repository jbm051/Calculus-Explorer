import sympy as sp
import numpy as np
from differentiation import (
    create_numerical_function
)

def calculate_divergence(p_sym, q_sym, x_sym, y_sym):
    dp_dx = sp.diff(p_sym, x_sym)
    dq_dy = sp.diff(q_sym, y_sym)
    
    return dp_dx + dq_dy


def calculate_curl(p_sym, q_sym, x_sym, y_sym):
    dq_dx = sp.diff(q_sym, x_sym)
    dp_dy = sp.diff(p_sym, y_sym)

    return dq_dx - dp_dy


def evaluate_vector_field(p_sym, q_sym, x_sym, y_sym, x_value, y_value):
    points = {x_sym: x_value, y_sym: y_value}
    p_value = p_sym.subs(points)
    q_value = q_sym.subs(points)
    
    return p_value, q_value


def evaluate_vector_field_grid(p_sym, q_sym, x_sym, y_sym, X, Y):
    p = create_numerical_function(x_sym, y_sym, p_sym)
    q = create_numerical_function(x_sym, y_sym, q_sym)

    U = np.broadcast_to(p(X, Y), X.shape)
    V = np.broadcast_to(q(X, Y), X.shape)
    return U, V


def build_line_integrand(p_sym, q_sym, x_sym, y_sym, x_path, y_path, t_sym):
    p_on_path, q_on_path = evaluate_vector_field(
    p_sym, q_sym, x_sym, y_sym, x_path, y_path
    )
    
    x_path_velo = sp.diff(x_path, t_sym)
    y_path_velo = sp.diff(y_path, t_sym)

    return p_on_path * x_path_velo + q_on_path * y_path_velo


def calculate_line_integral(integrand, t_sym, t_start, t_end):
    line_integral = sp.integrate(integrand, (t_sym, t_start, t_end))

    return line_integral


def integrate_vector_field_along_path(
    p_sym, q_sym, x_sym, y_sym, x_path, y_path, t_sym, t_start, t_end
):
    integrand = build_line_integrand(p_sym, q_sym, x_sym, y_sym, x_path, y_path, t_sym)
    line_integral_vector_field = calculate_line_integral(integrand, t_sym, t_start, t_end)

    return line_integral_vector_field