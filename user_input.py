import numpy as np
import sympy as sp


def get_float(prompt):
    while True:
        try:
            value = float(input(prompt))
            return value
        except ValueError:
            print("Invalid input. Please enter a valid number.")


def get_integer(prompt):
    while True:
        try:
            value = int(input(prompt))
            return value
        except ValueError:
            print("Invalid input. Please enter a valid integer.")


def get_user_input():
    x = get_float("Enter a value for x: ")
    y = get_float("Enter a value for y: ")

    return x, y


def get_direction_vector():
    x_component = get_float("Enter a value for x component of directional vector: ")
    y_component = get_float("Enter a value for y component of directional vector: ")

    direction_vector = np.array([x_component, y_component], dtype=float)

    return direction_vector


def get_approximation_point():
    aprox_x = get_float("Enter a value for x: ")
    aprox_y = get_float("Enter a value for y: ")

    return aprox_x, aprox_y


def get_graph_domain():
    minimum_coordinate = get_float("Enter the minimum coordinate for the graph: ")
    maximum_coordinate = get_float("Enter the maximum coordinate for the graph: ")
    resolution = get_integer("Enter the resolution for the graph (number of points): ")
    while minimum_coordinate >= maximum_coordinate:
        print("Minimum coordinate must be less than maximum coordinate. Please try again.")
        minimum_coordinate = get_float("Enter the minimum coordinate for the graph: ")
        maximum_coordinate = get_float("Enter the maximum coordinate for the graph: ")
    while resolution < 10 or resolution > 1000:
        print("Resolution must be between 10 and 1000. Please try again.")
        resolution = get_integer("Enter the resolution for the graph (number of points): ")


    return minimum_coordinate, maximum_coordinate, resolution


def get_integral_bounds():
    x_lower = get_float("Enter the lower bound for x: ")
    x_upper = get_float("Enter the upper bound for x: ")
    y_lower = get_float("Enter the lower bound for y: ")
    y_upper = get_float("Enter the upper bound for y: ")

    while x_lower >= x_upper:
        print("Lower bound for x must be less than upper bound for x. Please try again.")
        x_lower = get_float("Enter the lower bound for x: ")
        x_upper = get_float("Enter the upper bound for x: ")

    while y_lower >= y_upper:
        print("Lower bound for y must be less than upper bound for y. Please try again.")
        y_lower = get_float("Enter the lower bound for y: ")
        y_upper = get_float("Enter the upper bound for y: ")

    return x_lower, x_upper, y_lower, y_upper


def get_function_input():
    expression = input("Enter a function of x and y (e.g., x**2 + y**2): ")
    while True:
        try:
            x, y = sp.symbols("x y", real=True)
            f_sym = sp.sympify(expression, locals={"x": x, "y": y})
            return x, y, f_sym
        except (sp.SympifyError, TypeError):
            print("Invalid function. Please enter a valid function of x and y.")
            expression = input("Enter a function of x and y (e.g., x**2 + y**2): ")


def get_learning_rate():
    learning_rate = get_float("Enter the learning rate for gradient descent (e.g., 0.1): ")
    while learning_rate <= 0:
        print("Learning rate must be positive. Please try again.")
        learning_rate = get_float("Enter the learning rate for gradient descent (e.g., 0.1): ")
    
    return learning_rate


def get_iteration_limit():
    iteration_limit = get_integer("Enter the maximum number of iterations for gradient descent (e.g., 100): ")
    while iteration_limit <= 0 or iteration_limit > 10000:
        print("Iteration limit must be positive and not exceed 10000. Please try again.")
        iteration_limit = get_integer("Enter the maximum number of iterations for gradient descent (e.g., 100): ")
    
    return iteration_limit


def get_tolerance():
    tolerance = get_float("Enter the tolerance for gradient descent (e.g., 1e-6): ")
    while tolerance <= 0:
        print("Tolerance must be positive. Please try again.")
        tolerance = get_float("Enter the tolerance for gradient descent (e.g., 1e-6): ")
    
    return tolerance


def get_optimization_mode():
    mode = input("Enter 'max' for maximization or 'min' for minimization: ").strip().lower()
    while mode not in ['max', 'min']:
        print("Invalid input. Please enter 'max' or 'min'.")
        mode = input("Enter 'max' for maximization or 'min' for minimization: ").strip().lower()
    
    return mode == 'max'


def get_constraint_input(x_sym, y_sym):
    prompt = "Enter the left side of g(x, y) = 0 (e.g., x**2 + y**2 - 1): "
    while True:
        constraint_expression = input(prompt)
        try:
            g_sym = sp.sympify(constraint_expression, locals={"x": x_sym, "y": y_sym})
            return g_sym
        except (sp.SympifyError, TypeError):
            print("Invalid constraint function. Please enter a valid function of x and y.")


def ask_run_constraint():
    prompt = "Run constrained optimization? (y/n): "
    answer = input(prompt).strip().lower()

    while answer not in ("y", "n"):
        print("Invalid input. Please enter 'y' or 'n'.")
        answer = input(prompt).strip().lower()

    return answer == "y"


def ask_risk_free_rate():
    risk_free_rate = get_float("Enter a risk-free rate (eg. 0.02): ")
    while risk_free_rate <= 0:
        print("Risk-free rate must be positive. Please enter a valid risk-free rate.")
        risk_free_rate = get_float("Enter a risk-free rate (eg. 0.02): ")

    return risk_free_rate