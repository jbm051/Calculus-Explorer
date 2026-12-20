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
