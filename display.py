def display_results(x, y, f_value, fx_value, fy_value, gradient_vector, gradient_magnitude, unit_gradient):
    print("\nFunction Evaluation")
    print(f"f({x}, {y}) = {float(f_value):.4f}")
    print(f"fx = {float(fx_value):.4f}")
    print(f"fy = {float(fy_value):.4f}")
    print(f"Gradient vector: {gradient_vector}")
    print(f"Gradient magnitude: {float(gradient_magnitude):.4f}")
    if unit_gradient is None:
        print ("Unit gradient: Undefined (zero gradient)")
    else:
        print(f"Unit gradient: {unit_gradient}")


def display_directional_results(direction_vector, unit_direction_vector, directional_derivative, theta_vector):
    if directional_derivative is None:
        print ("Directional Derivative does not exist")
    else:
        print("\nDirectional Derivative")
        print(f"Direction Vector: {direction_vector}")
        print(f"Unit Direction Vector: {unit_direction_vector}")
        print(f"Directional Derivative: {float(directional_derivative):.4f}")
    if theta_vector is None:
        print("Angle between vectors DNE")
    else:
        print(f"Angle between Gradient Vector and Direction Vector: {float(theta_vector):.2f}°")


def display_approximation_results(
    actual_value, linear_approximation, taylor_approximation,
    error, taylor_error, percent_error, taylor_percent_error,
    error_reduction, percent_reduction,
):
    print("\nLinear Approximation")
    print(f"Linear Approximation: {linear_approximation:.6f}")
    print(f"Actual Value: {actual_value:.6f}")
    print(f"Error: {error:.6f}")
    if percent_error is None:
        print("Percent Error: Undefined (actual value is zero)")
    else:
        print(f"Percent Error: {percent_error:.2f}%")

    print("\nTaylor Approximation")
    print(f"Taylor Approximation: {taylor_approximation:.6f}")
    print(f"Actual Value: {actual_value:.6f}")
    print(f"Error: {taylor_error:.6f}")
    if taylor_percent_error is None:
        print("Percent Error: Undefined (actual value is zero)")
    else:
        print(f"Percent Error: {taylor_percent_error:.2f}%")

    print("\nApproximation Comparison")
    print(f"Absolute Error Reduction: {error_reduction:.6f}")
    if percent_reduction is None:
        print("Percentage Error Reduction: Undefined (linear error is zero)")
    else:
        print(f"Percentage Error Reduction: {percent_reduction:.2f}%")
