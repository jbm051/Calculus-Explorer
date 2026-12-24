import sympy as sp


#integration
def calculate_double_integral(f_sym, x_sym, y_sym, x_lower, x_upper, y_lower, y_upper):
    double_integral = sp.integrate(f_sym, (y_sym, y_lower, y_upper), (x_sym, x_lower, x_upper))
    return double_integral


def calculate_average_value(double_integral, x_lower, x_upper,
                            y_lower, y_upper):
    if x_upper <= x_lower or y_upper <= y_lower:
        raise ValueError(
            "Upper bounds must be greater than lower bounds for both x and y."
        )

    area = (x_upper - x_lower) * (y_upper - y_lower)
    average_value = double_integral / area
    return average_value


def calculate_triple_integral(
    f_sym, x_sym, y_sym, z_sym, x_lower, x_upper, y_lower, y_upper, z_lower, z_upper
):
    triple_integral = sp.integrate(
        f_sym,
        (z_sym, z_lower, z_upper),
        (y_sym, y_lower, y_upper),
        (x_sym, x_lower, x_upper),
    )
    return triple_integral


def calculate_average_value_3d(
    triple_integral, x_lower, x_upper, y_lower, y_upper, z_lower, z_upper
):
    if x_upper <= x_lower or y_upper <= y_lower or z_upper <= z_lower:
        raise ValueError("Upper bounds must be greater than lower bounds for x, y, and z.")
    volume = (x_upper - x_lower) * (y_upper - y_lower) * (z_upper - z_lower)
    return triple_integral / volume
