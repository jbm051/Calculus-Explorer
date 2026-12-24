import sympy as sp
import numpy as np
from differentiation import (
    create_numerical_function,
    create_numerical_function_3d,
)
from integration import (
    calculate_triple_integral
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


def calculate_divergence_3d(p_sym, q_sym, r_sym, x_sym, y_sym, z_sym):
    dp_dx = sp.diff(p_sym, x_sym)
    dq_dy = sp.diff(q_sym, y_sym)
    dr_dz = sp.diff(r_sym, z_sym)
    return dp_dx + dq_dy + dr_dz


def calculate_curl_3d(p_sym, q_sym, r_sym, x_sym, y_sym, z_sym):
    curl_x = sp.diff(r_sym, y_sym) - sp.diff(q_sym, z_sym)
    curl_y = sp.diff(p_sym, z_sym) - sp.diff(r_sym, x_sym)
    curl_z = sp.diff(q_sym, x_sym) - sp.diff(p_sym, y_sym)
    return curl_x, curl_y, curl_z


def evaluate_vector_field_3d(
    p_sym, q_sym, r_sym, x_sym, y_sym, z_sym, x_value, y_value, z_value
):
    point = {x_sym: x_value, y_sym: y_value, z_sym: z_value}
    p_value = sp.sympify(p_sym).subs(point, simultaneous=True)
    q_value = sp.sympify(q_sym).subs(point, simultaneous=True)
    r_value = sp.sympify(r_sym).subs(point, simultaneous=True)
    return p_value, q_value, r_value


def evaluate_vector_field_grid_3d(p_sym, q_sym, r_sym, x_sym, y_sym, z_sym, X, Y, Z):
    p = create_numerical_function_3d(x_sym, y_sym, z_sym, p_sym)
    q = create_numerical_function_3d(x_sym, y_sym, z_sym, q_sym)
    r = create_numerical_function_3d(x_sym, y_sym, z_sym, r_sym)
    shape = np.broadcast(X, Y, Z).shape
    U = np.broadcast_to(p(X, Y, Z), shape)
    V = np.broadcast_to(q(X, Y, Z), shape)
    W = np.broadcast_to(r(X, Y, Z), shape)
    return U, V, W


def build_line_integrand_3d(
    p_sym, q_sym, r_sym, x_sym, y_sym, z_sym, x_path, y_path, z_path, t_sym
):
    p_on_path, q_on_path, r_on_path = evaluate_vector_field_3d(
        p_sym, q_sym, r_sym, x_sym, y_sym, z_sym, x_path, y_path, z_path
    )
    x_velocity = sp.diff(x_path, t_sym)
    y_velocity = sp.diff(y_path, t_sym)
    z_velocity = sp.diff(z_path, t_sym)
    return p_on_path * x_velocity + q_on_path * y_velocity + r_on_path * z_velocity


def integrate_vector_field_along_path_3d(
    p_sym, q_sym, r_sym, x_sym, y_sym, z_sym, x_path, y_path, z_path,
    t_sym, t_start, t_end
):
    integrand = build_line_integrand_3d(
        p_sym, q_sym, r_sym, x_sym, y_sym, z_sym, x_path, y_path, z_path, t_sym
    )
    return calculate_line_integral(integrand, t_sym, t_start, t_end)


def calculate_box_flux_from_divergence(
    p_sym, q_sym, r_sym, x_sym, y_sym, z_sym,
    x_lower, x_upper, y_lower, y_upper, z_lower, z_upper,
):
    divergence = calculate_divergence_3d(
        p_sym, q_sym, r_sym, x_sym, y_sym, z_sym
    )
    return calculate_triple_integral(
        divergence, x_sym, y_sym, z_sym,
        x_lower, x_upper, y_lower, y_upper, z_lower, z_upper,
    )


def calculate_face_flux(component, fixed_symbol, fixed_value, first_limits, second_limits, outward_sign):
    """Integrate the signed normal component on one axis-aligned face."""
    component_on_face = sp.sympify(component).subs(fixed_symbol, fixed_value)
    return sp.integrate(outward_sign * component_on_face, second_limits, first_limits)


def calculate_box_face_fluxes(
    p_sym, q_sym, r_sym, x_sym, y_sym, z_sym,
    x_lower, x_upper, y_lower, y_upper, z_lower, z_upper,
):
    """Return the outward flux on each of the six faces."""
    x_limits = (x_sym, x_lower, x_upper)
    y_limits = (y_sym, y_lower, y_upper)
    z_limits = (z_sym, z_lower, z_upper)
    return {
        "x_lower": calculate_face_flux(p_sym, x_sym, x_lower, y_limits, z_limits, -1),
        "x_upper": calculate_face_flux(p_sym, x_sym, x_upper, y_limits, z_limits, 1),
        "y_lower": calculate_face_flux(q_sym, y_sym, y_lower, x_limits, z_limits, -1),
        "y_upper": calculate_face_flux(q_sym, y_sym, y_upper, x_limits, z_limits, 1),
        "z_lower": calculate_face_flux(r_sym, z_sym, z_lower, x_limits, y_limits, -1),
        "z_upper": calculate_face_flux(r_sym, z_sym, z_upper, x_limits, y_limits, 1),
    }


def calculate_box_flux_from_faces(
    p_sym, q_sym, r_sym, x_sym, y_sym, z_sym,
    x_lower, x_upper, y_lower, y_upper, z_lower, z_upper,
):
    face_fluxes = calculate_box_face_fluxes(
        p_sym, q_sym, r_sym, x_sym, y_sym, z_sym,
        x_lower, x_upper, y_lower, y_upper, z_lower, z_upper,
    )
    return sum(face_fluxes.values())


def calculate_upper_x_face_flux(
    p_sym, x_sym, y_sym, z_sym, x_upper,
    y_lower, y_upper, z_lower, z_upper,
):
    return calculate_face_flux(
        p_sym, x_sym, x_upper, (y_sym, y_lower, y_upper),
        (z_sym, z_lower, z_upper), 1,
    )


def compare_box_flux_methods(
    p_sym, q_sym, r_sym, x_sym, y_sym, z_sym,
    x_lower, x_upper, y_lower, y_upper, z_lower, z_upper,
):
    arguments = (
        p_sym, q_sym, r_sym, x_sym, y_sym, z_sym,
        x_lower, x_upper, y_lower, y_upper, z_lower, z_upper,
    )
    face_fluxes = calculate_box_face_fluxes(*arguments)
    face_total = sum(face_fluxes.values())
    divergence_total = calculate_box_flux_from_divergence(*arguments)
    difference = sp.simplify(face_total - divergence_total)
    return face_fluxes, face_total, divergence_total, difference


def calculate_surface_normal(x_surface, y_surface, z_surface, u_sym, v_sym):
    """Return the oriented area vector r_u cross r_v."""
    surface = sp.Matrix([x_surface, y_surface, z_surface])
    tangent_u = surface.diff(u_sym)
    tangent_v = surface.diff(v_sym)
    return tangent_u.cross(tangent_v)


def build_surface_flux_integrand(
    p_sym, q_sym, r_sym, x_sym, y_sym, z_sym,
    x_surface, y_surface, z_surface, u_sym, v_sym,
):
    field_on_surface = evaluate_vector_field_3d(
        p_sym, q_sym, r_sym, x_sym, y_sym, z_sym,
        x_surface, y_surface, z_surface,
    )
    normal = calculate_surface_normal(x_surface, y_surface, z_surface, u_sym, v_sym)
    return sp.simplify(sp.Matrix(field_on_surface).dot(normal))


def calculate_surface_flux(
    p_sym, q_sym, r_sym, x_sym, y_sym, z_sym,
    x_surface, y_surface, z_surface, u_sym, v_sym,
    u_lower, u_upper, v_lower, v_upper,
):
    """Integrate flux with the orientation given by the parameter order."""
    integrand = build_surface_flux_integrand(
        p_sym, q_sym, r_sym, x_sym, y_sym, z_sym,
        x_surface, y_surface, z_surface, u_sym, v_sym,
    )
    return sp.integrate(integrand, (v_sym, v_lower, v_upper), (u_sym, u_lower, u_upper))


def calculate_surface_area(
    x_surface, y_surface, z_surface, u_sym, v_sym,
    u_lower, u_upper, v_lower, v_upper,
):
    """Calculate area from the length of the oriented surface normal."""
    if u_upper < u_lower or v_upper < v_lower:
        raise ValueError("Surface area bounds must be in increasing order.")
    normal = calculate_surface_normal(x_surface, y_surface, z_surface, u_sym, v_sym)
    area_integrand = sp.simplify(normal.norm())
    return sp.integrate(area_integrand, (v_sym, v_lower, v_upper), (u_sym, u_lower, u_upper))
