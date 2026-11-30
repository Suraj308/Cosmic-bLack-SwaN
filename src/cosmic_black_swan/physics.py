"""Forward physical signal models for the simulation and inference stages."""

from __future__ import annotations

import numpy as np

SOLAR_RADIUS_CM = 6.957e10
SPEED_OF_LIGHT_KM_S = 299_792.458


def binary_eclipse_model(
    time_days,
    period_days,
    phase,
    depth_primary,
    depth_ratio,
    duration_fraction,
    ellipsoidal_amplitude=0.0,
    reflection_amplitude=0.0,
):
    """Simple differentiable-compatible trapezoidal eclipsing-binary light curve."""
    t = np.asarray(time_days, dtype=float)
    orbital_phase = np.mod((t / period_days) - phase + 0.5, 1.0) - 0.5
    secondary_phase = np.mod(orbital_phase - 0.5 + 0.5, 1.0) - 0.5
    half_width = max(float(duration_fraction) / 2.0, 1e-6)
    ingress = max(half_width * 0.18, 1e-6)
    primary = np.clip((half_width + ingress - np.abs(orbital_phase)) / (2.0 * ingress), 0.0, 1.0)
    secondary = np.clip((half_width + ingress - np.abs(secondary_phase)) / (2.0 * ingress), 0.0, 1.0)
    modulation = float(ellipsoidal_amplitude) * np.cos(4.0 * np.pi * orbital_phase)
    modulation += float(reflection_amplitude) * np.cos(2.0 * np.pi * orbital_phase)
    return 1.0 - float(depth_primary) * primary - float(depth_primary) * float(depth_ratio) * secondary + modulation


def white_dwarf_radius_solar(mass_solar):
    """Nauenberg zero-temperature CO white-dwarf mass-radius approximation (R_sun)."""
    mass = np.asarray(mass_solar, dtype=float)
    m_ch = 1.44
    term = (m_ch / mass) ** (2.0 / 3.0) - (mass / m_ch) ** (2.0 / 3.0)
    return 0.0112 * np.sqrt(np.maximum(term, 0.0))


def zeeman_shift_angstrom(wavelength_angstrom, magnetic_field_gauss, lande_g=1.0):
    """Linear Zeeman sigma-component displacement in the weak-field regime."""
    wavelength = np.asarray(wavelength_angstrom, dtype=float)
    return 4.67e-13 * float(lande_g) * wavelength**2 * float(magnetic_field_gauss)


def zeeman_triplet_spectrum(
    wavelength_angstrom,
    line_center_angstrom=6562.8,
    magnetic_field_gauss=0.0,
    lande_g=1.0,
    radial_velocity_km_s=0.0,
    line_depth=0.5,
    line_sigma_angstrom=0.7,
):
    """Toy unpolarized pi + sigma Zeeman absorption triplet for stress tests."""
    wave = np.asarray(wavelength_angstrom, dtype=float)
    shifted_center = float(line_center_angstrom) * (1.0 + float(radial_velocity_km_s) / SPEED_OF_LIGHT_KM_S)
    delta = zeeman_shift_angstrom(shifted_center, magnetic_field_gauss, lande_g)
    sigma = max(float(line_sigma_angstrom), 1e-6)
    pi = np.exp(-0.5 * ((wave - shifted_center) / sigma) ** 2)
    blue = np.exp(-0.5 * ((wave - (shifted_center - delta)) / sigma) ** 2)
    red = np.exp(-0.5 * ((wave - (shifted_center + delta)) / sigma) ** 2)
    profile = (pi + blue + red) / 3.0
    return 1.0 - float(line_depth) * profile

