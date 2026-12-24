"""Analytic synthetic fields used by the tests and by File > New Synthetic Grid.

Coordinates: easting x, northing y (metres unless stated), z positive down.
"""
from __future__ import annotations

import numpy as np

from .grid import Grid

G_SI = 6.674e-11
MU0_4PI = 1e-7


def _xy(n, spacing):
    c = (n - 1) * spacing / 2.0
    x = np.arange(n) * spacing - c
    return np.meshgrid(x, x)


def sphere_gravity(x, y, xc, yc, depth, radius, density_gcc, height=0.0):
    """gz (mGal, positive down) of a buried sphere; lengths in metres."""
    mass = 4.0 / 3.0 * np.pi * radius ** 3 * density_gcc * 1000.0
    dz = depth + height
    r3 = ((x - xc) ** 2 + (y - yc) ** 2 + dz ** 2) ** 1.5
    return G_SI * mass * dz / r3 * 1e5


def sphere_gz_derivative(x, y, xc, yc, depth, radius, density_gcc, height=0.0):
    """d(gz)/dz with z positive down (mGal per metre) at the observation point."""
    mass = 4.0 / 3.0 * np.pi * radius ** 3 * density_gcc * 1000.0
    dz = depth + height
    r2 = (x - xc) ** 2 + (y - yc) ** 2 + dz ** 2
    # gz = G M dz / r^3 with dz = zs - zo; d/dzo = -d/d(dz)
    d = -(1.0 / r2 ** 1.5 - 3.0 * dz ** 2 / r2 ** 2.5)
    return G_SI * mass * d * 1e5


def dipole_field(x, y, xc, yc, depth, moment, m_inc, m_dec, height=0.0):
    """Magnetic field (bn, be, bz) in nT of a dipole (moment in A m^2); z down."""
    mi, md = np.radians(m_inc), np.radians(m_dec)
    m = moment * np.array([np.cos(mi) * np.cos(md), np.cos(mi) * np.sin(md), np.sin(mi)])
    rn = y - yc
    re = x - xc
    rz = np.full_like(rn, -(depth + height))   # observation above the source
    r = np.sqrt(rn ** 2 + re ** 2 + rz ** 2)
    mr = m[0] * rn + m[1] * re + m[2] * rz
    fac = MU0_4PI * 1e9
    bn = fac * (3 * mr * rn / r ** 5 - m[0] / r ** 3)
    be = fac * (3 * mr * re / r ** 5 - m[1] / r ** 3)
    bz = fac * (3 * mr * rz / r ** 5 - m[2] / r ** 3)
    return bn, be, bz


def total_field_anomaly(bn, be, bz, f_inc, f_dec):
    fi, fd = np.radians(f_inc), np.radians(f_dec)
    return bn * np.cos(fi) * np.cos(fd) + be * np.cos(fi) * np.sin(fd) + bz * np.sin(fi)


def sphere_tmi(x, y, xc, yc, depth, radius, magnetization, f_inc, f_dec, m_inc=None, m_dec=None, height=0.0):
    """Total-field anomaly (nT) of a uniformly magnetised sphere (magnetisation in A/m)."""
    m_inc = f_inc if m_inc is None else m_inc
    m_dec = f_dec if m_dec is None else m_dec
    moment = magnetization * 4.0 / 3.0 * np.pi * radius ** 3
    bn, be, bz = dipole_field(x, y, xc, yc, depth, moment, m_inc, m_dec, height)
    return total_field_anomaly(bn, be, bz, f_inc, f_dec)


def demo_gravity_grid(n=101, spacing=100.0) -> Grid:
    """Two spheres plus a regional gradient (a friendly test grid for the GUI)."""
    X, Y = _xy(n, spacing)
    z = (sphere_gravity(X, Y, -1200, 800, 1500, 600, 0.4) +
         sphere_gravity(X, Y, 1800, -1500, 900, 350, -0.3) +
         0.0004 * X + 0.0002 * Y + 5.0)
    c = (n - 1) * spacing / 2
    return Grid(z, -c, c, -c, c, name="demo_gravity.grd", units="mGal")


def demo_magnetic_grid(n=101, spacing=100.0, inc=55.0, dec=5.0) -> Grid:
    X, Y = _xy(n, spacing)
    z = (sphere_tmi(X, Y, -1000, 900, 1200, 500, 2.0, inc, dec) +
         sphere_tmi(X, Y, 1500, -1200, 800, 300, 3.0, inc, dec))
    c = (n - 1) * spacing / 2
    return Grid(z, -c, c, -c, c, name="demo_magnetic.grd", units="nT")
