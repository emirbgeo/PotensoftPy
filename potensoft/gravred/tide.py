"""Solid earth tide correction after Longman (1959), vectorised.

Longman, I. M., 1959. Formulas for computing the tidal accelerations due to the
moon and the sun. Journal of Geophysical Research 64(12), 2351 to 2355.
https://doi.org/10.1029/JZ064i012p02351

The constants and the sequence of the astronomical arguments follow the paper;
the gravimetric factor 1 + h2 - 1.5 k2 (h2 = 0.612, k2 = 0.303) amplifies the
rigid earth tide to the elastic earth value, as in the Scintrex CG-5 firmware.
:func:`tide_correction` returns the value to ADD to a gravity reading, the same
sign convention as the TIDE column of a CG-5 data dump.
"""
from __future__ import annotations

import numpy as np

_EPOCH = np.datetime64("1899-12-31T12:00:00")     # Longman's origin: Greenwich noon, 31 Dec 1899

_G = 6.670e-8          # cgs, as in Longman (1959)
_M_MOON = 7.3537e25    # g
_M_SUN = 1.993e33      # g
_E_MOON = 0.05490      # eccentricity of the moon's orbit
_M_RATIO = 0.074804    # mean motion of the sun / mean motion of the moon
_C_MOON = 3.84402e10   # cm, mean earth moon distance
_C_SUN = 1.495e13      # cm, mean earth sun distance
_A_EARTH = 6.378270e8  # cm, equatorial radius
_I_MOON = 0.08979719   # rad, inclination of the lunar orbit to the ecliptic
_OMEGA = np.radians(23.452)   # obliquity of the ecliptic
_H2, _K2 = 0.612, 0.303


def _as_utc(times) -> np.ndarray:
    t = np.asarray(times)
    if np.issubdtype(t.dtype, np.datetime64):
        return t.astype("datetime64[ms]")
    return np.array([np.datetime64(x, "ms") for x in np.atleast_1d(t)])


def tidal_acceleration(times_utc, lat_deg, lon_deg, height_m=0.0):
    """Upward tidal acceleration (mGal), lunar + solar, elastic earth.

    ``times_utc``: numpy datetime64 (UTC) or ISO strings; ``lat_deg``, ``lon_deg``
    (east positive) and ``height_m`` broadcast against the times.
    """
    t = _as_utc(times_utc)
    days = (t - _EPOCH).astype("timedelta64[ms]").astype(float) / 86400000.0
    T = days / 36525.0                                      # Julian centuries
    hours = ((t - t.astype("datetime64[D]")).astype("timedelta64[ms]").astype(float) / 3600000.0)
    lam = np.radians(np.asarray(lat_deg, float))
    L = -np.asarray(lon_deg, float)                          # Longman counts west longitude positive
    H = np.asarray(height_m, float) * 100.0                  # cm

    T2, T3 = T * T, T * T * T
    s = 4.72000889397 + 8399.70927456 * T + 3.45575191895e-05 * T2 + 3.49065850399e-08 * T3
    p = 5.83515162814 + 71.0180412089 * T + 1.80108282532e-04 * T2 + 1.74532925199e-07 * T3
    h = 4.88162798259 + 628.331950894 * T + 5.23598775598e-06 * T2
    N = 4.52360161181 - 33.757146295 * T + 3.6264063347e-05 * T2 + 3.39369576777e-08 * T3
    I = np.arccos(np.cos(_OMEGA) * np.cos(_I_MOON) - np.sin(_OMEGA) * np.sin(_I_MOON) * np.cos(N))
    nu = np.arcsin(np.sin(_I_MOON) * np.sin(N) / np.sin(I))
    tt = np.radians(15.0 * (hours - 12.0) - L)              # hour angle of the mean sun
    chi = tt + h - nu
    cos_a = np.cos(N) * np.cos(nu) + np.sin(N) * np.sin(nu) * np.cos(_OMEGA)
    sin_a = np.sin(_OMEGA) * np.sin(N) / np.sin(I)
    alpha = 2.0 * np.arctan(sin_a / (1.0 + cos_a))
    xi = N - alpha
    sigma = s - xi
    e, m = _E_MOON, _M_RATIO
    l = (sigma + 2 * e * np.sin(s - p) + 1.25 * e * e * np.sin(2 * (s - p))
         + 3.75 * m * e * np.sin(s - 2 * h + p) + 1.375 * m * m * np.sin(2 * (s - h)))
    p1 = 4.90822941839 + 0.0300025492114 * T + 7.85398163397e-06 * T2 + 5.3329504922e-08 * T3
    e1 = 0.01675104 - 0.00004180 * T - 0.000000126 * T2
    chi1 = tt + h
    l1 = h + 2 * e1 * np.sin(h - p1)
    cos_th = (np.sin(lam) * np.sin(I) * np.sin(l)
              + np.cos(lam) * (np.cos(0.5 * I) ** 2 * np.cos(l - chi) + np.sin(0.5 * I) ** 2 * np.cos(l + chi)))
    cos_ph = (np.sin(lam) * np.sin(_OMEGA) * np.sin(l1)
              + np.cos(lam) * (np.cos(0.5 * _OMEGA) ** 2 * np.cos(l1 - chi1)
                               + np.sin(0.5 * _OMEGA) ** 2 * np.cos(l1 + chi1)))
    C = np.sqrt(1.0 / (1.0 + 0.006738 * np.sin(lam) ** 2))
    r = C * _A_EARTH + H
    ap = 1.0 / (_C_MOON * (1 - e * e))
    ap1 = 1.0 / (_C_SUN * (1 - e1 * e1))
    d = 1.0 / (1.0 / _C_MOON + ap * e * np.cos(s - p) + ap * e * e * np.cos(2 * (s - p))
               + 1.875 * ap * m * e * np.cos(s - 2 * h + p) + ap * m * m * np.cos(2 * (s - h)))
    D = 1.0 / (1.0 / _C_SUN + ap1 * e1 * np.cos(h - p1))
    gm = (_G * _M_MOON * r / d ** 3 * (3 * cos_th ** 2 - 1)
          + 1.5 * _G * _M_MOON * r * r / d ** 4 * (5 * cos_th ** 3 - 3 * cos_th))
    gs = _G * _M_SUN * r / D ** 3 * (3 * cos_ph ** 2 - 1)
    return (gm + gs) * 1e3 * (1.0 + _H2 - 1.5 * _K2)        # gal -> mGal


def tide_correction(times_utc, lat_deg, lon_deg, height_m=0.0):
    """Correction (mGal) to add to readings; equals the upward tidal acceleration."""
    return tidal_acceleration(times_utc, lat_deg, lon_deg, height_m)
