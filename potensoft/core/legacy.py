"""Faithful ports of selected MATLAB routines, kept only to document and test the
differences between Potensoft 1.0 and PotensoftPy (see docs/BUG_REPORT.md).

Nothing in the application uses these functions for processing.
Array conventions follow the MATLAB code exactly.
"""
import numpy as np

def nextpow2(n):
    return int(2 ** np.ceil(np.log2(n)))


def _grad_cols(a):  # MATLAB gradient(), first output (along dimension 2)
    g = np.empty_like(a, dtype=float)
    g[:, 0] = a[:, 1] - a[:, 0]
    g[:, -1] = a[:, -1] - a[:, -2]
    if a.shape[1] > 2:
        g[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / 2
    return g


def _cubic_basis(x2):
    x1 = 0.0
    X = np.array([[1, 1, 0, 0], [x1, x2, 1, 1],
                  [x1**2, x2**2, 2*x1, 2*x2], [x1**3, x2**3, 3*x1**2, 3*x2**2]])
    return np.linalg.inv(X)  # c = y / X  in MATLAB  ==  y @ inv(X)


def taper2d(g, npts, nr, nc, rdiff, cdiff):
    """Port of taper2d.m: periodic cubic edge merge into an npts x npts grid."""
    gt = np.zeros((npts, npts))
    gt[rdiff:rdiff+nr, cdiff:cdiff+nc] = g
    gpx1 = _grad_cols(g[:, 0:3]); gpx2 = _grad_cols(g[:, nc-3:nc])
    Xi = _cubic_basis(2*cdiff + 1.0)
    for I in range(1, nr+1):
        c = np.array([g[I-1, nc-1], g[I-1, 0], gpx2[I-1, 2], gpx1[I-1, 0]]) @ Xi
        for J in range(1, cdiff+1):
            t = J + cdiff
            gt[I+rdiff-1, J-1] = c[0] + t*c[1] + c[2]*t**2 + c[3]*t**3
            gt[I+rdiff-1, J+nc+cdiff-1] = c[0] + J*c[1] + c[2]*J**2 + c[3]*J**3
    gpy1 = _grad_cols(g[0:3, :].T).T; gpy2 = _grad_cols(g[nr-3:nr, :].T).T
    Xi = _cubic_basis(2*rdiff + 1.0)
    for J in range(1, nc+1):
        c = np.array([g[nr-1, J-1], g[0, J-1], gpy2[2, J-1], gpy1[0, J-1]]) @ Xi
        for I in range(1, rdiff+1):
            t = I + rdiff
            gt[I-1, J+cdiff-1] = c[0] + t*c[1] + c[2]*t**2 + c[3]*t**3
            gt[I+rdiff+nr-1, J+cdiff-1] = c[0] + I*c[1] + c[2]*I**2 + c[3]*I**3
    for I in range(rdiff+nr+1, npts+1):
        for J in range(cdiff+nc+1, npts+1):
            gt[I-1, J-1] = gt[I-1, nc+cdiff-1] if (I-nr-rdiff) > (J-nc-cdiff) else gt[nr+rdiff-1, J-1]
    for I in range(1, rdiff+1):
        for J in range(1, cdiff+1):
            gt[I-1, J-1] = gt[rdiff, J-1] if I > J else gt[I-1, cdiff]
    for I in range(1, rdiff+1):
        for J in range(cdiff+nc+1, npts+1):
            gt[I-1, J-1] = gt[rdiff, J-1] if I > (npts-J) else gt[I-1, cdiff+nc-1]
    for I in range(rdiff+nr+1, npts+1):
        for J in range(1, cdiff+1):
            gt[I-1, J-1] = gt[rdiff+nr-1, J-1] if (npts-I) > J else gt[I-1, cdiff]
    return gt


# ----------------------------------------------------------------------------
# Wavenumber grids: Potensoft's two schemes and the DFT consistent one
# (all returned in fftshifted order, DC at index npts//2)
# ----------------------------------------------------------------------------
def k_linspace(npts, d):          # used by RTP.m, RTE.m, pseudo_*.m and the filters
    return np.linspace(-1/(2*d), 1/(2*d), npts)


def k_dft(npts, d):               # what the FFT actually uses
    return np.fft.fftshift(np.fft.fftfreq(npts, d))


def kmag_dzder(npts, dx, dy):     # literal port of the |k| construction in dzder.m / dz_vert.m
    dkx = 2*np.pi/(npts*dx); dky = 2*np.pi/(npts*dy)
    nyqx = npts//2 + 1; nyqy = npts//2 + 1
    freq = np.zeros((npts, npts))
    for I in range(1, npts+1):
        fx = (I-1)*dkx if I <= nyqx else (I-nyqx-1)*dkx
        for J in range(1, npts+1):
            fy = (J-1)*dky if J <= nyqy else (J-nyqy-1)*dky
            freq[I-1, J-1] = np.sqrt(fx*fx + fy*fy)
    a, b = nyqx, nyqy
    freq[:a, :b] = np.fliplr(np.flipud(freq[:a, :b]))
    freq[:a, b:] = np.flipud(freq[:a, b:])
    freq[a:, :b] = np.fliplr(freq[a:, :b])
    return freq


def kmag_dft(npts, dx, dy):
    KX, KY = np.meshgrid(2*np.pi*k_dft(npts, dx), 2*np.pi*k_dft(npts, dy), indexing='ij')
    return np.sqrt(KX**2 + KY**2)


# ----------------------------------------------------------------------------
# Ported operators
# ----------------------------------------------------------------------------
def rtp(TR, inc, dec, dx, dy, grid='potensoft'):
    """Port of RTP.m. Array convention as in Potensoft: rows = north, cols = east."""
    I, D = np.radians(inc), np.radians(dec)
    TR = TR.T
    nx, ny = TR.shape
    npts = nextpow2(max(nx, ny))
    cdiff = (npts-ny)//2; rdiff = (npts-nx)//2
    data = taper2d(TR, npts, nx, ny, rdiff, cdiff)
    kfun = k_linspace if grid == 'potensoft' else k_dft
    KX, KY = np.meshgrid(kfun(npts, dx), kfun(npts, dy))
    K2 = KX**2 + KY**2
    L, R, Q = np.cos(I)*np.cos(D), np.cos(I)*np.sin(D), np.sin(I)
    with np.errstate(invalid='ignore', divide='ignore'):
        H = K2 / ((1j*L*KX + 1j*R*KY + Q*np.sqrt(K2))**2)
    H[~np.isfinite(H)] = 0.0
    out = np.real(np.fft.ifft2(np.fft.fft2(data) * np.fft.fftshift(H)))
    return out[rdiff:rdiff+nx, cdiff:cdiff+ny].T


def dz_kernel(data, dx, order, grid='potensoft'):
    """Port of dzder.m (order > 0) and dz_vert.m (order < 0 means integration)."""
    nx, ny = data.shape
    npts = nextpow2(max(nx, ny))
    cdiff = (npts-ny)//2; rdiff = (npts-nx)//2
    if cdiff == 0 and rdiff == 0:
        npts = nextpow2(max(nx, ny)+1); cdiff = (npts-ny)//2; rdiff = (npts-nx)//2
    F = np.fft.fftshift(np.fft.fft2(taper2d(data, npts, nx, ny, rdiff, cdiff)))
    k = kmag_dzder(npts, dx, dx) if grid == 'potensoft' else kmag_dft(npts, dx, dx)
    with np.errstate(divide='ignore'):
        H = k**order
    H[~np.isfinite(H)] = 0.0
    out = np.real(np.fft.ifft2(np.fft.fftshift(F*H)))
    return out[rdiff:rdiff+nx, cdiff:cdiff+ny]


def gaussian_lp(data, dx, sigma, grid='potensoft'):
    """Port of the 'writegrid' branch of gaussian_lp_filter.m."""
    nx, ny = data.shape
    npts = nextpow2(max(nx, ny))
    kfun = k_linspace if grid == 'potensoft' else k_dft
    f1, f2 = np.meshgrid(kfun(npts, dx), kfun(npts, dx))
    filt = np.exp(-(f1**2 + f2**2)/(2*sigma**2))
    cdiff = (npts-ny)//2; rdiff = (npts-nx)//2
    F = np.fft.fftshift(np.fft.fft2(taper2d(data - data.mean(), npts, nx, ny, rdiff, cdiff)))
    out = np.real(np.fft.ifft2(np.fft.fftshift(F*filt)))
    return out[rdiff:rdiff+nx, cdiff:cdiff+ny]




def rte_legacy(TR, inc, dec, dx, dy):
    """Port of RTE.m (missing the minus sign of i^2)."""
    I, D = np.radians(inc), np.radians(dec)
    TR = TR.T
    nx, ny = TR.shape
    npts = nextpow2(max(nx, ny))
    cdiff = (npts - ny) // 2; rdiff = (npts - nx) // 2
    data = taper2d(TR, npts, nx, ny, rdiff, cdiff)
    KX, KY = np.meshgrid(k_linspace(npts, dx), k_linspace(npts, dy))
    L, R, Q = np.cos(I) * np.cos(D), np.cos(I) * np.sin(D), np.sin(I)
    K2 = KX ** 2 + KY ** 2
    upper = KX ** 2 * np.cos(D) ** 2 + KX * KY * np.sin(2 * D) + KY ** 2 * np.sin(D) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        H = upper / ((1j * L * KX + 1j * R * KY + Q * np.sqrt(K2)) ** 2)
    H[~np.isfinite(H)] = 0.0
    out = np.real(np.fft.ifft2(np.fft.fft2(data) * np.fft.fftshift(H)))
    return out[rdiff:rdiff + nx, cdiff:cdiff + ny].T


def remove_trend_legacy(D, m):
    """Port of remove_trend.m including the wrong b(4,4) entry for m = 3."""
    n1, n2 = D.shape
    fi, fj = np.meshgrid(np.arange(n1, dtype=float), np.arange(n2, dtype=float), indexing="ij")
    x, y, f = fi.ravel(), fj.ravel(), D.ravel()
    S = lambda a, b: np.sum(x ** a * y ** b)
    Sf = lambda a, b: np.sum(x ** a * y ** b * f)
    if m == 0:
        ts = D.mean()
        return D - ts, ts, ts
    terms = {1: [(0, 0), (1, 0), (0, 1)],
             2: [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)],
             3: [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (3, 0), (0, 3)]}[m]
    b = np.array([[S(p[0] + q[0], p[1] + q[1]) for q in terms] for p in terms])
    if m == 3:
        b[3, 3] = S(2, 1)        # the MATLAB typo: sx2y instead of sx2y2
    t = np.array([Sf(*p) for p in terms])
    Q, R = np.linalg.qr(b)
    co = np.linalg.solve(R, Q.T @ t)
    ts = sum(c * fi ** p[0] * fj ** p[1] for c, p in zip(co, terms))
    return D - ts, ts, co


def export_geogrd_legacy_values(TR):
    """The int16 values export_geogrd.m stored, and what getgrd2.m reads back from them."""
    dmin, dmax = TR.min(), TR.max()
    zbase = (dmin + dmax) / 2
    zmult = 29490 / (dmax - zbase)
    stored = np.clip(np.round(TR * zmult + zbase), -32768, 32767)
    readback = stored / zmult + zbase
    return stored, readback


def transformation_T_to_z_legacy(data, dx, dy, inc_deg, dec_deg):
    """Port of transformation_T_to_z.m (abs() of the operator, unsigned wavenumbers)."""
    inc, dec = np.radians(inc_deg), np.radians(dec_deg)
    nx, ny = data.shape
    npts = nextpow2(max(nx, ny))
    alfa, beta, gamma1 = np.cos(inc) * np.cos(dec), np.cos(inc) * np.sin(dec), np.sin(inc)
    cdiff = (npts - ny) // 2; rdiff = (npts - nx) // 2
    data = data - data.mean()
    data1 = taper2d(data, npts, nx, ny, rdiff, cdiff)
    f = np.fft.fftshift(np.fft.fft2(data1))
    dkx = 2 * np.pi / (npts * dx); dky = 2 * np.pi / (npts * dy)
    nyq = npts // 2
    g = np.zeros((npts, npts), dtype=complex)
    for I in range(1, npts + 1):
        fx = (I - 1) * dkx if I <= nyq else (I - nyq - 1) * dkx
        for J in range(1, npts + 1):
            fy = (J - 1) * dky if J <= nyq else (J - nyq - 1) * dky
            fr = np.sqrt(fx * fx + fy * fy)
            P = 1j * (alfa * fx + beta * fy) + gamma1 * fr
            g[I - 1, J - 1] = fr / P if P != 0 else 0
    a, b = nyq, nyq
    g[:a, :b] = np.fliplr(np.flipud(g[:a, :b]))
    g[:a, b:] = np.flipud(g[:a, b:])
    g[a:, :b] = np.fliplr(g[a:, :b])
    for (r, c) in ((nyq - 1, nyq - 1), (nyq, nyq - 1), (nyq, nyq), (nyq - 1, nyq)):
        g[r, c] = 0
    out = np.real(np.fft.ifft2(np.fft.fftshift(f * np.abs(g))))
    return out[rdiff:rdiff + nx, cdiff:cdiff + ny]
