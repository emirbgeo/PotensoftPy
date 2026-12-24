% check01_rtp.m  -  Potensoft 1.0 issue 1: wavenumber axis of RTP.m
%
% Runs the ORIGINAL RTP.m of Potensoft 1.0 on the field of an induced sphere
% and compares it with the exact field at the pole.
% Put this file in C:\potensoft_checks\ (not inside C:\potensoft\src) and run it.

clear; clc;
addpath('C:\potensoft\src');                  % the original Potensoft code

% ---- test field: sphere at 1000 m depth, radius 300 m, 1 A/m, induced -----
x = (0:99)*100 - 4950;                        % 100 x 100 nodes, 100 m spacing
[X, Y] = meshgrid(x, x);                      % rows = north (y), columns = east (x)
T     = sphere_tmi(X, Y, 1000, 300, 1.0, 30, 5);   % I = 30 deg, D = 5 deg
exact = sphere_tmi(X, Y, 1000, 300, 1.0, 90, 0);   % the same sphere at the pole

fprintf('Test field check:  T(50,50) = %.6f   (expected -1.202595)\n', T(50,50));
fprintf('                   T(30,70) = %.6f   (expected  0.208971)\n\n', T(30,70));

% ---- 1. the wavenumber axis exactly as RTP.m builds it (line 35) ---------
npts = 128; dx = 100;
kx = linspace(-1/(2*dx), 1/(2*dx), npts);
fprintf('RTP.m line 35, kx = linspace(-nyq, nyq, npts):\n');
fprintf('  smallest |kx|     = %.4e   (a correct FFT axis has an exact 0)\n', min(abs(kx)));
fprintf('  step of kx        = %.4e\n', kx(2) - kx(1));
fprintf('  correct FFT step  = %.4e   (1/(npts*dx))\n', 1/(npts*dx));
fprintf('  ratio             = %.4f    (expected 1.0079 = 128/127)\n\n', (kx(2) - kx(1))*npts*dx);

% ---- 2. run the original RTP.m --------------------------------------------
out = RTP(T, 30, 5, 100, 100);                % same orientation as its input
rel = @(a, b) 100*sqrt(mean(((a(:)-mean(a(:))) - (b(:)-mean(b(:)))).^2) / mean((b(:)-mean(b(:))).^2));
fprintf('Original RTP.m, I = 30 deg:\n');
fprintf('  out(1,1)   = %.6f   (Python port of RTP.m: -0.000785)\n', out(1,1));
fprintf('  out(30,70) = %.6f   (Python port of RTP.m: -0.155636)\n', out(30,70));
fprintf('  out(50,50) = %.6f   (Python port of RTP.m: 21.712378)\n', out(50,50));
fprintf('  RMS error against the exact pole field = %.2f %%   (paper: 19.7 %%; PotensoftPy: 2.1 %%)\n', rel(out, exact));

% ---------------------------------------------------------------------------
function t = sphere_tmi(X, Y, depth, R, M, inc, dec)
% total field anomaly (nT) of a uniformly magnetised sphere, induced, z down
mi = inc*pi/180; md = dec*pi/180;
moment = M*4/3*pi*R^3;
m = moment*[cos(mi)*cos(md), cos(mi)*sin(md), sin(mi)];   % north, east, down
rn = Y; re = X; rz = -depth*ones(size(X));
r = sqrt(rn.^2 + re.^2 + rz.^2);
mr = m(1)*rn + m(2)*re + m(3)*rz;
fac = 100;                                     % mu0/4pi * 1e9
bn = fac*(3*mr.*rn./r.^5 - m(1)./r.^3);
be = fac*(3*mr.*re./r.^5 - m(2)./r.^3);
bz = fac*(3*mr.*rz./r.^5 - m(3)./r.^3);
t = bn*cos(mi)*cos(md) + be*cos(mi)*sin(md) + bz*sin(mi);
end
