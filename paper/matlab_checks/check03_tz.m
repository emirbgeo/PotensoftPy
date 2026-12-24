% check03_tz.m  -  Potensoft 1.0 issue 4: total field to vertical field
%
% Part 1 repeats lines 36 to 41 of transformation_T_to_z.m on an 8 point axis
% and prints the wavenumbers they produce. Part 2 runs the ORIGINAL
% transformation_T_to_z.m on the total field of a dipole, fed the way the
% dialog TMI_Trans.m feeds it, and compares it with the exact vertical field.
% Put this file in C:\potensoft_checks\ and run it.

clear; clc;
addpath('C:\potensoft\src');                  % the original Potensoft code

% ---- Part 1: transformation_T_to_z.m lines 36-41, copied, npts = 8, dk = 1 --
npts = 8; dkx = 1; nyqx = (npts/2);
for I = 1:npts
    if I <= nyqx, freqx(I) = (I-1)*dkx; else, freqx(I) = (I-nyqx-1)*dkx; end
end
fprintf('Part 1, wavenumbers of transformation_T_to_z.m, 8 point axis:\n');
fprintf('  freqx   = %s   (no negative value: the direction is lost)\n', mat2str(freqx));
fprintf('  correct = %s   (FFT order)\n\n', mat2str([0:npts/2-1, -npts/2:-1]));

% ---- Part 2: run the original function --------------------------------------
x = (0:99)*100 - 4950;                        % 100 x 100 nodes, 100 m spacing
[X, Y] = meshgrid(x, x);                      % rows south to north, as read_ASCII_grid.m stores a grid
[bn, be, bz] = dipole_field(X, Y, 1000, 1.1e8, 56, 10);
fi = 56*pi/180; fd = 10*pi/180;
T = bn*cos(fi)*cos(fd) + be*cos(fi)*sin(fd) + bz*sin(fi);     % total field anomaly, I = 56, D = 10

% the dialog converts the angles with deg2rad and passes nx, ny, dx, dy, npts
out = transformation_T_to_z(T, 100, 100, 100, 100, 128, deg2rad(56), deg2rad(10));
rel = @(a, b) 100*sqrt(mean(((a(:)-mean(a(:))) - (b(:)-mean(b(:)))).^2) / mean((b(:)-mean(b(:))).^2));
fprintf('Part 2, original transformation_T_to_z.m (nT):\n');
fprintf('  out(1,1)   = %.6f   (Python port: 0.092195)\n', out(1,1));
fprintf('  out(30,70) = %.6f   (Python port: -0.374193)\n', out(30,70));
fprintf('  out(50,50) = %.6f   (Python port: 14.140626; exact vertical field %.6f)\n', out(50,50), bz(50,50));
fprintf('  RMS error against the exact vertical field = %.2f %%   (paper, corrected: 45 %%; PotensoftPy: 0.06 %%)\n', rel(out, bz));

% ---------------------------------------------------------------------------
function [bn, be, bz] = dipole_field(X, Y, depth, moment, inc, dec)
% field (nT) of a dipole of the given moment (A m^2) and direction; z down
mi = inc*pi/180; md = dec*pi/180;
m = moment*[cos(mi)*cos(md), cos(mi)*sin(md), sin(mi)];   % north, east, down
rn = Y; re = X; rz = -depth*ones(size(X));
r = sqrt(rn.^2 + re.^2 + rz.^2);
mr = m(1)*rn + m(2)*re + m(3)*rz;
fac = 100;                                     % mu0/4pi * 1e9
bn = fac*(3*mr.*rn./r.^5 - m(1)./r.^3);
be = fac*(3*mr.*re./r.^5 - m(2)./r.^3);
bz = fac*(3*mr.*rz./r.^5 - m(3)./r.^3);
end
