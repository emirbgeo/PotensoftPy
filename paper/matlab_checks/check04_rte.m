% check04_rte.m  -  Potensoft 1.0 issue 5: sign of i^2 in RTE.m
%
% At the equator (I = 0) a reduction to the equator must return its input.
% Part 1 evaluates lines 52 to 54 of RTE.m at one wavenumber for I = 0.
% Part 2 runs the ORIGINAL RTE.m on the field of a sphere at the equator.
% Put this file in C:\potensoft_checks\ and run it.

clear; clc;
addpath('C:\potensoft\src');                  % the original Potensoft code

% ---- Part 1: RTE.m lines 52-54, copied, at one wavenumber, I = 0, D = 10 ----
I = 0; D = 10*pi/180;
L = cos(I)*cos(D); R = cos(I)*sin(D); Q = sin(I); l = L; r = R; q = Q;
KX = 0.002; KY = 0.001; Kx = KX*KX; Ky = KY*KY;
upper = Kx*cos(D)*cos(D) + (KX*KY*sin(2*D)) + Ky*sin(D)*sin(D);
lower = ((1i*L*KX) + (1i*R*KY) + (Q*((Kx+Ky)^0.5))) * ((1i*l*KX) + (1i*r*KY) + (q*((Kx+Ky)^0.5)));
fprintf('Part 1, operator of RTE.m at I = 0:  upper/lower = %s   (must be 1 at the equator)\n', num2str(upper/lower));
fprintf('  upper = (k.d)^2 has no minus sign; the equator factor (i k.d/|k|)^2 needs -(k.d)^2\n\n');

% ---- Part 2: run the original RTE.m -------------------------------------------
x = (0:99)*100 - 4950;                        % 100 x 100 nodes, 100 m spacing
[X, Y] = meshgrid(x, x);
eq  = sphere_tmi(X, Y, 1000, 300, 1.0, 0, 10);    % induced sphere at the equator, D = 10
out = RTE(eq, 0, 10, 100, 100);                   % from the equator to the equator
c = corrcoef(out(:), eq(:));
fprintf('Part 2, original RTE.m at I = 0 (input = correct output):\n');
fprintf('  input(50,50) = %.6f   output(50,50) = %.6f   (Python port: 11.113014)\n', eq(50,50), out(50,50));
fprintf('  input(1,1)   = %.6f   output(1,1)   = %.6f   (Python port: -0.031113)\n', eq(1,1), out(1,1));
fprintf('  input(30,70) = %.6f   output(30,70) = %.6f   (Python port: 0.024882)\n', eq(30,70), out(30,70));
fprintf('  correlation of output with input = %.4f   (paper: -1.000; must be +1)\n', c(1,2));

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
