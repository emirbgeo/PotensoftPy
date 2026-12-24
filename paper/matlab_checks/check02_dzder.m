% check02_dzder.m  -  Potensoft 1.0 issue 2: wavenumber index scheme of dzder.m
%
% Part 1 repeats lines 39 to 62 of dzder.m on an 8 point axis and prints the
% wavenumber magnitudes they produce. Part 2 runs the ORIGINAL dzder.m on the
% gravity of buried spheres and compares it with the exact vertical derivative.
% Put this file in C:\potensoft_checks\ and run it.

clear; clc;
addpath('C:\potensoft\src');                  % the original Potensoft code

% ---- Part 1: dzder.m lines 39-62, copied, with npts = 8 and dk = 1 --------
npts = 8; dkx = 1; dky = 1;
nyqx = (npts/2)+1; nyqy = (npts/2)+1;
for I = 1:npts
    if I <= nyqx, freqx = (I-1)*dkx; else, freqx = (I-nyqx-1)*dkx; end
    for J = 1:npts
        if J <= nyqy, freqy = (J-1)*dky; else, freqy = (J-nyqy-1)*dky; end
        freq(I,J) = sqrt(freqx*freqx + freqy*freqy);
    end
end
freq(1:nyqx,1:nyqy) = (fliplr(flipud(freq(1:nyqx,1:nyqy))));
freq(1:nyqx,nyqy+1:npts) = (flipud(freq(1:nyqx,nyqy+1:npts)));
freq(nyqx+1:npts,1:nyqy) = (fliplr(freq(nyqx+1:npts,1:nyqy)));
fprintf('Part 1, |k| along the row through zero, 8 point axis:\n');
fprintf('  dzder.m gives : %s\n', mat2str(freq(5,:)));
fprintf('  correct       : %s   (after fftshift)\n', mat2str(abs(-npts/2:npts/2-1)));
fprintf('  zero appears at rows %s of column 5 (once in a correct axis)\n\n', mat2str(find(freq(:,5) == 0)'));

% ---- Part 2: run the original dzder.m ---------------------------------------
x = (0:99)*100 - 4950;                        % 100 x 100 nodes, 100 m spacing
[X, Y] = meshgrid(x, x);
rel = @(a, b) 100*sqrt(mean(((a(:)-mean(a(:))) - (b(:)-mean(b(:)))).^2) / mean((b(:)-mean(b(:))).^2));

[g, dg] = sphere_gz(X, Y, 1000, 200, 0.5);    % sphere at 1 km, radius 200 m, 0.5 g/cm3
dz = dzder(g, 100, 100, 1);
fprintf('Part 2, original dzder.m, sphere at 1 km (mGal/m):\n');
fprintf('  dz(1,1)   = %.6e   (Python port of dzder.m: -1.736207e-08)\n', dz(1,1));
fprintf('  dz(30,70) = %.6e   (Python port of dzder.m: -4.323391e-06)\n', dz(30,70));
fprintf('  dz(50,50) = %.6e   (Python port of dzder.m:  1.894496e-04; exact 2.203244e-04)\n\n', dz(50,50));

depths   = [300 500 750 1000 1500 2000 2500 3000];
expected = [7.2 11.4 16.1 20.3 27.1 32.0 35.6 38.1];   % paper, Table 1 and Fig. 3b
fprintf('  depth (m)   RMS error of dzder.m   paper\n');
for k = 1:numel(depths)
    [g, dg] = sphere_gz(X, Y, depths(k), 200, 0.5);
    dz = dzder(g, 100, 100, 1);
    fprintf('  %8d    %8.2f %%            %5.1f %%\n', depths(k), rel(dz, dg), expected(k));
end

% ---------------------------------------------------------------------------
function [g, dg] = sphere_gz(X, Y, depth, R, rho)
% gz (mGal, positive down) of a buried sphere and its vertical derivative (z down, mGal/m)
G = 6.674e-11; M = 4/3*pi*R^3*rho*1000;
r2 = X.^2 + Y.^2 + depth^2;
g  = G*M*depth./r2.^1.5*1e5;
dg = -G*M*(1./r2.^1.5 - 3*depth^2./r2.^2.5)*1e5;
end
