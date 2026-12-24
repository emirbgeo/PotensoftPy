% check06_trend.m  -  Potensoft 1.0 issue 20: cubic trend normal matrix
%
% Runs the ORIGINAL remove_trend.m (order 3) on a grid that IS a cubic
% polynomial. A least squares cubic fit must remove it completely (residual 0).
% For comparison, MATLAB's own least squares (backslash) is run on the same data.
% Put this file in C:\potensoft_checks\ and run it.

clear; clc;
addpath('C:\potensoft\src');                  % the original Potensoft code

[X, Y] = ndgrid(0:29, 0:29);                  % x = row index - 1, y = column index - 1, as in remove_trend.m
z = 1 + 0.1*X + 0.2*Y + 0.01*X.*Y + 0.001*X.^3 - 0.002*Y.^2.*X;   % an exact cubic

% ---- the original function --------------------------------------------------
[tr, ts, co] = remove_trend(z, 3);
fprintf('Original remove_trend.m, order 3, on an exact cubic:\n');
fprintf('  largest residual = %.6f   (Python port: 0.727380; correct: 0)\n', max(abs(tr(:))));
fprintf('  as a share of the data = %.2f %%   (paper: up to 2.5 %%)\n', 100*max(abs(tr(:)))/max(abs(z(:))));
fprintf('  tr(1,1) = %.6f   tr(15,20) = %.6f   tr(30,30) = %.6f\n', tr(1,1), tr(15,20), tr(30,30));
fprintf('  (Python port:  0.727380             0.050748             -0.582808)\n\n');

% ---- MATLAB's own least squares on the same basis -------------------------------
A = [ones(900,1), X(:), Y(:), X(:).*Y(:), X(:).^2, Y(:).^2, X(:).^2.*Y(:), X(:).*Y(:).^2, X(:).^3, Y(:).^3];
c = A \ z(:);
fprintf('Basis order:          1       x       y       xy      x^2     y^2     x^2y    xy^2    x^3     y^3\n');
fprintf('true coefficients:    1.0000  0.1000  0.2000  0.0100  0       0       0      -0.0020  0.0010  0\n');
fprintf('MATLAB backslash:   %s\n', sprintf('%8.4f', c));
fprintf('remove_trend.m:     %s\n', sprintf('%8.4f', co));
fprintf('largest residual with backslash = %.2e\n\n', max(abs(z(:) - A*c)));

% ---- the faulty element ------------------------------------------------------
fprintf('remove_trend.m lines 136-137, row 4 of the cubic normal matrix (the xy row):\n');
fprintf('  written:  sxy, sx2y, sxy2, sx2y,  sx3y, ...   element (4,4) = sum(x^2 y)\n');
fprintf('  correct:  sxy, sx2y, sxy2, sx2y2, sx3y, ...   element (4,4) = sum(x^2 y^2)\n');
