% check08_noise.m  -  Potensoft 1.0 issue 24: the noise generator uses imnoise
%
% Noise_generator.m (lines 764, 767 and 773) passes the grid straight to imnoise:
%   imnoise(Trans_data,'Gaussian',mean,variance)
%   imnoise(Trans_data,'Poisson')
%   imnoise(Trans_data,'Speckle',scale)
% imnoise treats double data as an IMAGE with values in [0, 1].
% This script makes the same three calls on two field grids and shows what comes out.
% Put this file in C:\potensoft_checks\ and run it. Needs the Image Processing Toolbox,
% exactly like the original.

clear; clc;
if ~exist('imnoise', 'file')
    error('imnoise not found: the Image Processing Toolbox is needed (Noise_generator.m needs it too).');
end
rng(1);
[X, Y] = meshgrid(linspace(0, 1, 50));
grids = { -60 + 40*X,      'Bouguer anomaly, -60 to -20 mGal'; ...
          40000 + 100*Y,   'total field, 40000 to 40100 nT' };

for g = 1:2
    z = grids{g,1};
    fprintf('%s\n', grids{g,2});
    calls = { imnoise(z, 'Gaussian', 0, 1),   'Gaussian, mean 0, variance 1  (line 764)'; ...
              imnoise(z, 'Poisson'),          'Poisson                       (line 767)'; ...
              imnoise(z, 'Speckle', 0.01),    'Speckle, variance 0.01        (line 773)'; ...
              z + sqrt(1)*randn(size(z)),     'CORRECT Gaussian: z + 1*randn            ' };
    for k = 1:4
        J = calls{k,1};
        fprintf('  %s  output %10.4f to %10.4f   zeros %5.1f %%   ones %5.1f %%   std(output - input) %8.4f\n', ...
                calls{k,2}, min(J(:)), max(J(:)), 100*mean(J(:) == 0), 100*mean(J(:) == 1), std(J(:) - z(:)));
    end
    fprintf('\n');
end
fprintf('A noise generator should return the grid plus noise of the requested size\n');
fprintf('(std(output - input) = 1 for the Gaussian case). imnoise returns values between 0 and 1.\n');
