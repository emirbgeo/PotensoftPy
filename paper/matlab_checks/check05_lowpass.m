% check05_lowpass.m  -  Potensoft 1.0 issue 15: low pass kernels not normalised
%
% Reads the kernel of each spatial low pass filter straight from the ORIGINAL
% files, prints its sum, and applies it to a grid of constant value 1 and to a
% Bouguer-like grid with a mean of -50 mGal. A low pass filter must leave a
% constant unchanged, so the factor must be 1.
% Put this file in C:\potensoft_checks\ and run it.

clear; clc;
src = 'C:\potensoft\src';
files = {'spatial_lp_averaging', 'spatial_lp_gaussian', 'spatial_lp_lp1', 'spatial_lp_lp2', 'spatial_lp_lp3'};
use_imfilter = exist('imfilter', 'file') == 2;
if use_imfilter
    fprintf('Filtering with imfilter (as Potensoft does)\n\n');
else
    fprintf('Image Processing Toolbox not found: filtering with conv2 (same result inside the grid)\n\n');
end

x = (0:99)*100 - 4950; [X, Y] = meshgrid(x, x);
g = -50 + 5*exp(-(X.^2 + Y.^2)/(2*800^2));   % Bouguer-like grid: -50 mGal level, 5 mGal anomaly

fprintf('%-22s %-24s %6s %16s %18s\n', 'file', 'first kernel line', 'sum', 'constant 1 ->', 'mean -50 mGal ->');
for k = 1:numel(files)
    txt = fileread(fullfile(src, [files{k} '.m']));
    a = strfind(txt, 'kernel = [');  b = strfind(txt(a(1):end), ']');
    kernel = str2num(txt(a(1)+9 : a(1)+b(1)-1));          % the kernel as written in the file
    one = ones(100);
    if use_imfilter
        f1 = imfilter(one, kernel, 'conv');  fg = imfilter(g, kernel, 'conv');
    else
        f1 = conv2(one, kernel, 'same');     fg = conv2(g, kernel, 'same');
    end
    fprintf('%-22s %-24s %6g %16.4f %18.2f\n', files{k}, mat2str(kernel(1,:)), sum(kernel(:)), f1(50,50), mean(mean(fg(2:end-1,2:end-1))));
end
fprintf('\nA normalised low pass filter gives 1 and about -50; Potensoft multiplies by the kernel sum (paper: 5 to 20).\n');
