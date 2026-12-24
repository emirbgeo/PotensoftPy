% check07_geogrd.m  -  Potensoft 1.0 issue 21: Geosoft 2 byte grid export
%
% Writes two grids with the ORIGINAL export_geogrd.m and reads them back with
% Potensoft's OWN reader getgrd2.m. A correct writer and reader give back the
% input to within half a storage step. Then it looks at the raw bytes of the file.
% Put this file in C:\potensoft_checks\ and run it.

clear; clc;
addpath('C:\potensoft\src');                  % the original Potensoft code
x = 0:100:1900;  y = 0:100:1900;              % 20 x 20 nodes, 100 m apart

grids = { linspace(-9, 11, 400),       'residual gravity, -9 to 11 mGal'; ...
          linspace(40000, 40100, 400), 'total field, 40000 to 40100 nT' };

for g = 1:2
    z = reshape(grids{g,1}, 20, 20);
    f = fullfile(tempdir, sprintf('check07_%d.grd', g));
    try
        export_geogrd(f, z, x, y);            % the original writer
    catch err
        fprintf('export_geogrd.m stopped with an error: %s\n', err.message); continue
    end
    [~, ~, back] = getgrd2(f);                % the original reader
    zbase = (min(z(:)) + max(z(:)))/2;  zmult = 29490/(max(z(:)) - zbase);

    fid = fopen(f, 'r', 'n');  fseek(fid, 512, 'bof');
    raw = fread(fid, 400, 'int16');  fclose(fid);
    ok = round((z - zbase)*zmult)/zmult + zbase;   % what a correct writer would give back

    fprintf('Grid %d: %s\n', g, grids{g,2});
    fprintf('  zbase = %.4f   zmult = %.4f\n', zbase, zmult);
    fprintf('  stored values at the int16 limits (+-32767/-32768): %d of 400\n', sum(raw >= 32767 | raw <= -32768));
    fprintf('  read back by getgrd2.m: largest error = %.4f, smallest error = %.4f\n', max(back(:) - z(:)), min(back(:) - z(:)));
    fprintf('  with (z - zbase)*zmult instead:  largest |error| = %.2e\n\n', max(abs(ok(:) - z(:))));
end

% ---- the header ------------------------------------------------------------------
f = fullfile(tempdir, 'check07_1.grd');
d = dir(f);
fid = fopen(f, 'r', 'n');
fseek(fid, 156, 'bof');  nv156 = fread(fid, 1, 'int32');   % NVPTS by the Geosoft layout
fseek(fid,  94, 'bof');  nv94  = fread(fid, 1, 'int32');   % NVPTS if LABEL and MAPNO took one byte each
fseek(fid,  76, 'bof');  lab   = fread(fid, 64, 'uint8');  % LABEL (48 bytes) and MAPNO (16 bytes)
fclose(fid);
fprintf('Header of grid 1 (Geosoft layout: LABEL bytes 76-123, MAPNO 124-139, NVPTS at byte 156):\n');
fprintf('  file size %d bytes (512 + 2 x 400 = 1312)\n', d.bytes);
fprintf('  int32 at byte 156 = %d   int32 at byte 94 = %d   (number of nodes: 400)\n', nv156, nv94);
fprintf('  nonzero bytes inside LABEL and MAPNO: %d of 64\n', sum(lab ~= 0));
