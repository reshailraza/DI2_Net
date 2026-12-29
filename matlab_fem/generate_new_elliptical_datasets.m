% generate_new_elliptical_datasets.m
% Generates matched-range circular (AR=1.00 sanity check) and elliptical
% (AR=1.06, 1.10, 1.16, 1.22) FD-DOI datasets using the EXACT variable ranges
% of the merged training pool (D2 10/20 MHz + D3 20/50/70/100 MHz):
%   MUa_range      = [0.005, 0.0065] mm^-1
%   MUsp_range     = [0.60, 0.71] mm^-1
%   d              = {50, 60, 70, 80} mm  (major axis 2a; minor axis 2b = 2a/AR)
%   freq           = {10, 20, 50, 70, 100} MHz
%   contrast_range = [1.5, 3.0]
%   r_range        = [4, 11] mm (and r <= 0.2*d)
%   count_portion  = [0.01, 0.34, 0.65] (0, 1, or 2 non-touching inclusions)
%   gap            = 2 mm minimum edge-to-edge gap
%   noise flags    = matching create_param_samples_new.m (meas/opt {0,1}, awgn {100,120,Inf})

clear; clc;
script_dir = fileparts(mfilename('fullpath'));
cd(script_dir);

% Load meshes (read-only local copies)
fid = fopen('R0.04m-NOD-4225-8192', 'r'); NOD = fscanf(fid, '%g %g %g', [3 inf])'; fclose(fid);
fid = fopen('R0.04m-GLXY-4225-8192', 'r'); GLXY_base = fscanf(fid, '%g %g %g', [3 inf])'; fclose(fid); GLXY_base(:,3) = [];
fid = fopen('R0.04m-GLXY-3169', 'r'); GLXY_inv_base = fscanf(fid, '%g %g %g', [3 inf])'; fclose(fid); GLXY_inv_base(:,3) = [];

N = 500;
AR_LIST = [1.00, 1.06, 1.10, 1.16, 1.22];
MUa_range      = [0.005, 0.0065];
MUsp_range     = [0.60, 0.71];
contrast_range = [1.5, 3.0];
r_min          = 4.0;
gap            = 2.0;
t_d            = [50, 60, 70, 80];
t_freq         = [10e6, 20e6, 50e6, 70e6, 100e6];
t_noise        = [0, 1];
t_noise_db     = [100, 120];
n_source       = 16;

N_grid = 64;
dX = 2 / N_grid;
Xr = (2 - dX) / 2;
[X, Y] = meshgrid(-Xr:dX:Xr);

for ai = 1:numel(AR_LIST)
    ar = AR_LIST(ai);
    rng(2026 + round(ar * 100));
    out_dir = fullfile(script_dir, sprintf('ratio_%.2f', ar));
    if ~exist(out_dir, 'dir'), mkdir(out_dir); end

    MUa  = MUa_range(1)  + (MUa_range(2)  - MUa_range(1))  * rand(N, 1);
    MUsp = MUsp_range(1) + (MUsp_range(2) - MUsp_range(1)) * rand(N, 1);
    d    = t_d(randi(numel(t_d), N, 1))';
    freq = t_freq(randi(numel(t_freq), N, 1))';
    ns   = repmat(n_source, N, 1);

    n_zero = round(0.01 * N);   % 5
    n_one  = round(0.34 * N);   % 170
    n_two  = N - n_zero - n_one; % 325
    ninc = [zeros(n_zero, 1); ones(n_one, 1); 2 * ones(n_two, 1)];
    ninc = ninc(randperm(N));

    % Noise flags matching create_param_samples_new.m
    idx_flag = zeros(N, 1);
    idx_flag(randperm(N, ceil(N / 2))) = 1;
    f1 = find(idx_flag == 1);
    idx_flag(f1(randperm(numel(f1), round(0.30 * N)))) = 2;
    meas_noise = zeros(N, 1);
    opt_noise  = zeros(N, 1);
    nz = idx_flag ~= 0;
    meas_noise(nz) = t_noise(1 + (rand(nnz(nz), 1) > 0.75));
    opt_noise(nz)  = t_noise(1 + (rand(nnz(nz), 1) > 0.75));
    meas_add_noise = inf(N, 1);
    f2 = (idx_flag == 2);
    meas_add_noise(f2) = t_noise_db(1 + (rand(nnz(f2), 1) > 0.75));

    % Draw inclusions strictly inside the ellipse (a = d/2, b = a/ar)
    inc_cells = cell(N, 1);
    for s = 1:N
        k = ninc(s);
        if k == 0
            inc_cells{s} = [0, 0, 0, 1, 1]; % [theta, roc, r, ca, csp]
            continue;
        end
        a_ax = d(s) / 2.0;
        b_ax = a_ax / ar;
        r_max = min(11.0, 0.2 * d(s));
        while true
            cur = zeros(k, 5);
            for g = 1:k
                while true
                    th = rand() * 360.0;
                    rr = r_min + (r_max - r_min) * rand();
                    % Sample candidate point inside shrunk ellipse
                    rad_u = sqrt(rand());
                    px = rad_u * max(a_ax - rr - 1.0, 0.0) * cosd(th);
                    py = rad_u * max(b_ax - rr - 1.0, 0.0) * sind(th);
                    % Verify strictly inside ellipse including inclusion radius (conservative radial check)
                    r_bnd = hypot(px / max(a_ax - rr - 0.5, 1e-3), py / max(b_ax - rr - 0.5, 1e-3));
                    if r_bnd <= 1.0
                        roc_val = hypot(px, py);
                        th_val  = mod(atan2d(py, px), 360.0);
                        ca_val  = contrast_range(1) + (contrast_range(2) - contrast_range(1)) * rand();
                        csp_val = contrast_range(1) + (contrast_range(2) - contrast_range(1)) * rand();
                        cur(g, :) = [th_val, roc_val, rr, ca_val, csp_val];
                        break;
                    end
                end
            end
            ok = true;
            if k == 2
                p1 = cur(1,2) * [cosd(cur(1,1)), sind(cur(1,1))];
                p2 = cur(2,2) * [cosd(cur(2,1)), sind(cur(2,1))];
                ok = norm(p1 - p2) >= (cur(1,3) + cur(2,3) + gap);
            end
            if ok, break; end
        end
        inc_cells{s} = cur;
    end

    mask = (X.^2 + (Y * ar).^2) <= 1.0;
    Grid_MUA  = cell(N, 1);
    Grid_MUSP = cell(N, 1);
    PHI_meas  = cell(N, 1);

    fprintf('=== Generating AR = %.2f (N = %d, mask = %d px) ===\n', ar, N, sum(mask(:)));
    t_start = tic;
    parfor ii = 1:N
        inc = inc_cells{ii};
        th_v  = inc(:,1);
        roc_v = inc(:,2);
        r_v   = inc(:,3);
        ca_v  = inc(:,4);
        csp_v = inc(:,5);

        [phi_mat, ~, ~] = measurement_data_ellip( ...
            MUa(ii), MUsp(ii), ca_v, csp_v, r_v, roc_v, th_v, ...
            NOD, GLXY_base, GLXY_inv_base, n_source, freq(ii), d(ii), ar, ...
            'percent_noise', meas_noise(ii), ...
            'optical_noise', opt_noise(ii), ...
            'additive_noise', meas_add_noise(ii));

        a_ax = d(ii) / 2.0;
        [tmp_g, ~] = gridmumap(X, Y, {ca_v, csp_v}, r_v ./ a_ax, roc_v ./ a_ax, th_v);
        Grid_MUA{ii}  = tmp_g{1} * MUa(ii);
        Grid_MUSP{ii} = tmp_g{2} * MUsp(ii);

        pm = zeros(1, n_source * (n_source - 1));
        for jj = 1:n_source
            row_t = transpose(phi_mat(:, jj));
            row_t = [row_t(jj+1:end), row_t(1:jj-1)];
            pm((jj-1)*(n_source-1)+1 : jj*(n_source-1)) = row_t;
        end
        PHI_meas{ii} = pm;
    end
    fprintf('  AR %.2f finished in %.1f s\n', ar, toc(t_start));

    % Flatten inclusion records for metadata inspection
    all_ca  = cellfun(@(c) c(:,4), inc_cells, 'UniformOutput', false); all_ca  = vertcat(all_ca{:});
    all_csp = cellfun(@(c) c(:,5), inc_cells, 'UniformOutput', false); all_csp = vertcat(all_csp{:});
    all_r   = cellfun(@(c) c(:,3), inc_cells, 'UniformOutput', false); all_r   = vertcat(all_r{:});

    save(fullfile(out_dir, 'samples_500.mat'), 'Grid_MUA', 'Grid_MUSP', 'PHI_meas', 'mask', 'X', 'Y', '-v7');
    save(fullfile(out_dir, 'param_samples_500.mat'), 'MUa', 'MUsp', 'MUa_range', 'MUsp_range', ...
        'd', 'freq', 'ns', 'contrast_range', 'meas_noise', 'opt_noise', 'meas_add_noise', ...
        'ar', 'ninc', 'all_ca', 'all_csp', 'all_r', '-v7');
end
fprintf('ALL_DATASETS_COMPLETE\n');
