% Fast MATLAB smoke test for EEG-ADHD (19 x 893) using TensorReg + SparseReg
% Tests:
%   1. Exact Python <-> MATLAB standardization parity on proto split
%   2. matrix_sparsereg (MatrixReg, nuclear norm) with intercept X0 = ones(n, 1)
%   3. kruskal_reg (CP-GLM, d=2) with intercept X0 = ones(n, 1)
%   4. kruskal_sparsereg (Sparse-CP-GLM, d=2) joint (r, lambda) points with intercept

repo_root = '/mnt/research/ATD/SRT-GMLM';
addpath(fullfile(repo_root, 'external', 'tensor_toolbox-v3.8'));
addpath(fullfile(repo_root, 'external', 'SparseReg'));
addpath(fullfile(repo_root, 'external', 'TensorReg'));

mat_path = fullfile(repo_root, 'data', 'eeg_adhd', 'v2', 'eeg_adhd_logpsd_15s_n4.mat');
S = load(mat_path);
X_all = double(S.X);       % (19, 893, 484)
y_all = double(S.y(:));    % (484, 1)
tr_idx = double(S.proto_train_idx(:));
va_idx = double(S.proto_val_idx(:));
te_idx = double(S.proto_test_idx(:));

X_tr_raw = X_all(:, :, tr_idx);
X_va_raw = X_all(:, :, va_idx);
X_te_raw = X_all(:, :, te_idx);

% Train-only standardization (ddof=0 matching numpy np.std(..., axis=0))
mu_tr = mean(X_tr_raw, 3);
sd_tr = std(X_tr_raw, 1, 3);
sd_tr(sd_tr <= 1e-12) = 1.0;

X_tr = (X_tr_raw - mu_tr) ./ sd_tr;
X_va = (X_va_raw - mu_tr) ./ sd_tr;
X_te = (X_te_raw - mu_tr) ./ sd_tr;

y_tr = y_all(tr_idx);
y_va = y_all(va_idx);
y_te = y_all(te_idx);

fprintf('MATLAB parity check: X_tr=%s | norm_tr=%.12f | norm_te=%.12f\n', ...
    mat2str(size(X_tr)), norm(X_tr(:)), norm(X_te(:)));

n_tr = numel(y_tr);
n_va = numel(y_va);
n_te = numel(y_te);
X0_tr = ones(n_tr, 1);

M_tr = tensor(X_tr);
X_va_mat = reshape(X_va, [], n_va)';  % (n_va, 16967)
X_te_mat = reshape(X_te, [], n_te)';  % (n_te, 16967)

compute_auc = @(yt, prob) local_auc(yt, prob);

% --- 1. MatrixReg (matrix_sparsereg, nuclear norm) ---
fprintf('\n=== 1. matrix_sparsereg (Nuclear Norm, enet/1) ===\n');
lambdas_mat = logspace(-1, 2.5, 8);
for k = 1:numel(lambdas_mat)
    lam = lambdas_mat(k);
    rng(42);
    t0 = tic;
    [b0, B_hat, stats] = matrix_sparsereg(X0_tr, X_tr, y_tr, lam, 'binomial', ...
        'penalty', 'enet', 'penparam', 1, 'MaxIter', 500, 'TolFun', 1e-3, 'Display', 'off');
    dt = toc(t0);
    B_mat = double(full(B_hat));
    eta_v = b0 + X_va_mat * B_mat(:);
    eta_t = b0 + X_te_mat * B_mat(:);
    pv = 1 ./ (1 + exp(-max(min(eta_v, 35), -35)));
    pt = 1 ./ (1 + exp(-max(min(eta_t, 35), -35)));
    svals = svd(B_mat);
    eff_rank = sum(svals > 1e-4);
    fprintf('  lam=%8.3g | dt=%5.2fs | it=%3d | eff_rank=%2d | val_auc=%.4f | te_acc=%.4f te_auc=%.4f\n', ...
        lam, dt, stats.iterations, eff_rank, compute_auc(y_va, pv), mean((pt>=0.5)==y_te), compute_auc(y_te, pt));
end

% --- 2. CP-GLM (kruskal_reg, d=2) ---
fprintf('\n=== 2. kruskal_reg (CP-GLM, d=2, Replicates=5) ===\n');
for r = [1, 2, 4, 6]
    rng(42);
    t0 = tic;
    [b0, B_kt, stats] = kruskal_reg(X0_tr, M_tr, y_tr, r, 'binomial', ...
        'Replicates', 5, 'MaxIter', 100, 'TolFun', 1e-4, 'Display', 'off');
    dt = toc(t0);
    B_full = double(full(B_kt));
    eta_v = b0 + X_va_mat * B_full(:);
    eta_t = b0 + X_te_mat * B_full(:);
    pv = 1 ./ (1 + exp(-max(min(eta_v, 35), -35)));
    pt = 1 ./ (1 + exp(-max(min(eta_t, 35), -35)));
    fprintf('  r=%d | dt=%5.2fs | val_auc=%.4f | te_acc=%.4f te_auc=%.4f\n', ...
        r, dt, compute_auc(y_va, pv), mean((pt>=0.5)==y_te), compute_auc(y_te, pt));
end

% --- 3. Sparse-CP-GLM (kruskal_sparsereg, d=2, joint r x lambda) ---
fprintf('\n=== 3. kruskal_sparsereg (Sparse-CP-GLM, d=2, joint r x lambda, Replicates=3) ===\n');
for r = [2, 4]
    for lam_rel = [1e-3, 1e-2, 5e-2]
        lam = lam_rel * n_tr;
        rng(42);
        t0 = tic;
        [b0, B_kt, stats] = kruskal_sparsereg(X0_tr, M_tr, y_tr, r, 'binomial', lam, 'enet', 1, ...
            'Replicates', 3, 'MaxIter', 100, 'TolFun', 1e-4, 'Display', 'off');
        dt = toc(t0);
        B_full = double(full(B_kt));
        eta_v = b0 + X_va_mat * B_full(:);
        eta_t = b0 + X_te_mat * B_full(:);
        pv = 1 ./ (1 + exp(-max(min(eta_v, 35), -35)));
        pt = 1 ./ (1 + exp(-max(min(eta_t, 35), -35)));
        nnz_u2 = mean(abs(B_kt.U{2}(:)) >= 1e-3);
        fprintf('  r=%d lam_rel=%6.3g | dt=%5.2fs | u2_nnz=%.3f | val_auc=%.4f | te_acc=%.4f te_auc=%.4f\n', ...
            r, lam_rel, dt, nnz_u2, compute_auc(y_va, pv), mean((pt>=0.5)==y_te), compute_auc(y_te, pt));
    end
end

function auc = local_auc(yt, prob)
    yt = yt(:);
    prob = prob(:);
    pos = prob(yt == 1);
    neg = prob(yt == 0);
    if isempty(pos) || isempty(neg)
        auc = NaN;
        return;
    end
    [~, ~, ~, auc] = perfcurve(yt, prob, 1);
end
