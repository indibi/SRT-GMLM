function run_matlab_eeg_cv(fold_idx, outer_k, data_mat, out_dir, overwrite)
% RUN_MATLAB_EEG_CV  Nested Kx3 subject-grouped CV for MATLAB TensorReg + SparseReg on EEG-ADHD.
%
% Evaluates 3 models (all non-staged joint HP grids, SVD-initialized B0 for CP models,
% intercept X0 = ones(n, 1), strict train-only standardization on every inner & outer fold):
%   1. MatrixReg     (matrix_sparsereg, nuclear norm enet/1)
%   2. Sparse-CP-GLM (kruskal_sparsereg, L1 enet/1, joint r x lam_rel grid)
%   3. Ridge-CP-GLM  (kruskal_sparsereg, L2 enet/2, joint r x lam_rel grid)
%
% Selects hyperparameters by mean inner 3-fold epoch-level val_au_roc, refits on outer_trainval,
% and saves full predictions & factors to results/v2/matlab_raw/eeg_cv{outer_k}_f{fold_idx}.mat.

if nargin < 2 || isempty(outer_k), outer_k = 5; end
if nargin < 3 || isempty(data_mat)
    data_mat = '/mnt/research/ATD/SRT-GMLM/data/eeg_adhd/v2/eeg_adhd_logpsd_15s_n4.mat';
end
if nargin < 4 || isempty(out_dir)
    out_dir = '/mnt/research/ATD/SRT-GMLM/srt_gmlm_icassp_exps/eeg_adhd/results/v2/matlab_raw';
end
if nargin < 5 || isempty(overwrite), overwrite = false; end

repo_root = '/mnt/research/ATD/SRT-GMLM';
addpath(fullfile(repo_root, 'external', 'tensor_toolbox-v3.8'));
addpath(fullfile(repo_root, 'external', 'SparseReg'));
addpath(fullfile(repo_root, 'external', 'TensorReg'));

if ~exist(out_dir, 'dir'), mkdir(out_dir); end
out_file = fullfile(out_dir, sprintf('eeg_cv%d_f%d.mat', outer_k, fold_idx));
if exist(out_file, 'file') && ~overwrite
    fprintf('[Skip] Already exists: %s\n', out_file);
    return;
end

fprintf('========================================================================\n');
fprintf('MATLAB EEG-ADHD Nested %dx3 CV | Outer Fold %d\n', outer_k, fold_idx);
fprintf('========================================================================\n');

S = load(data_mat);
X_all = double(S.X);       % (19, 893, 484)
y_all = double(S.y(:));    % (484, 1)
prefix = sprintf('cv%d_f%d', outer_k, fold_idx);

% Precompute inner 3 folds (strict train-only standardization, ddof=0 matching numpy)
inner = cell(3, 1);
for in_idx = 0:2
    itr = double(S.(sprintf('%s_in%d_train_idx', prefix, in_idx))(:));
    iva = double(S.(sprintf('%s_in%d_val_idx', prefix, in_idx))(:));
    [Xtr, Xva] = local_standardize(X_all(:, :, itr), X_all(:, :, iva));
    ytr = y_all(itr);
    yva = y_all(iva);
    Xtr_m = reshape(Xtr, [], numel(ytr))';
    G0 = reshape(Xtr_m' * (ytr - mean(ytr)) / numel(ytr), size(Xtr, 1), size(Xtr, 2));
    [Ug, Sg, Vg] = svd(G0, 'econ');
    inner{in_idx + 1} = struct( ...
        'M_tr', tensor(Xtr), ...
        'X_tr', Xtr, ...
        'X0_tr', ones(numel(ytr), 1), ...
        'y_tr', ytr, ...
        'X_va_mat', reshape(Xva, [], numel(yva))', ...
        'y_va', yva, ...
        'Ug', Ug, 'Sg', diag(Sg), 'Vg', Vg ...
    );
end

% Outer trainval & test (strictly standardized on outer trainval)
tv_idx = double(S.(sprintf('%s_trainval_idx', prefix))(:));
te_idx = double(S.(sprintf('%s_test_idx', prefix))(:));
[X_tv, X_te] = local_standardize(X_all(:, :, tv_idx), X_all(:, :, te_idx));
y_tv = y_all(tv_idx);
y_te = y_all(te_idx);
X0_tv = ones(numel(y_tv), 1);
M_tv = tensor(X_tv);
X_tv_mat = reshape(X_tv, [], numel(y_tv))';
X_te_mat = reshape(X_te, [], numel(y_te))';
G0_tv = reshape(X_tv_mat' * (y_tv - mean(y_tv)) / numel(y_tv), size(X_tv, 1), size(X_tv, 2));
[Ug_tv, Sg_tv, Vg_tv] = svd(G0_tv, 'econ');
sg_tv = diag(Sg_tv);

results = struct();
results.outer_k = outer_k;
results.fold = fold_idx;

% =========================================================================
% 1. MatrixReg (matrix_sparsereg, nuclear norm enet/1)
% =========================================================================
fprintf('\n--- [1/3] MatrixReg (matrix_sparsereg, nuclear norm) ---\n');
t0_m = tic;
lam_grid_mat = logspace(-2.5, 3.5, 18);
best_auc_m = -inf;
best_acc_m = NaN;
best_lam_m = lam_grid_mat(1);

for li = 1:numel(lam_grid_mat)
    lam = lam_grid_mat(li);
    aucs = nan(3, 1);
    accs = nan(3, 1);
    for j = 1:3
        fd = inner{j};
        try
            rng(42 + 10 * fold_idx + j);
            [b0, B_hat, ~] = matrix_sparsereg(fd.X0_tr, fd.X_tr, fd.y_tr, lam, 'binomial', ...
                'penalty', 'enet', 'penparam', 1, 'MaxIter', 400, 'TolFun', 1e-3, 'Display', 'off');
            B_f = double(full(B_hat));
            pv = local_sigmoid(b0 + fd.X_va_mat * B_f(:));
            aucs(j) = local_auc(fd.y_va, pv);
            accs(j) = mean((pv >= 0.5) == fd.y_va);
        catch
            aucs(j) = NaN;
        end
    end
    m_auc = mean(aucs, 'omitnan');
    m_acc = mean(accs, 'omitnan');
    fprintf('  lam=%8.3g | inner_val_auc=%.4f | inner_val_acc=%.4f\n', lam, m_auc, m_acc);
    if isfinite(m_auc) && m_auc > best_auc_m
        best_auc_m = m_auc;
        best_acc_m = m_acc;
        best_lam_m = lam;
    end
end

rng(42 + 100 * fold_idx);
[b0_m, B_hat_m, ~] = matrix_sparsereg(X0_tv, X_tv, y_tv, best_lam_m, 'binomial', ...
    'penalty', 'enet', 'penparam', 1, 'MaxIter', 500, 'TolFun', 1e-3, 'Display', 'off');
B_full_m = double(full(B_hat_m));
[Um, Sm, Vm] = svd(B_full_m, 'econ');
eff_r_m = max(1, sum(diag(Sm) > 1e-4));
dt_m = toc(t0_m);

results.MatrixReg = struct( ...
    'model_name', 'MatrixReg', ...
    'n_trials', numel(lam_grid_mat), ...
    'rank', eff_r_m, ...
    'best_lda', best_lam_m, ...
    'inner_cv_val_ep_au_roc', best_auc_m, ...
    'inner_cv_val_ep_accuracy', best_acc_m, ...
    'time', dt_m, ...
    'b0', b0_m, ...
    'B_hat', B_full_m, ...
    'U_1', Um(:, 1:eff_r_m), ...
    'U_2', Vm(:, 1:eff_r_m), ...
    'train_prob', local_sigmoid(b0_m + X_tv_mat * B_full_m(:)), ...
    'test_prob', local_sigmoid(b0_m + X_te_mat * B_full_m(:)) ...
);
fprintf('  -> Best MatrixReg: lam=%.3g, eff_rank=%d, inner_auc=%.4f, test_auc=%.4f (%.1fs)\n', ...
    best_lam_m, eff_r_m, best_auc_m, local_auc(y_te, results.MatrixReg.test_prob), dt_m);

% =========================================================================
% 2. Sparse-CP-GLM (kruskal_sparsereg, L1 enet/1, joint r x lam_rel grid)
% =========================================================================
fprintf('\n--- [2/3] Sparse-CP-GLM (kruskal_sparsereg, L1 enet/1, joint grid) ---\n');
t0_s = tic;
ranks_grid = [1, 2, 3, 4, 5, 6, 8, 10];
lam_rel_l1 = [2e-4, 5e-4, 1e-3, 3e-3, 1e-2, 3e-2, 6e-2, 1.5e-1, 3e-1];
best_auc_s = -inf;
best_acc_s = NaN;
best_r_s = 2;
best_lr_s = 1e-2;

for ri = 1:numel(ranks_grid)
    r = ranks_grid(ri);
    for li = 1:numel(lam_rel_l1)
        lr = lam_rel_l1(li);
        aucs = nan(3, 1);
        accs = nan(3, 1);
        for j = 1:3
            fd = inner{j};
            try
                rng(42 + 10 * fold_idx + j);
                B0_kt = ktensor(fd.Sg(1:r), {fd.Ug(:, 1:r), fd.Vg(:, 1:r)});
                [b0, Bk, ~] = kruskal_sparsereg(fd.X0_tr, fd.M_tr, fd.y_tr, r, 'binomial', ...
                    lr * numel(fd.y_tr), 'enet', 1, 'B0', B0_kt, ...
                    'PenaltyMaxIter', 50, 'PenaltyTolFun', 1e-3, 'Display', 'off');
                Bf = double(full(Bk));
                pv = local_sigmoid(b0 + fd.X_va_mat * Bf(:));
                aucs(j) = local_auc(fd.y_va, pv);
                accs(j) = mean((pv >= 0.5) == fd.y_va);
            catch
                aucs(j) = NaN;
            end
        end
        m_auc = mean(aucs, 'omitnan');
        m_acc = mean(accs, 'omitnan');
        if isfinite(m_auc) && m_auc > best_auc_s
            best_auc_s = m_auc;
            best_acc_s = m_acc;
            best_r_s = r;
            best_lr_s = lr;
        end
    end
end

rng(42 + 100 * fold_idx);
B0_tv_s = ktensor(sg_tv(1:best_r_s), {Ug_tv(:, 1:best_r_s), Vg_tv(:, 1:best_r_s)});
[b0_s, Bk_s, ~] = kruskal_sparsereg(X0_tv, M_tv, y_tv, best_r_s, 'binomial', ...
    best_lr_s * numel(y_tv), 'enet', 1, 'B0', B0_tv_s, ...
    'PenaltyMaxIter', 80, 'PenaltyTolFun', 1e-4, 'Display', 'off');
Bf_s = double(full(Bk_s));
dt_s = toc(t0_s);

results.Sparse_CP_GLM = struct( ...
    'model_name', 'Sparse-CP-GLM', ...
    'n_trials', numel(ranks_grid) * numel(lam_rel_l1), ...
    'rank', best_r_s, ...
    'best_lda', best_lr_s, ...
    'inner_cv_val_ep_au_roc', best_auc_s, ...
    'inner_cv_val_ep_accuracy', best_acc_s, ...
    'time', dt_s, ...
    'b0', b0_s, ...
    'B_hat', Bf_s, ...
    'U_1', double(Bk_s.U{1}), ...
    'U_2', double(Bk_s.U{2}), ...
    'train_prob', local_sigmoid(b0_s + X_tv_mat * Bf_s(:)), ...
    'test_prob', local_sigmoid(b0_s + X_te_mat * Bf_s(:)) ...
);
fprintf('  -> Best Sparse-CP-GLM: r=%d, lam_rel=%.3g, inner_auc=%.4f, test_auc=%.4f (%.1fs)\n', ...
    best_r_s, best_lr_s, best_auc_s, local_auc(y_te, results.Sparse_CP_GLM.test_prob), dt_s);

% =========================================================================
% 3. Ridge-CP-GLM (kruskal_sparsereg, L2 enet/2, joint r x lam_rel grid)
% =========================================================================
fprintf('\n--- [3/3] Ridge-CP-GLM (kruskal_sparsereg, L2 enet/2, joint grid) ---\n');
t0_r = tic;
lam_rel_l2 = [2e-4, 1e-3, 1e-2, 5e-2, 2e-1, 1.0, 5.0, 20.0];
best_auc_r = -inf;
best_acc_r = NaN;
best_r_r = 2;
best_lr_r = 1e-2;

for ri = 1:numel(ranks_grid)
    r = ranks_grid(ri);
    for li = 1:numel(lam_rel_l2)
        lr = lam_rel_l2(li);
        aucs = nan(3, 1);
        accs = nan(3, 1);
        for j = 1:3
            fd = inner{j};
            try
                rng(42 + 10 * fold_idx + j);
                B0_kt = ktensor(fd.Sg(1:r), {fd.Ug(:, 1:r), fd.Vg(:, 1:r)});
                [b0, Bk, ~] = kruskal_sparsereg(fd.X0_tr, fd.M_tr, fd.y_tr, r, 'binomial', ...
                    lr * numel(fd.y_tr), 'enet', 2, 'B0', B0_kt, ...
                    'PenaltyMaxIter', 40, 'PenaltyTolFun', 1e-3, 'Display', 'off');
                Bf = double(full(Bk));
                pv = local_sigmoid(b0 + fd.X_va_mat * Bf(:));
                aucs(j) = local_auc(fd.y_va, pv);
                accs(j) = mean((pv >= 0.5) == fd.y_va);
            catch
                aucs(j) = NaN;
            end
        end
        m_auc = mean(aucs, 'omitnan');
        m_acc = mean(accs, 'omitnan');
        if isfinite(m_auc) && m_auc > best_auc_r
            best_auc_r = m_auc;
            best_acc_r = m_acc;
            best_r_r = r;
            best_lr_r = lr;
        end
    end
end

rng(42 + 100 * fold_idx);
B0_tv_r = ktensor(sg_tv(1:best_r_r), {Ug_tv(:, 1:best_r_r), Vg_tv(:, 1:best_r_r)});
[b0_r, Bk_r, ~] = kruskal_sparsereg(X0_tv, M_tv, y_tv, best_r_r, 'binomial', ...
    best_lr_r * numel(y_tv), 'enet', 2, 'B0', B0_tv_r, ...
    'PenaltyMaxIter', 60, 'PenaltyTolFun', 1e-4, 'Display', 'off');
Bf_r = double(full(Bk_r));
dt_r = toc(t0_r);

results.Ridge_CP_GLM = struct( ...
    'model_name', 'Ridge-CP-GLM', ...
    'n_trials', numel(ranks_grid) * numel(lam_rel_l2), ...
    'rank', best_r_r, ...
    'best_lda', best_lr_r, ...
    'inner_cv_val_ep_au_roc', best_auc_r, ...
    'inner_cv_val_ep_accuracy', best_acc_r, ...
    'time', dt_r, ...
    'b0', b0_r, ...
    'B_hat', Bf_r, ...
    'U_1', double(Bk_r.U{1}), ...
    'U_2', double(Bk_r.U{2}), ...
    'train_prob', local_sigmoid(b0_r + X_tv_mat * Bf_r(:)), ...
    'test_prob', local_sigmoid(b0_r + X_te_mat * Bf_r(:)) ...
);
fprintf('  -> Best Ridge-CP-GLM: r=%d, lam_rel=%.3g, inner_auc=%.4f, test_auc=%.4f (%.1fs)\n', ...
    best_r_r, best_lr_r, best_auc_r, local_auc(y_te, results.Ridge_CP_GLM.test_prob), dt_r);

save(out_file, 'results', '-v7');
fprintf('\n[Saved] %s\n', out_file);
end

function [X_tr_s, X_ev_s] = local_standardize(X_tr, X_ev)
    mu = mean(X_tr, 3);
    sd = std(X_tr, 1, 3);
    sd(sd <= 1e-12) = 1.0;
    X_tr_s = (X_tr - mu) ./ sd;
    X_ev_s = (X_ev - mu) ./ sd;
end

function p = local_sigmoid(eta)
    p = 1 ./ (1 + exp(-max(min(eta, 35), -35)));
end

function auc = local_auc(yt, prob)
    yt = yt(:);
    prob = prob(:);
    if isempty(yt(yt == 1)) || isempty(yt(yt == 0)) || any(~isfinite(prob))
        auc = NaN;
        return;
    end
    [~, ~, ~, auc] = perfcurve(yt, prob, 1);
end
