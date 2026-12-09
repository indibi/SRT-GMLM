function run_tensorreg_eg1(data_dir, out_dir, cardinality, seed, n_train_list, opts)
% RUN_TENSORREG_EG1 Run CP-GLM, Sparse-CP-GLM, and TuckerReg on pre-generated eg1 .mat data.
%
% Inputs:
%   data_dir     : Path to data/synthetic/eg1 directory
%   out_dir      : Output directory for per-(c, seed, n_train) raw .mat result files
%   cardinality  : Sparsity cardinality (4, 8, or 16)
%   seed         : Trial seed (e.g. 1, 10, 20, ...)
%   n_train_list : Vector of training sample sizes, e.g. [400, 800, 1600, 3200]
%   opts         : Optional struct overriding defaults:
%                    .selection_metric ('val_au_roc' | 'val_score' | 'val_loss')
%                    .cp_ranks         (default [1 2 3 4 5 6 8 10])
%                    .tucker_ranks     (default [1 2 3 4 5], isotropic [k k k])
%                    .lambda_rel_grid  (default logspace(-3.5, -1.3, 12), multiplied by n_tr)
%                    .pentype          (default 'enet')
%                    .penparam         (default 1, i.e. Lasso)
%                    .cp_max_iter      (default 100)
%                    .cp_tol_fun       (default 1e-4)
%                    .cp_replicates    (default 5)
%                    .sp_max_iter      (default 50)
%                    .sp_tol_fun       (default 1e-3)
%                    .tk_max_iter      (default 100)
%                    .tk_tol_fun       (default 1e-4)
%                    .tk_replicates    (default 5)
%                    .models           (default {'CP-GLM', 'Sparse-CP-GLM', 'TuckerReg'})
%                    .overwrite        (default false)

if nargin < 6 || isempty(opts)
    opts = struct();
end

% Resolve paths to external toolboxes relative to this script
this_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(fileparts(fileparts(this_dir)));
ext_dir = fullfile(repo_root, 'external');
addpath(fullfile(ext_dir, 'tensor_toolbox-v3.8'));
addpath(fullfile(ext_dir, 'SparseReg'));
addpath(fullfile(ext_dir, 'TensorReg'));

% Defaults
sel_metric      = get_opt(opts, 'selection_metric', 'val_au_roc');
cp_ranks        = get_opt(opts, 'cp_ranks',         [1, 2, 3, 4, 5, 6, 8, 10]);
tucker_ranks    = get_opt(opts, 'tucker_ranks',     [1, 2, 3, 4, 5]);
lambda_rel_grid = get_opt(opts, 'lambda_rel_grid',  logspace(-3.5, -1.3, 12));
pentype         = get_opt(opts, 'pentype',          'enet');
penparam        = get_opt(opts, 'penparam',         1);
cp_max_iter     = get_opt(opts, 'cp_max_iter',      100);
cp_tol_fun      = get_opt(opts, 'cp_tol_fun',       1e-4);
cp_replicates   = get_opt(opts, 'cp_replicates',    5);
sp_max_iter     = get_opt(opts, 'sp_max_iter',      50);
sp_tol_fun      = get_opt(opts, 'sp_tol_fun',       1e-3);
tk_max_iter     = get_opt(opts, 'tk_max_iter',      100);
tk_tol_fun      = get_opt(opts, 'tk_tol_fun',       1e-4);
tk_replicates   = get_opt(opts, 'tk_replicates',    5);
models_to_run   = get_opt(opts, 'models',           {'CP-GLM', 'Sparse-CP-GLM', 'TuckerReg'});
overwrite       = get_opt(opts, 'overwrite',        false);

if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

% Check if all requested n_train files already exist before loading 866MB predictors
need_any = false;
for idx = 1:numel(n_train_list)
    out_file = fullfile(out_dir, sprintf('eg1_c%d_s%d_n%d.mat', cardinality, seed, n_train_list(idx)));
    if overwrite || ~exist(out_file, 'file')
        need_any = true;
        break;
    end
end
if ~need_any
    fprintf('[Skip] All requested n_train outputs exist for c=%d, seed=%d.\n', cardinality, seed);
    return;
end

pred_path = fullfile(data_dir, 'predictors', sprintf('X_seed%d.mat', seed));
task_path = fullfile(data_dir, 'tasks',      sprintf('eg1_c%d_seed%d.mat', cardinality, seed));
fprintf('Loading predictors: %s\n', pred_path);
pred_s = load(pred_path);
fprintf('Loading task:       %s\n', task_path);
task_s = load(task_path);

X_pool = pred_s.X_train_pool; % [p1, p2, p3, max_n_train]
M_test = pred_s.X_test;       % [p1, p2, p3, n_test]
y_pool = double(task_s.y_train_pool(:));
y_test = double(task_s.y_test(:));
dims   = double(task_s.dims(:)');
max_p  = max(dims);

for idx = 1:numel(n_train_list)
    n_train = double(n_train_list(idx));
    out_file = fullfile(out_dir, sprintf('eg1_c%d_s%d_n%d.mat', cardinality, seed, n_train));
    if ~overwrite && exist(out_file, 'file')
        fprintf('[Skip] %s already exists.\n', out_file);
        continue;
    end

    tr_idx = double(task_s.(sprintf('train_idx_n%d', n_train))(:));
    va_idx = double(task_s.(sprintf('val_idx_n%d', n_train))(:));
    n_tr   = numel(tr_idx);
    n_val  = numel(va_idx);

    M_tr  = X_pool(:, :, :, tr_idx);
    y_tr  = y_pool(tr_idx);
    M_val = X_pool(:, :, :, va_idx);
    y_val = y_pool(va_idx);
    X0_tr = ones(n_tr, 1);

    fprintf('\n====================================================================\n');
    fprintf('c=%d | seed=%d | n_train=%d (n_tr=%d, n_val=%d) | metric=%s\n', ...
        cardinality, seed, n_train, n_tr, n_val, sel_metric);
    fprintf('====================================================================\n');

    results = struct();
    results.seed             = seed;
    results.cardinality      = cardinality;
    results.n_train          = n_train;
    results.n_tr             = n_tr;
    results.n_val            = n_val;
    results.selection_metric = sel_metric;

    % =========================================================================
    % 1. CP-GLM (kruskal_reg) — Grid search over CP rank r
    % =========================================================================
    best_cp_ktensor = [];
    best_cp_r       = NaN;
    if any(strcmp(models_to_run, 'CP-GLM')) || any(strcmp(models_to_run, 'Sparse-CP-GLM'))
        fprintf('[CP-GLM] Sweeping CP ranks: %s\n', mat2str(cp_ranks));
        t_start = tic;
        best_val = init_best(sel_metric);
        best_beta0 = NaN;
        rank_times = nan(1, numel(cp_ranks));
        rank_vals  = nan(1, numel(cp_ranks));

        for ri = 1:numel(cp_ranks)
            r = cp_ranks(ri);
            if n_tr < r * max_p
                fprintf('  r=%d skipped (n_tr=%d < r*max_p=%d)\n', r, n_tr, r * max_p);
                continue;
            end
            rng(seed * 1000 + r, 'twister');
            t_r = tic;
            try
                [b0, b_kt] = kruskal_reg(X0_tr, M_tr, y_tr, r, 'binomial', ...
                    'MaxIter', cp_max_iter, 'TolFun', cp_tol_fun, ...
                    'Replicates', cp_replicates, 'Display', 'off');
                dt = toc(t_r);
                rank_times(ri) = dt;
                B_full = double(b_kt);
                val_m = eval_preds(b0, B_full, M_val, y_val);
                v = val_m.(sel_metric);
                rank_vals(ri) = v;
                fprintf('  r=%2d: %s=%.4f, val_acc=%.4f, val_loss=%.4f (%.2fs)\n', ...
                    r, sel_metric, v, val_m.val_score, val_m.val_loss, dt);
                if is_better(v, best_val, sel_metric)
                    best_val        = v;
                    best_cp_r       = r;
                    best_beta0      = b0;
                    best_cp_ktensor = b_kt;
                end
            catch ME
                rank_times(ri) = toc(t_r);
                fprintf('  r=%2d FAILED: %s\n', r, ME.message);
            end
        end

        total_cp_time = toc(t_start);
        if ~isempty(best_cp_ktensor)
            B_best = double(best_cp_ktensor);
            results.CP_GLM = pack_model_result('CP-GLM', best_beta0, B_best, ...
                best_cp_ktensor.U, M_tr, y_tr, M_val, y_val, M_test, y_test, ...
                total_cp_time, best_cp_r, [NaN NaN NaN], 0.0);
            results.CP_GLM.rank_grid  = cp_ranks;
            results.CP_GLM.rank_times = rank_times;
            results.CP_GLM.rank_vals  = rank_vals;
            fprintf('  -> Best CP-GLM: r=%d, %s=%.4f, total=%.2fs\n', ...
                best_cp_r, sel_metric, best_val, total_cp_time);
        end
    end

    % =========================================================================
    % 2. Sparse-CP-GLM (kruskal_sparsereg) — Inherits r* & warm-start B0
    % =========================================================================
    if any(strcmp(models_to_run, 'Sparse-CP-GLM')) && ~isempty(best_cp_ktensor)
        lambda_grid = n_tr * lambda_rel_grid;
        fprintf('[Sparse-CP-GLM] r=%d, penalty=%s(%.2g), %d lambda values in [%.4g, %.4g]\n', ...
            best_cp_r, pentype, penparam, numel(lambda_grid), min(lambda_grid), max(lambda_grid));
        t_start = tic;
        best_val     = init_best(sel_metric);
        best_beta0   = NaN;
        best_kt      = [];
        best_lda     = NaN;
        best_lda_rel = NaN;
        lda_times    = nan(1, numel(lambda_grid));
        lda_vals     = nan(1, numel(lambda_grid));
        warm_B0      = best_cp_ktensor;

        for li = 1:numel(lambda_grid)
            lda = lambda_grid(li);
            rng(seed * 2000 + li, 'twister');
            t_l = tic;
            try
                [b0, b_kt] = kruskal_sparsereg(X0_tr, M_tr, y_tr, best_cp_r, 'binomial', ...
                    lda, pentype, penparam, ...
                    'B0', warm_B0, ...
                    'PenaltyMaxIter', sp_max_iter, ...
                    'PenaltyTolFun', sp_tol_fun, ...
                    'Display', 'off');
                dt = toc(t_l);
                lda_times(li) = dt;
                B_full = double(b_kt);
                val_m = eval_preds(b0, B_full, M_val, y_val);
                v = val_m.(sel_metric);
                lda_vals(li) = v;
                nnz_u1 = mean(abs(b_kt.U{1}(:)) >= 1e-3);
                nnz_u2 = mean(abs(b_kt.U{2}(:)) >= 1e-3);
                fprintf('  lda=%.4g (rel=%.2g): %s=%.4f, val_acc=%.4f, U1/U2_nnz=%.2f/%.2f (%.2fs)\n', ...
                    lda, lambda_rel_grid(li), sel_metric, v, val_m.val_score, nnz_u1, nnz_u2, dt);
                if is_better(v, best_val, sel_metric)
                    best_val     = v;
                    best_beta0   = b0;
                    best_kt      = b_kt;
                    best_lda     = lda;
                    best_lda_rel = lambda_rel_grid(li);
                end
            catch ME
                lda_times(li) = toc(t_l);
                fprintf('  lda=%.4g FAILED: %s\n', lda, ME.message);
            end
        end

        total_sp_time = toc(t_start);
        if ~isempty(best_kt)
            B_best = double(best_kt);
            results.Sparse_CP_GLM = pack_model_result('Sparse-CP-GLM', best_beta0, B_best, ...
                best_kt.U, M_tr, y_tr, M_val, y_val, M_test, y_test, ...
                total_sp_time, best_cp_r, [NaN NaN NaN], best_lda);
            results.Sparse_CP_GLM.best_lambda_rel = best_lda_rel;
            results.Sparse_CP_GLM.lambda_grid     = lambda_grid;
            results.Sparse_CP_GLM.lambda_rel_grid = lambda_rel_grid;
            results.Sparse_CP_GLM.lambda_times    = lda_times;
            results.Sparse_CP_GLM.lambda_vals     = lda_vals;
            fprintf('  -> Best Sparse-CP-GLM: r=%d, lda=%.4g (rel=%.2g), %s=%.4f, total=%.2fs\n', ...
                best_cp_r, best_lda, best_lda_rel, sel_metric, best_val, total_sp_time);
        end
    end

    % =========================================================================
    % 3. TuckerReg (tucker_reg) — Isotropic Tucker rank grid [k, k, k]
    % =========================================================================
    if any(strcmp(models_to_run, 'TuckerReg'))
        fprintf('[TuckerReg] Sweeping isotropic Tucker ranks k in %s\n', mat2str(tucker_ranks));
        t_start = tic;
        best_val     = init_best(sel_metric);
        best_beta0   = NaN;
        best_tt      = [];
        best_tk_rank = [NaN NaN NaN];
        tk_times     = nan(1, numel(tucker_ranks));
        tk_vals      = nan(1, numel(tucker_ranks));

        for ti = 1:numel(tucker_ranks)
            k = tucker_ranks(ti);
            rk = [k, k, k];
            if n_tr < max(rk .* dims) || n_tr < prod(rk)
                fprintf('  r=[%d %d %d] skipped (n_tr=%d too small)\n', k, k, k, n_tr);
                continue;
            end
            rng(seed * 3000 + k, 'twister');
            t_k = tic;
            try
                [b0, b_tt] = tucker_reg(X0_tr, M_tr, y_tr, rk, 'binomial', ...
                    'MaxIter', tk_max_iter, 'TolFun', tk_tol_fun, ...
                    'Replicates', tk_replicates, 'Display', 'off');
                dt = toc(t_k);
                tk_times(ti) = dt;
                B_full = double(b_tt);
                val_m = eval_preds(b0, B_full, M_val, y_val);
                v = val_m.(sel_metric);
                tk_vals(ti) = v;
                fprintf('  r=[%d %d %d]: %s=%.4f, val_acc=%.4f, val_loss=%.4f (%.2fs)\n', ...
                    k, k, k, sel_metric, v, val_m.val_score, val_m.val_loss, dt);
                if is_better(v, best_val, sel_metric)
                    best_val     = v;
                    best_beta0   = b0;
                    best_tt      = b_tt;
                    best_tk_rank = rk;
                end
            catch ME
                tk_times(ti) = toc(t_k);
                fprintf('  r=[%d %d %d] FAILED: %s\n', k, k, k, ME.message);
            end
        end

        total_tk_time = toc(t_start);
        if ~isempty(best_tt)
            B_best = double(best_tt);
            results.TuckerReg = pack_model_result('TuckerReg', best_beta0, B_best, ...
                best_tt.U, M_tr, y_tr, M_val, y_val, M_test, y_test, ...
                total_tk_time, NaN, best_tk_rank, 0.0);
            results.TuckerReg.rank_grid  = tucker_ranks;
            results.TuckerReg.rank_times = tk_times;
            results.TuckerReg.rank_vals  = tk_vals;
            fprintf('  -> Best TuckerReg: r=[%d %d %d], %s=%.4f, total=%.2fs\n', ...
                best_tk_rank(1), best_tk_rank(2), best_tk_rank(3), sel_metric, best_val, total_tk_time);
        end
    end

    save(out_file, 'results', '-v7');
    fprintf('[Saved] %s\n', out_file);
end

end

% =========================================================================
% Helper functions
% =========================================================================

function v = get_opt(s, field, default_val)
if isfield(s, field) && ~isempty(s.(field))
    v = s.(field);
else
    v = default_val;
end
end

function b = init_best(sel_metric)
if strcmp(sel_metric, 'val_loss')
    b = inf;
else
    b = -inf;
end
end

function ok = is_better(cand, best, sel_metric)
if ~isfinite(cand)
    ok = false;
    return;
end
if ~isfinite(best)
    ok = true;
    return;
end
if strcmp(sel_metric, 'val_loss')
    ok = cand < best;
else
    ok = cand > best;
end
end

function prob = predict_logistic_prob(beta0, B_full, M)
n_samp = size(M, ndims(M));
M_mat  = reshape(M, [], n_samp);
eta    = double(beta0) + (M_mat' * B_full(:));
prob   = 1 ./ (1 + exp(-max(min(eta, 500), -500)));
end

function auc_val = fast_auroc(y_true, scores)
y = double(y_true(:) >= 0.5);
s = double(scores(:));
n_pos = sum(y == 1);
n_neg = sum(y == 0);
if n_pos == 0 || n_neg == 0 || any(~isfinite(s))
    auc_val = NaN;
    return;
end
% Exact Mann-Whitney U with mid-ranks for ties
[s_sorted, order] = sort(s);
y_sorted = y(order);
n = numel(s_sorted);
ranks = zeros(n, 1);
i = 1;
while i <= n
    j = i;
    while j < n && s_sorted(j + 1) == s_sorted(i)
        j = j + 1;
    end
    ranks(i:j) = 0.5 * (i + j);
    i = j + 1;
end
sum_pos_ranks = sum(ranks(y_sorted == 1));
auc_val = (sum_pos_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg);
end

function m = eval_preds(beta0, B_full, M_val, y_val)
prob = predict_logistic_prob(beta0, B_full, M_val);
p_clip = min(max(prob, 1e-12), 1 - 1e-12);
m.val_score  = mean(double(prob >= 0.5) == double(y_val >= 0.5));
m.val_loss   = -mean(y_val .* log(p_clip) + (1 - y_val) .* log(1 - p_clip));
m.val_au_roc = fast_auroc(y_val, prob);
end

function s = pack_model_result(model_name, beta0, B_hat, U_cell, ...
        M_tr, y_tr, M_val, y_val, M_test, y_test, elapsed, cp_rank, tk_ranks, best_lda)
s = struct();
s.model_name = model_name;
s.beta0      = double(beta0);
s.B_hat      = double(B_hat);
s.U_1        = double(U_cell{1});
s.U_2        = double(U_cell{2});
s.U_3        = double(U_cell{3});
s.train_prob = predict_logistic_prob(beta0, B_hat, M_tr);
s.val_prob   = predict_logistic_prob(beta0, B_hat, M_val);
s.test_prob  = predict_logistic_prob(beta0, B_hat, M_test);
s.time       = double(elapsed);
s.cp_rank    = double(cp_rank);
s.rank_1     = double(tk_ranks(1));
s.rank_2     = double(tk_ranks(2));
s.rank_3     = double(tk_ranks(3));
s.best_lda   = double(best_lda);
end
