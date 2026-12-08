"""Data generation and TuckerRegressorBCD model builder utilities for synthetic experiments."""

import numpy as np
import omegaconf as oc
from omegaconf import OmegaConf
import torch

from t_regs.models.regression.tucker_nn_bcd import TuckerRegressorBCD
from t_regs.models.regression.tucker_nn_bcd import TuckerRegressorBCD as TuckerRegressorBCDV5
from t_regs.models.regression.tucker_nn_regressor import TuckerRegressor
from t_regs.synthetic_data.generate_lr_data import (
    generate_low_rank_data,
    generate_sparse_low_tucker_rank_tensor,
)
from t_regs.synthetic_data.regression import (
    generate_tensor_regression_predictors,
    generate_tensor_regression_response,
)


def fit_and_evaluate(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_cfg: oc.DictConfig,
        device: str,
        ):
    OmegaConf.update(model_cfg, 'device', device)
    model = get_model(model_cfg, device)
    X_train = X_train.to(device=device) # torch.tensor(X_train, dtype=torch.double, device=device)
    y_train = y_train.to(device=device) # torch.tensor(y_train, dtype=torch.double, device=device)
    X_val = X_val.to(device=device) # torch.tensor(X_val, dtype=torch.double, device=device)
    y_val = y_val.to(device=device) # torch.tensor(y_val, dtype=torch.double, device=device)

    model.fit(
        X_train, y_train,
        X_val=X_val, y_val=y_val
        )

    return {
        'train_score': model.log['iterations']['train_score'][-1],
        'val_score': model.log['iterations']['val_score'][-1]
    }

def get_model(
    model_cfg: oc.DictConfig,
    device='cuda' if torch.cuda.is_available() else 'cpu'
    ) -> TuckerRegressorBCD:
    model_cfg = model_cfg.copy()
    model_cfg.device = device
    model_cfg = OmegaConf.to_object(model_cfg)
    # regressor_cfg = OmegaConf.to_object(model_cfg.regressor)
    regressor_cfg = model_cfg['regressor']
    regressor = TuckerRegressor(**regressor_cfg)

    return TuckerRegressorBCD(
        regressor,
        tau = model_cfg['tau'],
        ldas = model_cfg['ldas'],
        lda_core = model_cfg['lda_core'],
        thetas = model_cfg['thetas'],
        Ds = model_cfg['Ds'],
        Ls = model_cfg['Ls'],
        subproblem_solvers = model_cfg['subproblem_solvers'],
        dataloader_cfg = model_cfg['dataloader_cfg'],
        main_algorithm = model_cfg['main_algorithm'],
        verbosity = model_cfg['verbosity'],
        init_with_hosvd_of_grad = model_cfg['init_with_hosvd_of_grad'],
        max_it = model_cfg['max_it'],
        max_time = model_cfg['max_time'],
        min_gradient_norm = model_cfg['min_gradient_norm'],
        device = device,
    )

def get_model_v5(
    model_cfg: oc.DictConfig,
    device='cuda' if torch.cuda.is_available() else 'cpu'
) -> TuckerRegressorBCDV5:
    model_cfg = model_cfg.copy()
    model_cfg.device = device
    model_dict = OmegaConf.to_object(model_cfg)
    regressor_cfg = model_dict['regressor']
    regressor = TuckerRegressor(**regressor_cfg)

    return TuckerRegressorBCDV5(
        tucker_regressor=regressor,
        tau=model_dict.get('tau', 0.0),
        ldas=model_dict.get('ldas', [0.0] * regressor.covariant_degree),
        thetas=model_dict.get('thetas', [0.0] * regressor.covariant_degree),
        Ds=model_dict.get('Ds', None),
        Ls=model_dict.get('Ls', None),
        min_gradient_norm=model_dict.get('min_gradient_norm', 1e-5),
        max_it=model_dict.get('max_it', 100),
        max_time=model_dict.get('max_time', None),
        subproblem_solvers=model_dict.get('subproblem_solvers', None),
        lbfgs_config=model_dict.get('lbfgs_config', {
            'max_iter': 500,
            'tolerance_grad': 1e-8,
            'tolerance_change': 1e-9,
            'line_search_fn': 'strong_wolfe',
        }),
        verbosity=model_dict.get('verbosity', 0),
        log_verbosity=model_dict.get('log_verbosity', 1),
        dataloader_cfg=model_dict.get('dataloader_cfg', None),
        init_with_hosvd_of_grad=model_dict.get('init_with_hosvd_of_grad', False),
        init_with_lbfgs_full_glm=model_dict.get('init_with_lbfgs_full_glm', True),
        transform_covariates=model_dict.get('transform_covariates', True),
        device=device,
    )

def get_data(data_cfg: oc.DictConfig) -> dict[str, np.ndarray]:
    tensor_type = data_cfg.tensor_type
    n_test = OmegaConf.select(data_cfg, 'n_test', default=0)
    n_val = OmegaConf.select(data_cfg, 'n_val', default=0)
    n_samples = OmegaConf.select(data_cfg, 'n_samples',
        default=data_cfg.n_train + n_test + n_val
        )
    dims = data_cfg.dims
    seed = data_cfg.seed

    if tensor_type == 'low_tucker_rank':
        B_gt, C_gt, Us_gt = generate_low_rank_data(
            dim=dims,
            ranks=data_cfg.ranks,
            seed=seed,
            return_factors=True,
            )
    elif tensor_type == 'sparse_low_tucker_rank':
        B_gt, C_gt, Us_gt = generate_sparse_low_tucker_rank_tensor(
            dims=dims,
            ranks=data_cfg.ranks,
            cardinalities=data_cfg.cardinalities,
            expanded=data_cfg.expanded,
            seed=seed,
            return_factors=True,
        )
    elif tensor_type == 'smooth_low_tucker_rank':
        raise NotImplementedError(
            "Smooth low Tucker rank tensor generation is not implemented yet."
            )
    else:
        raise ValueError(f"Unknown tensor type {tensor_type}.")
    X = generate_tensor_regression_predictors(
        dims = dims,
        n_samples=n_samples,
        seed=seed,
    )
    y,_ = generate_tensor_regression_response(
        X=X,
        B=B_gt,
        noise_type=None,
        regression_type=data_cfg.regression_type,
        seed=seed,
    )
    X = torch.tensor(X, dtype=torch.double, device='cpu')
    y = torch.tensor(y, dtype=torch.double, device='cpu')
    B_gt = torch.tensor(B_gt, dtype=torch.double, device='cpu')
    n_train = n_samples - (n_val + n_test)
    X_val = None
    y_val = None
    X_test = None
    y_test = None
    if n_val + n_test > 0:
        if n_val > 0:
            X_val = X[n_train:n_train+n_val]
            y_val = y[n_train:n_train+n_val]
        if n_test > 0:
            X_test = X[n_train+n_val:]
            y_test = y[n_train+n_val:]
        X = X[:n_train]
        y = y[:n_train]
    return {
        'B_gt': B_gt,
        'C_gt': C_gt,
        'Us_gt': Us_gt,
        'X': X,
        'y': y,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
    }

