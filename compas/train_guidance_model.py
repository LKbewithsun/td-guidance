import os
import json
import random
import numpy as np
from datetime import datetime
from time import time, sleep
import warnings
from tqdm import tqdm

import torch
from torch.nn.functional import l1_loss, mse_loss, softplus
from torch import optim, Tensor, linspace

from edm.egnn_predictor.models import EGNN_predictor
from edm.equivariant_diffusion.utils import (
    remove_mean_with_mask,
    assert_correctly_masked,
    assert_mean_zero_with_mask,
)

from data.aromatic_dataloader import create_data_loaders, AromaticDataset
from models_edm import get_model, MyDataParallel
from cond_prediction.prediction_args import PredictionArgs
from utils.args_edm import Args_EDM

warnings.simplefilter(action="ignore", category=FutureWarning)

eps = 1e-6

SCALAR_REG_TYPES = {"scalar_expr", "td"}


def positive_head(u):
    return softplus(u) + 1e-6


def compute_exp_reward(y, args):
    y_raw = y * args.ys_std.to(y.device) + args.ys_mean.to(y.device)
    J = 3 * y_raw[:, 1] + y_raw[:, 3] - y_raw[:, 4]
    J_tilde = (J - args.j_min) / (args.j_max - args.j_min)
    return torch.exp(-J_tilde)


def sample_transition_pair(xh, node_mask, edm_model, t_low, dt):
    gamma_low = edm_model.inflate_batch_array(edm_model.gamma(t_low), xh).to(xh.device)
    alpha_low = edm_model.alpha(gamma_low, xh)
    sigma_low = edm_model.sigma(gamma_low, xh)
    eps1 = edm_model.sample_combined_position_feature_noise(
        n_samples=xh.size(0), n_nodes=xh.size(1), node_mask=node_mask
    )
    z_low = alpha_low * xh + sigma_low * eps1

    t_high = t_low + dt
    gamma_high = edm_model.inflate_batch_array(
        edm_model.gamma(t_high), xh
    ).to(xh.device)
    _, sigma_high_given_low, alpha_high_given_low = edm_model.sigma_and_alpha_t_given_s(
        gamma_high, gamma_low, xh
    )
    eps2 = edm_model.sample_combined_position_feature_noise(
        n_samples=xh.size(0), n_nodes=xh.size(1), node_mask=node_mask
    )
    z_high = alpha_high_given_low * z_low + sigma_high_given_low * eps2

    return z_low, z_high


def args_dict_for_json(args_dict):
    serializable = {}
    for key, value in args_dict.items():
        if isinstance(value, torch.Tensor):
            serializable[key] = value.cpu().tolist()
        elif isinstance(value, torch.device):
            serializable[key] = str(value)
        else:
            serializable[key] = value
    return serializable


def get_model_size(model):
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_all_mb = (param_size + buffer_size) / 1024**3

    print("model size: {:.3f} GB".format(size_all_mb))


def sample_noisy_data(xh, node_mask, edge_mask, edm_model, t):
    """
    Sample noisy data at noise scale t.
    """

    gamma_t = edm_model.inflate_batch_array(edm_model.gamma(t), xh).to(xh.device)
    alpha_t = edm_model.alpha(gamma_t, xh)
    sigma_t = edm_model.sigma(gamma_t, xh)
    eps = edm_model.sample_combined_position_feature_noise(
        n_samples=xh.size(0), n_nodes=xh.size(1), node_mask=node_mask
    )
    z_t = alpha_t * xh + sigma_t * eps

    # print("\n\nNoise function shapes", gamma_t.shape, alpha_t.shape, sigma_t.shape, eps.shape, z_t.shape)
    return z_t, node_mask, edge_mask


def compute_loss(
    loss_fn,
    pred,
    target,
) -> Tensor:
    # use Gaussian likelihood loss

    if pred.isnan().any() or pred.isinf().any():
        print("NLL loss is NaN or inf")
        loss = torch.tensor(float("nan"))

    else:
        pred_mean = pred[:, : pred_args.num_targets]
        pred_vars = pred[:, pred_args.num_targets :]
        pred_vars = softplus(pred_vars)

        loss = loss_fn(pred_mean, target, pred_vars)

    return loss, pred_mean, pred_vars, target


def get_context_guided_reg(
    preds_f, preds_f_prior_mean, feature_prior, pred_args, ts
):
    """
    Compute the context-guided diffusion regularization term.
    
    Args:
        preds_f: torch.Tensor, shape (n_samples, 2 * num_targets).
            Predictions of the guidance model for the context points.
        preds_f_prior_mean: torch.Tensor, shape (n_samples, 2 * num_targets).
            Logits of the context model for the context points.
        feature_prior: torch.Tensor, shape (n_context_points, nf).
            Embeddings of the context points.
        pred_args: argparse.Namespace.
            Arguments for the predictor model.
        ts: torch.Tensor, shape (n_samples, 1).
            Diffusion time steps.
    """

    # make regularization hyperparameters time-dependent, this is an approximation
    # of the noise schedule used for training the diffusion model, using the exact
    # one leads to essentially identical results
    diag_scale = (
        pred_args.prior_likelihood_cov_diag / (1 + torch.exp(-7 * (ts - 0.5)))
        + pred_args.prior_likelihood_cov_diag / 10
    )
    cov_scale = (
        pred_args.prior_likelihood_cov_scale / (1 + torch.exp(7 * (ts - 0.5)))
        + pred_args.prior_likelihood_cov_scale / 10
    )

    feature_prior *= torch.sqrt(cov_scale)

    # construct the prior covariance matrix
    preds_f_prior_cov = torch.matmul(feature_prior, feature_prior.T)
    preds_f_prior_cov += (
        torch.eye(preds_f_prior_cov.shape[0]).to(pred_args.device) * diag_scale
    )

    if preds_f.isnan().any() or preds_f.isinf().any():
        print("preds_f is NaN or inf")
        fs_reg = torch.tensor(float("nan"))
    elif preds_f_prior_mean.isnan().any() or preds_f_prior_mean.isinf().any():
        print("preds_f_prior_mean is NaN or inf")
        fs_reg = torch.tensor(float("nan"))
    elif preds_f_prior_cov.isnan().any() or preds_f_prior_cov.isinf().any():
        print("preds_f_prior_cov is NaN or inf")
        fs_reg = torch.tensor(float("nan"))
    else:
        # check if the prior covariance matrix is positive definite
        L, info = torch.linalg.cholesky_ex(preds_f_prior_cov, upper=False)
        if info.any():
            print("Prior covariance matrix is not positive definite")
            fs_reg = torch.tensor(float("nan"))

        else:
            
            preds_f_prior_mean_means = preds_f_prior_mean[:, : pred_args.num_targets]
            preds_f_prior_mean_vars = preds_f_prior_mean[:, pred_args.num_targets :]
            preds_f_prior_mean_vars = softplus(preds_f_prior_mean_vars)

            # since the logits of the randomly initialized context model are centered
            # around zero, we investigated whether using them instead of a zero mean
            # vector leads to better results. However, this was not the case.
            # uncomment the following two lines to revert to the exact experimental 
            # setup described in the paper.
            # preds_f_prior_mean_means = torch.zeros_like(preds_f_prior_mean_means)
            # preds_f_prior_mean_vars = torch.zeros_like(preds_f_prior_mean_vars)

            means_likelihood = torch.distributions.MultivariateNormal(
                preds_f_prior_mean_means.T, preds_f_prior_cov
            )
            covs_likelihood = torch.distributions.MultivariateNormal(
                preds_f_prior_mean_vars.T + pred_args.log_prior_likelihood_var,
                preds_f_prior_cov,
            )

            preds_f_means = preds_f[:, : pred_args.num_targets]
            preds_f_vars = preds_f[:, pred_args.num_targets :]
            preds_f_vars = softplus(preds_f_vars)

            mean_logp = means_likelihood.log_prob(preds_f_means.T)
            cov_logp = covs_likelihood.log_prob(preds_f_vars.T)

            logps = torch.cat([mean_logp, cov_logp], dim=0)
            fs_reg = -logps.sum()

    return fs_reg


def get_param_norm(model, args):
    """
    Compute the norm of the model parameters.

    Args:
        model: nn.Module.

    Returns:
        torch.Tensor: Norm of the model parameters.
    """

    param_norm = torch.cat([p.view(-1) for p in model.parameters()]).square().sum()

    return param_norm


def get_grad_norm(model):
    grad_norm = (
        torch.cat(
            [
                p.grad.detach().data.view(-1)
                for p in model.parameters()
                if p.grad is not None
            ]
        )
        .square()
        .sum()
    )

    grad_norm = torch.sqrt(grad_norm)

    return grad_norm


def train_epoch(
    epoch,
    cond_predictor,
    cond_predictor_init,
    edm_model,
    dataloader,
    context_loader,
    optimizer,
    loss_fn,
    args,
    edm_args,
    cond_predictor_target=None,
):
    cond_predictor.train()

    start_time = time()
    loss_list, nll_loss_list, fs_reg_list, ps_reg_list, grad_norms = [], [], [], [], []

    for i, (xh, node_mask, edge_mask, y) in enumerate(dataloader):
        # uniformly sample time scales for guidance function training

        T = edm_args.diffusion_steps

        if args.reg_type == "fseb":
            # sample context point data
            context_xh, context_node_mask, context_edge_mask, _ = next(
                iter(context_loader)
            )

            # concat training samples with context points to speed up forward pass
            xh = torch.cat([xh, context_xh], dim=0)
            node_mask = torch.cat([node_mask, context_node_mask], dim=0)
            edge_mask = torch.cat([edge_mask, context_edge_mask], dim=0)

            t = torch.randint(0, T + 1, size=(len(xh), 1), device=xh.device).float() / T

            # run forward noising process
            with torch.no_grad():
                noised_xh, noised_node_mask, noised_edge_mask = sample_noisy_data(
                    xh, node_mask, edge_mask, edm_model, t
                )

            # get predictions for noised samples
            noised_preds, _ = cond_predictor(
                noised_xh, noised_node_mask, noised_edge_mask
            )

            # split back into training samples and context points
            xh = noised_xh[: args.batch_size]
            node_mask = noised_node_mask[: args.batch_size]
            edge_mask = noised_edge_mask[: args.batch_size]
            preds = noised_preds[: args.batch_size]
            ts = t[: args.batch_size]

            context_xh = noised_xh[args.batch_size :]
            context_node_mask = noised_node_mask[args.batch_size :]
            context_edge_mask = noised_edge_mask[args.batch_size :]
            context_preds = noised_preds[args.batch_size :]
            context_ts = t[args.batch_size :]

            # also get predictions for context points with initial model
            with torch.no_grad():
                context_batch_logits, context_batch_features = cond_predictor_init(
                    context_xh, context_node_mask, context_edge_mask
                )

        elif args.reg_type in SCALAR_REG_TYPES:
            if args.reg_type == "scalar_expr":
                t = (
                    torch.randint(0, T + 1, size=(len(xh), 1), device=xh.device).float()
                    / T
                )
                with torch.no_grad():
                    z_t, node_mask, edge_mask = sample_noisy_data(
                        xh, node_mask, edge_mask, edm_model, t
                    )
                u, _ = cond_predictor(z_t, node_mask, edge_mask, t)
                nll_loss = mse_loss(positive_head(u[:, 0]), compute_exp_reward(y, args))
            else:
                t_low = torch.rand(len(xh), 1, device=xh.device) * (1.0 - args.td_dt)
                t_high = t_low + args.td_dt
                with torch.no_grad():
                    z_low, z_high = sample_transition_pair(
                        xh, node_mask, edm_model, t_low, args.td_dt
                    )
                u_online, _ = cond_predictor(
                    z_high, node_mask, edge_mask, t_high
                )
                f_online = positive_head(u_online[:, 0])
                with torch.no_grad():
                    u_tgt, _ = cond_predictor_target(
                        z_low, node_mask, edge_mask, t_low
                    )
                    f_target = positive_head(u_tgt[:, 0])
                td_loss = mse_loss(f_online, f_target.detach())
                u0, _ = cond_predictor(
                    xh, node_mask, edge_mask, torch.zeros_like(t_low)
                )
                bdry_loss = mse_loss(
                    positive_head(u0[:, 0]), compute_exp_reward(y, args)
                )
                nll_loss = td_loss + args.td_alpha_bdry * bdry_loss
            context_batch_logits, context_batch_features = None, None

        else:
            # only apply forward noising process to training samples
            t = torch.randint(0, T + 1, size=(len(xh), 1), device=xh.device).float() / T
            with torch.no_grad():
                xh, node_mask, edge_mask = sample_noisy_data(
                    xh, node_mask, edge_mask, edm_model, t
                )
            preds, _ = cond_predictor(xh, node_mask, edge_mask)
            context_batch_logits, context_batch_features = None, None

        # compute training set loss
        if args.reg_type not in SCALAR_REG_TYPES:
            nll_loss, _, _, _ = compute_loss(loss_fn, preds, y)

        if nll_loss.isnan().any():
            return 1

        nll_loss_list.append(nll_loss.item())

        # compute regularisation term

        reg_scale = args.batch_size * len(dataloader) * args.num_targets

        if args.reg_type == "fseb":
            # get function-space regularisation term
            fs_reg = get_context_guided_reg(
                preds_f=context_preds,
                preds_f_prior_mean=context_batch_logits,
                feature_prior=context_batch_features,
                pred_args=args,
                ts=context_ts,
            )
            fs_reg /= reg_scale

        else:
            fs_reg = torch.zeros_like(nll_loss)

        if args.prior_var:
            ps_reg = 1 / (2 * args.prior_var) * get_param_norm(cond_predictor, args)
            ps_reg /= reg_scale

        else:
            ps_reg = torch.zeros_like(nll_loss)

        # save regularisation terms

        if fs_reg.isnan().any() or ps_reg.isnan().any():
            return 1

        fs_reg_list.append(fs_reg.item())
        ps_reg_list.append(ps_reg.item())

        # rescale regularisation term by number of training batches
        # and add to loss

        loss = nll_loss + fs_reg + ps_reg
        loss_list.append(loss.item())

        # backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if args.reg_type == "td":
            with torch.no_grad():
                for p_t, p in zip(
                    cond_predictor_target.parameters(), cond_predictor.parameters()
                ):
                    p_t.mul_(1 - args.td_tau).add_(p, alpha=args.td_tau)

        # log grad norm
        grad_norms.append(get_grad_norm(cond_predictor).item())
        torch.nn.utils.clip_grad_norm_(cond_predictor.parameters(), 50)

    print(
        f"[{epoch}|train] loss: {np.mean(loss_list):.4f}+-{np.std(loss_list):.4f}, "
        f"NLL loss: {np.mean(nll_loss_list):.4f}+-{np.std(nll_loss_list):.4f}, "
        f"FS reg loss: {np.mean(fs_reg_list):.4f}+-{np.std(fs_reg_list):.4f}, "
        f"PS reg loss: {np.mean(ps_reg_list):.4f}+-{np.std(ps_reg_list):.4f}, "
        f"mean(max) grad norm: {np.mean(grad_norms):.4f}+-{np.std(grad_norms):.4f} ({np.max(grad_norms):.4f}), "
        # f"L1 (rescaled): {np.mean(rl_loss):.4f}, "
        f" in {int(time()-start_time)} secs"
    )
    sleep(0.01)

    return 0


def val_epoch(
    tag,
    epoch,
    cond_predictor,
    edm_model,
    dataloader,
    loss_fn,
    args,
    edm_args,
    return_preds=False,
):
    T = edm_args.diffusion_steps
    eval_times = [t / T for t in range(0, T + 1, int(T / 20))]

    cond_predictor.eval()
    with torch.no_grad():

        start_time = time()
        loss_list, pred_mean_dict, pred_logvar_dict, pred_target_dict = (
            [],
            dict(),
            dict(),
            dict(),
        )
        xh, node_mask, edge_mask, y = dataloader.dataset.tensors

        for t in eval_times:

            # noise all datapoints to current time scale
            xh_noised, node_mask_noised, edge_mask_noised = sample_noisy_data(
                xh,
                node_mask,
                edge_mask,
                edm_model,
                torch.full((len(xh), 1), fill_value=t, device=xh.device),
            )

            if args.reg_type in SCALAR_REG_TYPES:
                t_tensor = torch.full(
                    (len(xh), 1), fill_value=t, device=xh.device
                )
                preds, _ = cond_predictor(
                    xh_noised, node_mask_noised, edge_mask_noised, t_tensor
                )
            else:
                preds, _ = cond_predictor(
                    xh_noised, node_mask_noised, edge_mask_noised
                )

            if args.reg_type in SCALAR_REG_TYPES:
                f = positive_head(preds[:, 0])
                pred_target = compute_exp_reward(y, args)
                loss = mse_loss(f, pred_target)
                pred_mean = f
                pred_logvar = torch.zeros_like(f)
            else:
                loss, pred_mean, pred_logvar, pred_target = compute_loss(
                    loss_fn,
                    preds,
                    y,
                )

            loss_list.append(loss.item())

            if return_preds:
                pred_mean_dict[t] = pred_mean.cpu().numpy()
                pred_logvar_dict[t] = pred_logvar.cpu().numpy()
                pred_target_dict[t] = pred_target.cpu().numpy()

        print(
            f"[{epoch}|{tag}] loss: {np.mean(loss_list):.4f}+-{np.std(loss_list):.4f}, "
            # f"L1 (rescaled): {np.mean(rl_loss):.4f}, "
            f" in {int(time() - start_time)} secs"
        )
        sleep(0.01)

    return np.mean(loss_list), pred_mean_dict, pred_logvar_dict, pred_target_dict


def get_cond_predictor_model(args, dataset: AromaticDataset, num_node_features):
    cond_predictor = EGNN_predictor(
        in_nf=num_node_features,
        device=args.device,
        hidden_nf=args.nf,
        out_nf=1 if args.reg_type in SCALAR_REG_TYPES else args.num_targets * 2,
        act_fn=torch.nn.SiLU(),
        n_layers=args.n_layers,
        recurrent=True,
        tanh=args.tanh,
        attention=args.attention,
        condition_time=True,
        coords_range=args.coords_range,
    )

    if args.dp:  # and torch.cuda.device_count() > 1:
        cond_predictor = MyDataParallel(cond_predictor)
    if args.restore is not None:
        model_state_dict = torch.load(
            args.exp_dir + "/model.pt", map_location=args.device, weights_only=True
        )
        cond_predictor.load_state_dict(model_state_dict)

        print("Loaded model from", args.exp_dir + "/model.pt")
    return cond_predictor


def main(pred_args, edm_args):
    # Prepare data
    (
        train_loader,
        val_loader,
        test_loader,
        context_loader,
        num_node_features,
    ) = create_data_loaders(pred_args)

    train_ys = train_loader.dataset.tensors[3]
    y_raw = (
        train_ys * pred_args.ys_std.to(train_ys.device)
        + pred_args.ys_mean.to(train_ys.device)
    )
    J = 3 * y_raw[:, 1] + y_raw[:, 3] - y_raw[:, 4]
    pred_args.j_min = float(J.min())
    pred_args.j_max = float(J.max())

    print("\n\nTrain size:", len(train_loader.dataset))
    print("Val size:", len(val_loader.dataset))
    print("Test size:", len(test_loader.dataset))
    print("Context size:", len(context_loader.dataset))

    # create diffusion model

    edm_model, nodes_dist, prop_dist = get_model(
        edm_args, train_loader, in_node_nf=num_node_features
    )

    if pred_args.reg_type == "fseb":
        cond_predictor_init = get_cond_predictor_model(
            pred_args, train_loader.dataset, num_node_features
        )
        cond_predictor_init.eval()

    else:
        cond_predictor_init = None

    cond_predictor = get_cond_predictor_model(
        pred_args, train_loader.dataset, num_node_features
    )

    if pred_args.reg_type == "td":
        cond_predictor_target = get_cond_predictor_model(
            pred_args, train_loader.dataset, num_node_features
        )
        cond_predictor_target.load_state_dict(cond_predictor.state_dict())
        cond_predictor_target.eval()
        cond_predictor_target.requires_grad_(False)
    else:
        cond_predictor_target = None

    if "pretrain" in pred_args.reg_type:
        print("Loading pretrained model")
        cond_predictor.load_state_dict(torch.load("pretrained_model.pth"))

    print("\n\nCond predictor model size:")
    get_model_size(cond_predictor)
    if pred_args.reg_type == "fseb":
        print("Cond predictor init model size:")
        get_model_size(cond_predictor_init)
    print("EDM model size:")
    get_model_size(edm_model)

    optimizer = optim.Adam(
        cond_predictor.parameters(),
        lr=pred_args.lr,
        amsgrad=True,  # weight_decay=pred_args.weight_decay
    )

    loss_fn = torch.nn.GaussianNLLLoss(full=True, reduction="mean")

    # Save path

    # Run training with early stopping
    print("Begin training")
    best_val_loss = 1e9
    best_epoch = 0
    early_stopping_counter = 0

    for epoch in range(pred_args.num_epochs):
        return_code = train_epoch(
            epoch,
            cond_predictor,
            cond_predictor_init,
            edm_model,
            train_loader,
            context_loader,
            optimizer,
            loss_fn,
            pred_args,
            edm_args,
            cond_predictor_target=cond_predictor_target,
        )

        if return_code == 1:
            raise FloatingPointError("guidance training stopped on an invalid loss")

        val_loss, _, _, _ = val_epoch(
            "val",
            epoch,
            cond_predictor,
            edm_model,
            val_loader,
            loss_fn,
            pred_args,
            edm_args,
            return_preds=False,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            early_stopping_counter = 0
            torch.save(cond_predictor.state_dict(), pred_args.exp_dir + "/model.pt")
        else:
            early_stopping_counter += 1
            if early_stopping_counter > pred_args.early_stopping_patience:
                print(
                    f"Early stopping at epoch {epoch} with val loss {val_loss:.4f} and best val loss {best_val_loss:.4f}"
                )
                break

    if not os.path.isfile(pred_args.exp_dir + "/model.pt"):
        raise RuntimeError("training did not produce a finite validation checkpoint")
    print(f"Saved model from epoch {best_epoch} with validation loss {best_val_loss:.4f}")


def cli():
    import argparse
    import math
    from pathlib import Path

    from utils.helpers import get_edm_args

    parser = argparse.ArgumentParser(description="Train one COMPAS guidance model.")
    parser.add_argument("--arm", choices=("direct", "td"), required=True)
    parser.add_argument("--edm-run", type=Path, required=True,
                        help="EDM run directory containing args.txt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--td-dt", type=float, default=0.05)
    parser.add_argument("--td-tau", type=float, default=0.005)
    parser.add_argument("--td-alpha", type=float, default=1.0)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be a new directory")
    if args.epochs < 1 or args.patience < 0:
        parser.error("--epochs must be positive and --patience must be nonnegative")
    if not 0 < args.td_dt <= 1 or not 0 < args.td_tau <= 1:
        parser.error("--td-dt and --td-tau must be in (0, 1]")
    if not math.isfinite(args.td_alpha) or args.td_alpha <= 0:
        parser.error("--td-alpha must be finite and positive")

    edm_args = get_edm_args(str(args.edm_run))
    if edm_args.split != "random_split" or edm_args.dataset != "cata":
        parser.error("use an EDM trained on the COMPAS IID split")
    # Guidance training queries the forward noise schedule, not the EDM weights.
    edm_args.restore = None
    edm_args.dp = False

    pred_args = PredictionArgs().parse_args([])
    pred_args.split = "random_split"
    pred_args.context_set = "all"
    pred_args.reg_type = "scalar_expr" if args.arm == "direct" else "td"
    pred_args.device = edm_args.device
    pred_args.exp_dir = str(args.output_dir)
    pred_args.seed = args.seed
    pred_args.num_epochs = args.epochs
    pred_args.early_stopping_patience = args.patience
    pred_args.td_dt = args.td_dt
    pred_args.td_tau = args.td_tau
    pred_args.td_alpha_bdry = args.td_alpha

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    main(pred_args, edm_args)

    settings = args_dict_for_json(vars(pred_args))
    settings.pop("exp_dir", None)
    with (args.output_dir / "args.txt").open("x", encoding="utf-8") as output:
        json.dump(settings, output, indent=2)


if __name__ == "__main__":
    cli()
