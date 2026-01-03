import torch
import numpy as np
import math
from .metrics import _to_numpy

def topk_selector(routing_probs, orig_indices, x, router_wrapper, k: int = 8, threshold: float = 0.0):
    # top-k selector: pick top-k experts per token
    if routing_probs is None:
        return None

    if hasattr(routing_probs, 'detach'):
        vals, idx = torch.topk(routing_probs, k, dim=-1)
        if threshold is not None and threshold > 0.0:
            low_conf_mask = vals[:, 0] < threshold
            if low_conf_mask.any():
                idx[low_conf_mask, :] = -1
                vals[low_conf_mask, :] = 0.0
        return vals, idx
    else:
        arr = routing_probs.numpy() if hasattr(routing_probs, 'numpy') else np.asarray(routing_probs)
        idx = np.argsort(-arr, axis=1)[:, :k]
        vals = np.take_along_axis(arr, idx, axis=1)
        if threshold is not None and threshold > 0.0:
            low_conf_mask = vals[:, 0] < threshold
            if low_conf_mask.any():
                idx[low_conf_mask, :] = -1
                vals[low_conf_mask, :] = 0.0
        return vals, idx


def kneedle_selector(routing_probs, orig_indices, x, router_wrapper, k_max: int = 8):
    # kneedle elbow detection selector using normalized distance method
    if routing_probs is None:
        return None

    is_torch = hasattr(routing_probs, 'detach') and not isinstance(routing_probs, (list, tuple))

    if is_torch:
        probs = routing_probs.detach()
        device = probs.device
        probs_sorted, indices_sorted = torch.sort(probs, descending=True, dim=-1)
        n_experts = probs_sorted.size(-1)

        x_norm = torch.linspace(0, 1, steps=n_experts, device=device).unsqueeze(0).expand(probs_sorted.size(0), -1)
        y_norm = (probs_sorted[:, :1] - probs_sorted) / (probs_sorted[:, :1] - probs_sorted[:, -1:] + 1e-12)
        dist = y_norm - x_norm

        max_vals, max_idx = torch.max(dist, dim=1)
        ks = (max_idx + 1).clamp(min=1, max=k_max)

        final_idxs = []
        final_vals = []
        for i in range(probs_sorted.size(0)):
            k = int(ks[i].item())
            idxs = indices_sorted[i, :k]
            vals = probs_sorted[i, :k]
            if k < k_max:
                pad = k_max - k
                idxs = torch.cat([idxs, torch.full((pad,), -1, dtype=idxs.dtype, device=device)])
                vals = torch.cat([vals, torch.zeros((pad,), dtype=vals.dtype, device=device)])
            final_idxs.append(idxs)
            final_vals.append(vals)

        return torch.stack(final_vals, dim=0), torch.stack(final_idxs, dim=0)

    else:
        arr = _to_numpy(routing_probs)
        n_tokens, n_experts = arr.shape
        idxs_out = []
        vals_out = []
        for i in range(n_tokens):
            row = arr[i]
            sidx = np.argsort(-row)
            svals = row[sidx]
            xs = np.linspace(0, 1, n_experts)
            ys = (svals[0] - svals) / (svals[0] - svals[-1] + 1e-12)
            dist = ys - xs
            max_idx = int(np.argmax(dist))
            k = max(1, min(k_max, max_idx + 1))
            sel_idx = sidx[:k].tolist()
            sel_vals = svals[:k].tolist()
            if k < k_max:
                sel_idx += [-1] * (k_max - k)
                sel_vals += [0.0] * (k_max - k)
            idxs_out.append(sel_idx)
            vals_out.append(sel_vals)
        return np.array(vals_out), np.array(idxs_out)

geometric_kneedle_selector = kneedle_selector

def cumsum_selector(routing_probs, orig_indices, x, router_wrapper, mass_threshold: float = 0.9, k_max: int = 8):
    # cumulative mass selector: select minimum k so cumulative probability >= mass_threshold
    if routing_probs is None:
        return None

    if hasattr(routing_probs, 'detach'):
        probs = routing_probs.detach()
        probs_sorted, indices_sorted = torch.sort(probs, descending=True, dim=-1)
        cums = torch.cumsum(probs_sorted, dim=-1)
        ks = (cums >= mass_threshold).float().argmax(dim=-1) + 1
        ks = torch.clamp(ks, min=1, max=k_max)

        final_idxs = []
        final_vals = []
        for i in range(probs_sorted.size(0)):
            k = int(ks[i].item())
            idxs = indices_sorted[i, :k]
            vals = probs_sorted[i, :k]
            if k < k_max:
                pad = k_max - k
                idxs = torch.cat([idxs, torch.full((pad,), -1, dtype=idxs.dtype, device=idxs.device)])
                vals = torch.cat([vals, torch.zeros((pad,), dtype=vals.dtype, device=vals.device)])
            final_idxs.append(idxs)
            final_vals.append(vals)
        return torch.stack(final_vals, dim=0), torch.stack(final_idxs, dim=0)
    else:
        arr = _to_numpy(routing_probs)
        n_tokens, n_experts = arr.shape
        idxs_out = []
        vals_out = []
        for i in range(n_tokens):
            row = arr[i]
            sidx = np.argsort(-row)
            svals = row[sidx]
            cums = np.cumsum(svals)
            k = int(np.searchsorted(cums, mass_threshold) + 1)
            k = max(1, min(k_max, k))
            sel_idx = sidx[:k].tolist()
            sel_vals = svals[:k].tolist()
            if k < k_max:
                sel_idx += [-1] * (k_max - k)
                sel_vals += [0.0] * (k_max - k)
            idxs_out.append(sel_idx)
            vals_out.append(sel_vals)
        return np.array(vals_out), np.array(idxs_out)


def entropy_selector(routing_probs, orig_indices, x, router_wrapper, k_max: int = 8):
    # entropy-based selector: select k based on entropy where effective_k = ceil(exp(entropy))
    if routing_probs is None:
        return None

    if hasattr(routing_probs, 'detach'):
        probs = routing_probs.detach()
        eps = 1e-12
        ent = -torch.sum(probs * torch.log(probs + eps), dim=-1)
        eff_k = torch.ceil(torch.exp(ent)).long()
        eff_k = torch.clamp(eff_k, min=1, max=k_max)

        probs_sorted, indices_sorted = torch.sort(probs, descending=True, dim=-1)
        final_idxs = []
        final_vals = []
        for i in range(probs_sorted.size(0)):
            k = int(eff_k[i].item())
            idxs = indices_sorted[i, :k]
            vals = probs_sorted[i, :k]
            if k < k_max:
                pad = k_max - k
                idxs = torch.cat([idxs, torch.full((pad,), -1, dtype=idxs.dtype, device=idxs.device)])
                vals = torch.cat([vals, torch.zeros((pad,), dtype=vals.dtype, device=vals.device)])
            final_idxs.append(idxs)
            final_vals.append(vals)
        return torch.stack(final_vals, dim=0), torch.stack(final_idxs, dim=0)
    else:
        arr = _to_numpy(routing_probs)
        n_tokens, n_experts = arr.shape
        idxs_out = []
        vals_out = []
        for i in range(n_tokens):
            row = arr[i]
            eps = 1e-12
            ent = -np.sum(row * np.log(row + eps))
            k = int(np.ceil(np.exp(ent)))
            k = max(1, min(k_max, k))
            sidx = np.argsort(-row)
            svals = row[sidx]
            sel_idx = sidx[:k].tolist()
            sel_vals = svals[:k].tolist()
            if k < k_max:
                sel_idx += [-1] * (k_max - k)
                sel_vals += [0.0] * (k_max - k)
            idxs_out.append(sel_idx)
            vals_out.append(sel_vals)
        return np.array(vals_out), np.array(idxs_out)

def gap_ratio_selector(routing_probs, orig_indices, x, router_wrapper, ratio_threshold: float = 2.0, k_max: int = 8):
    # gap ratio selector: select k where ratio p_k / p_{k+1} exceeds ratio_threshold
    if routing_probs is None:
        return None

    if hasattr(routing_probs, 'detach'):
        probs = routing_probs.detach()
        probs_sorted, indices_sorted = torch.sort(probs, descending=True, dim=-1)
        n_experts = probs_sorted.size(-1)
        final_idxs = []
        final_vals = []

        for i in range(probs_sorted.size(0)):
            row = probs_sorted[i]
            k = 1
            for j in range(n_experts - 1):
                p_k = float(row[j].item())
                p_k1 = float(row[j+1].item())
                if p_k1 <= 0:
                    continue
                if (p_k / p_k1) >= ratio_threshold:
                    k = j + 1
                    break
            k = max(1, min(k, k_max))
            idxs = indices_sorted[i, :k]
            vals = probs_sorted[i, :k]
            if k < k_max:
                pad = k_max - k
                idxs = torch.cat([idxs, torch.full((pad,), -1, dtype=idxs.dtype, device=idxs.device)])
                vals = torch.cat([vals, torch.zeros((pad,), dtype=vals.dtype, device=vals.device)])
            final_idxs.append(idxs)
            final_vals.append(vals)
        return torch.stack(final_vals, dim=0), torch.stack(final_idxs, dim=0)
    else:
        arr = _to_numpy(routing_probs)
        n_tokens, n_experts = arr.shape
        idxs_out = []
        vals_out = []
        for i in range(n_tokens):
            row = np.sort(arr[i])[::-1]
            sidx = np.argsort(-arr[i])
            k = 1
            for j in range(n_experts - 1):
                p_k = row[j]
                p_k1 = row[j+1]
                if p_k1 <= 0:
                    continue
                if (p_k / p_k1) >= ratio_threshold:
                    k = j + 1
                    break
            k = max(1, min(k, k_max))
            sel_idx = sidx[:k].tolist()
            sel_vals = arr[i][sel_idx].tolist()
            if k < k_max:
                sel_idx += [-1] * (k_max - k)
                sel_vals += [0.0] * (k_max - k)
            idxs_out.append(sel_idx)
            vals_out.append(sel_vals)
        return np.array(vals_out), np.array(idxs_out)