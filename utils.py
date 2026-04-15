import torch
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def generate_instance(batch_size, n_customer, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    loc = torch.rand(batch_size, n_customer + 1, 2, device=device)

    demand = torch.randint(
        1, 10, (batch_size, n_customer + 1),
        dtype=torch.float32, device=device
    )
    demand[:, 0] = 0.0

    service_time = torch.rand(batch_size, n_customer + 1, device=device) * 0.05 + 0.15
    service_time[:, 0] = 0.0

    delta_t = torch.rand(batch_size, n_customer + 1, device=device) * 0.05 + 0.15
    delta_t[:, 0] = 0.0

    T = 4.6
    v = 1.0

    d0i = torch.norm(loc[:, 0:1, :] - loc[:, 1:, :], dim=2).clamp(min=1e-6)

    te_lo = d0i / v
    te_hi = (T - service_time[:, 1:] - delta_t[:, 1:]).clamp(min=0.0)
    te_hi = torch.maximum(te_hi, te_lo)

    rand = torch.rand(batch_size, n_customer, device=device)
    te_customers = te_lo + rand * (te_hi - te_lo)

    te = torch.zeros(batch_size, n_customer + 1, device=device)
    te[:, 1:] = te_customers

    tl = te + delta_t
    tl[:, 0] = T

    return {
        "loc": loc,
        "demand": demand,
        "service_time": service_time,
        "te": te,
        "tl": tl,
        "T": T,
        "v": torch.tensor(v, dtype=torch.float32, device=device),
    }
def create_instance_from_real_data(
    loc_real,
    demand_real,
    service_time_real=None,
    te_real=None,
    tl_real=None,
    T=4.6,
    v=1.0,
    normalize=True,
):
    n_nodes = len(loc_real)

    loc = torch.tensor(loc_real, dtype=torch.float32, device=device).unsqueeze(0)
    if normalize:
        min_xy = loc.min(dim=1, keepdim=True)[0]
        max_xy = loc.max(dim=1, keepdim=True)[0]
        loc = (loc - min_xy) / (max_xy - min_xy + 1e-8)

    demand = torch.tensor(demand_real, dtype=torch.float32, device=device).unsqueeze(0)

    if service_time_real is None:
        service_time = torch.ones(1, n_nodes, device=device) * 0.17
        service_time[:, 0] = 0.0
    else:
        service_time = torch.tensor(service_time_real, dtype=torch.float32, device=device).unsqueeze(0)

    if te_real is None or tl_real is None:
        te = torch.zeros(1, n_nodes, device=device)
        tl = torch.ones(1, n_nodes, device=device) * T * 10
    else:
        te = torch.tensor(te_real, dtype=torch.float32, device=device).unsqueeze(0)
        tl = torch.tensor(tl_real, dtype=torch.float32, device=device).unsqueeze(0)

    return {
        "loc": loc,
        "demand": demand,
        "service_time": service_time,
        "te": te,
        "tl": tl,
        "T": T,
        "v": torch.tensor(v, dtype=torch.float32, device=device),
    }