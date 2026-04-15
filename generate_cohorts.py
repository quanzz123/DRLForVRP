import argparse
import os
from typing import Dict

import torch

from utils import device, generate_instance


PROBLEM_CHOICES = ["vrp", "vrptw"]
DEFAULT_SIZES = [20, 50, 100]


def disable_time_windows(instance: Dict[str, torch.Tensor], T: float = 4.6) -> Dict[str, torch.Tensor]:
    """
    Chuyển một instance VRPTW thành VRP bằng cách bỏ ràng buộc time window.
    Giữ nguyên loc, demand, service_time, nhưng mở rộng time window để luôn khả thi.
    """
    out = {}
    for k, v in instance.items():
        out[k] = v.clone() if torch.is_tensor(v) else v

    te = torch.zeros_like(out["te"], device=out["te"].device)
    tl = torch.ones_like(out["tl"], device=out["tl"].device) * (T * 10)
    tl[:, 0] = T * 10

    out["te"] = te
    out["tl"] = tl
    return out


@torch.no_grad()
def generate_cohort(problem: str, n_customer: int, num_instances: int, batch_size: int, base_seed: int):
    """
    Sinh cohort cố định gồm `num_instances` instance.
    Dữ liệu được ghép từ nhiều batch để tránh tốn VRAM/RAM ở một lần sinh quá lớn.
    """
    if problem not in PROBLEM_CHOICES:
        raise ValueError(f"problem phải là một trong {PROBLEM_CHOICES}, nhận được: {problem}")

    chunks = []
    n_batches = (num_instances + batch_size - 1) // batch_size

    generated = 0
    for batch_idx in range(n_batches):
        cur_bs = min(batch_size, num_instances - generated)
        seed = base_seed + batch_idx
        instance = generate_instance(cur_bs, n_customer, seed=seed)

        if problem == "vrp":
            instance = disable_time_windows(instance)

        chunks.append({k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in instance.items()})
        generated += cur_bs

    cohort = {}
    tensor_keys = ["loc", "demand", "service_time", "te", "tl"]
    for k in tensor_keys:
        cohort[k] = torch.cat([c[k] for c in chunks], dim=0)

    # v và T là scalar/hằng số chung, lấy từ chunk đầu.
    cohort["v"] = chunks[0]["v"]
    cohort["T"] = chunks[0]["T"]
    cohort["problem"] = problem
    cohort["n_customer"] = n_customer
    cohort["num_instances"] = num_instances
    cohort["device_used_for_generation"] = str(device)

    return cohort


def default_filename(problem: str, n_customer: int) -> str:
    if problem == "vrptw":
        return f"cohort_{n_customer}TW.pt"
    return f"cohort_{n_customer}.pt"


def save_cohort(cohort: Dict, out_path: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(cohort, out_path)


def main():
    parser = argparse.ArgumentParser(description="Sinh các cohort test cố định để benchmark giống paper.")
    parser.add_argument("--problem", type=str, required=True, choices=PROBLEM_CHOICES,
                        help="vrp hoặc vrptw")
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES,
                        help="Danh sách số customer, ví dụ: 20 50 100")
    parser.add_argument("--num_instances", type=int, default=1280,
                        help="Số instance cho mỗi cohort. Paper dùng 1280 khi đo time.")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Sinh cohort theo chunk batch để tránh quá tải bộ nhớ.")
    parser.add_argument("--seed", type=int, default=12345,
                        help="Seed gốc để sinh cohort cố định.")
    parser.add_argument("--out_dir", type=str, default="cohorts",
                        help="Thư mục lưu các file cohort .pt")

    args = parser.parse_args()

    print("=" * 80)
    print(f"Generating cohorts | problem={args.problem} | sizes={args.sizes} | num_instances={args.num_instances}")
    print(f"Output directory: {args.out_dir}")
    print("=" * 80)

    for i, n_customer in enumerate(args.sizes):
        cohort = generate_cohort(
            problem=args.problem,
            n_customer=n_customer,
            num_instances=args.num_instances,
            batch_size=args.batch_size,
            base_seed=args.seed + i * 1000,
        )

        filename = default_filename(args.problem, n_customer)
        out_path = os.path.join(args.out_dir, filename)
        save_cohort(cohort, out_path)

        print(f"Saved: {out_path}")
        print(f"  loc shape         : {tuple(cohort['loc'].shape)}")
        print(f"  demand shape      : {tuple(cohort['demand'].shape)}")
        print(f"  service_time shape: {tuple(cohort['service_time'].shape)}")
        print(f"  te shape          : {tuple(cohort['te'].shape)}")
        print(f"  tl shape          : {tuple(cohort['tl'].shape)}")
        print(f"  v                 : {cohort['v']}")
        print(f"  T                 : {cohort['T']}")
        print("-" * 80)

    print("Hoàn tất.")


if __name__ == "__main__":
    main()
