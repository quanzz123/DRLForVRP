import argparse
import os
from typing import Dict, List, Tuple

import pandas as pd
import torch

from actor import Actor
from simulator import VRPTW_Simulator
from utils import device


REQUIRED_COLUMNS = ["x", "y", "demand", "service_time", "te", "tl"]


def load_checkpoint(checkpoint_path: str):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint_path}")

    # Với checkpoint nội bộ của bạn thì warning này không phải lỗi.
    ckpt = torch.load(checkpoint_path, map_location=device)

    if isinstance(ckpt, dict):
        if "actor_state_dict" in ckpt:
            state_dict = ckpt["actor_state_dict"]
        elif "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    model_kwargs = {}
    if isinstance(ckpt, dict):
        model_kwargs = ckpt.get("model_kwargs", {})

    model_kwargs.setdefault("embed_dim", 128)
    model_kwargs.setdefault("hidden_dim", 128)

    actor = Actor(**model_kwargs).to(device)
    actor.load_state_dict(state_dict, strict=False)
    actor.eval()

    return actor, ckpt


def create_instance_from_csv(
    df: pd.DataFrame,
    T: float = 4.6,
    v: float = 1.0,
    normalize: bool = True,
) -> Dict:
    loc = torch.tensor(df[["x", "y"]].values, dtype=torch.float32, device=device).unsqueeze(0)
    demand = torch.tensor(df["demand"].values, dtype=torch.float32, device=device).unsqueeze(0)
    service_time = torch.tensor(df["service_time"].values, dtype=torch.float32, device=device).unsqueeze(0)
    te = torch.tensor(df["te"].values, dtype=torch.float32, device=device).unsqueeze(0)
    tl = torch.tensor(df["tl"].values, dtype=torch.float32, device=device).unsqueeze(0)

    if normalize:
        min_xy = loc.min(dim=1, keepdim=True)[0]
        max_xy = loc.max(dim=1, keepdim=True)[0]
        loc = (loc - min_xy) / (max_xy - min_xy + 1e-8)

    return {
        "loc": loc,
        "demand": demand,
        "service_time": service_time,
        "te": te,
        "tl": tl,
        "T": T,
        "v": torch.tensor(v, dtype=torch.float32, device=device),
    }


def read_vrptw_csv(csv_path: str, normalize: bool = True) -> Tuple[pd.DataFrame, Dict]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Không tìm thấy CSV: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV thiếu cột bắt buộc: {missing}. "
            f"Cần có đủ: {REQUIRED_COLUMNS}"
        )

    if len(df) < 2:
        raise ValueError("CSV phải có ít nhất 2 dòng: 1 depot + ít nhất 1 customer.")

    if float(df.iloc[0]["demand"]) != 0.0:
        raise ValueError("Dòng đầu tiên phải là depot và có demand = 0.")

    T = max(float(df.iloc[0]["tl"]), 4.6)
    instance = create_instance_from_csv(df, T=T, v=1.0, normalize=normalize)
    return df, instance


@torch.no_grad()
def greedy_decode(
    actor: Actor,
    instance: Dict,
    capacity_override: float = None,
    max_vehicles: int = None,
):
    batch_size = 1
    n_customer = instance["loc"].size(1) - 1

    sim = VRPTW_Simulator(
        batch_size=batch_size,
        n_customer=n_customer,
        max_vehicles=max_vehicles,
    )

    if capacity_override is not None:
        sim.capacity = float(capacity_override)

    static, dynamic, cur_pos = sim.reset(instance)
    hidden = actor.init_hidden(batch_size, static.device)

    total_reward = torch.zeros(batch_size, device=static.device)
    route = [0]

    max_steps = 4 * (n_customer + 1)

    for _ in range(max_steps):
        if sim.all_done():
            break

        mask = sim.get_mask()
        probs, hidden = actor(static, dynamic, cur_pos, mask, hidden)
        action = probs.argmax(dim=-1)

        static, dynamic, reward, done, cur_pos = sim.step(action)
        total_reward += reward

        a = int(action.item())
        if route[-1] != a or a != 0:
            route.append(a)

        if done.all():
            break

    terminal = sim.get_terminal_info()

    return {
        "route": route,
        "total_reward": float(total_reward.item()),
        "tour_length_model": float((-total_reward).item()),
        "success": bool(terminal["success"][0].item()),
        "deadlock": bool(terminal["deadlock"][0].item()),
        "vehicle_count": int(terminal["vehicle_count"][0].item()) if "vehicle_count" in terminal else None,
    }


def split_route_to_trips(route: List[int]) -> List[List[int]]:
    trips = []
    current = []

    for node in route:
        if not current:
            current = [node]
            continue

        current.append(node)
        if node == 0:
            trips.append(current)
            current = [0]

    if len(current) > 1:
        trips.append(current)

    return trips


def compute_raw_distance(route: List[int], df: pd.DataFrame) -> float:
    coords = df[["x", "y"]].to_numpy()
    total = 0.0
    for i in range(len(route) - 1):
        a = coords[route[i]]
        b = coords[route[i + 1]]
        total += float(((a - b) ** 2).sum() ** 0.5)
    return total


def build_route_table(route: List[int], df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for step, node in enumerate(route):
        rows.append(
            {
                "step": step,
                "node_idx": node,
                "x": df.loc[node, "x"],
                "y": df.loc[node, "y"],
                "demand": df.loc[node, "demand"],
                "service_time": df.loc[node, "service_time"],
                "te": df.loc[node, "te"],
                "tl": df.loc[node, "tl"],
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="best_checkpoint.pt")
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--output_csv", type=str, default="route_output.csv")
    parser.add_argument("--capacity", type=float, default=None,
                        help="Override capacity nếu số customer không phải 20/50/100.")
    parser.add_argument("--max_vehicles", type=int, default=None,
                        help="Giới hạn số vehicle tối đa.")
    parser.add_argument("--no_normalize", action="store_true",
                        help="Không normalize tọa độ đầu vào.")
    args = parser.parse_args()

    actor, _ = load_checkpoint(args.checkpoint)
    df, instance = read_vrptw_csv(args.csv, normalize=not args.no_normalize)

    result = greedy_decode(
        actor,
        instance,
        capacity_override=args.capacity,
        max_vehicles=args.max_vehicles,
    )

    trips = split_route_to_trips(result["route"])
    raw_dist = compute_raw_distance(result["route"], df)
    route_table = build_route_table(result["route"], df)
    route_table.to_csv(args.output_csv, index=False)

    print("=" * 80)
    print(f"Checkpoint      : {args.checkpoint}")
    print(f"CSV input       : {args.csv}")
    print(f"Nodes           : {len(df)} (depot + {len(df)-1} customers)")
    print(f"Success         : {result['success']}")
    print(f"Deadlock        : {result['deadlock']}")
    print(f"Vehicle count   : {result['vehicle_count']}")
    print(f"Route           : {result['route']}")
    print(f"Trips           : {trips}")

    if result["deadlock"]:
        print(f"Model score     : {result['tour_length_model']:.6f} (đã gồm deadlock penalty)")
    else:
        print(f"Model tour len  : {result['tour_length_model']:.6f} (trên tọa độ đã normalize)")

    print(f"Raw CSV length  : {raw_dist:.6f} (trên tọa độ gốc trong CSV)")
    print(f"Saved route CSV : {args.output_csv}")
    print("=" * 80)


if __name__ == "__main__":
    main()