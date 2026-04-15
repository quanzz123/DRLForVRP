import argparse
import csv
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from actor import Actor
from eval_heuristics_table2 import (
    CAPACITY_MAP,
    feasible_insertion,
    instance_to_cpu_arrays,
    route_length,
    simulate_route,
)
from simulator import VRPTW_Simulator
from utils import device


@torch.no_grad()
def load_checkpoint(checkpoint_path: str):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Khong tim thay checkpoint: {checkpoint_path}")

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


def load_drl_cohort(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Khong tim thay cohort: {path}")
    cohort = torch.load(path, map_location="cpu")
    required = ["loc", "demand", "service_time", "te", "tl", "v"]
    for key in required:
        if key not in cohort:
            raise KeyError(f"Cohort thieu key `{key}`")
    return cohort


def slice_single_instance(cohort: Dict[str, Any], idx: int) -> Dict[str, Any]:
    out = {}
    for k, v in cohort.items():
        if torch.is_tensor(v) and v.ndim >= 1 and v.size(0) == cohort["loc"].size(0):
            out[k] = v[idx:idx + 1].to(device)
        else:
            out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


@torch.no_grad()
def greedy_decode_single(
    actor: Actor,
    instance: Dict[str, Any],
    capacity_override: Optional[float] = None,
    max_vehicles: Optional[int] = None,
) -> Dict[str, Any]:
    n_customer = instance["loc"].size(1) - 1
    sim = VRPTW_Simulator(batch_size=1, n_customer=n_customer, max_vehicles=max_vehicles)
    if capacity_override is not None:
        sim.capacity = float(capacity_override)

    static, dynamic, cur_pos = sim.reset(instance)
    hidden = actor.init_hidden(1, static.device)

    total_reward = 0.0
    route = [0]
    max_steps = 4 * (n_customer + 1)

    for _ in range(max_steps):
        if sim.all_done():
            break

        mask = sim.get_mask()
        probs, hidden = actor(static, dynamic, cur_pos, mask, hidden)
        action = probs.argmax(dim=-1)
        static, dynamic, reward, done, cur_pos = sim.step(action)
        total_reward += float(reward.item())

        a = int(action.item())
        if route[-1] != a or a != 0:
            route.append(a)
        if done.all():
            break

    terminal = sim.get_terminal_info()
    if route[-1] != 0:
        route.append(0)

    return {
        "route": route,
        "tour_length": -total_reward,
        "success": bool(terminal["success"][0].item()),
        "deadlock": bool(terminal["deadlock"][0].item()),
        "vehicle_count": int(terminal["vehicle_count"][0].item()),
    }


def _snapshot_sim(sim: VRPTW_Simulator) -> Dict[str, torch.Tensor]:
    return {
        "Q_cur": sim.Q_cur.clone(),
        "time_cur": sim.time_cur.clone(),
        "pos": sim.pos.clone(),
        "demand_left": sim.demand_left.clone(),
        "mask": sim.mask.clone(),
        "done": sim.done.clone(),
        "success": sim.success.clone(),
        "deadlock": sim.deadlock.clone(),
        "vehicle_count": sim.vehicle_count.clone(),
    }


def _restore_sim(sim: VRPTW_Simulator, state: Dict[str, torch.Tensor]):
    sim.Q_cur = state["Q_cur"].clone()
    sim.time_cur = state["time_cur"].clone()
    sim.pos = state["pos"].clone()
    sim.demand_left = state["demand_left"].clone()
    sim.mask = state["mask"].clone()
    sim.done = state["done"].clone()
    sim.success = state["success"].clone()
    sim.deadlock = state["deadlock"].clone()
    sim.vehicle_count = state["vehicle_count"].clone()


@torch.no_grad()
def beam_decode_single(
    actor: Actor,
    instance: Dict[str, Any],
    beam_size: int = 10,
    capacity_override: Optional[float] = None,
    max_vehicles: Optional[int] = None,
) -> Dict[str, Any]:
    n_customer = instance["loc"].size(1) - 1
    sim = VRPTW_Simulator(batch_size=1, n_customer=n_customer, max_vehicles=max_vehicles)
    if capacity_override is not None:
        sim.capacity = float(capacity_override)

    static, dynamic, _ = sim.reset(instance)
    init_hidden = actor.init_hidden(1, static.device)

    beams = [{
        "sim": _snapshot_sim(sim),
        "hidden": (init_hidden[0].clone(), init_hidden[1].clone()),
        "logp": 0.0,
        "reward": 0.0,
        "route": [0],
    }]

    max_steps = 4 * (n_customer + 1)
    for _ in range(max_steps):
        all_done = True
        candidates = []

        for beam in beams:
            _restore_sim(sim, beam["sim"])
            if sim.all_done():
                candidates.append(beam)
                continue

            all_done = False
            static, dynamic = sim.get_state()
            cur_pos = sim.pos.clone()
            mask = sim.get_mask()
            probs, hidden_new = actor(static, dynamic, cur_pos, mask, beam["hidden"])
            valid_actions = torch.nonzero(~mask[0], as_tuple=False).flatten()
            if valid_actions.numel() == 0:
                candidates.append(beam)
                continue

            valid_probs = probs[0, valid_actions]
            topk = min(beam_size, valid_actions.numel())
            top_vals, top_idx = torch.topk(valid_probs, k=topk)
            top_actions = valid_actions[top_idx]

            for prob, action in zip(top_vals.tolist(), top_actions.tolist()):
                if prob <= 0.0:
                    continue
                _restore_sim(sim, beam["sim"])
                _, _, reward, _, _ = sim.step(torch.tensor([action], device=device))

                new_route = list(beam["route"])
                if new_route[-1] != action or action != 0:
                    new_route.append(int(action))

                candidates.append({
                    "sim": _snapshot_sim(sim),
                    "hidden": (hidden_new[0].clone(), hidden_new[1].clone()),
                    "logp": beam["logp"] + math.log(max(prob, 1e-12)),
                    "reward": beam["reward"] + float(reward.item()),
                    "route": new_route,
                })

        if all_done:
            break
        candidates.sort(key=lambda x: x["logp"], reverse=True)
        beams = candidates[:beam_size]

    finished = []
    unfinished = []
    for beam in beams:
        _restore_sim(sim, beam["sim"])
        terminal = sim.get_terminal_info()
        route = list(beam["route"])
        if route[-1] != 0:
            route.append(0)
        result = {
            "route": route,
            "tour_length": -beam["reward"],
            "success": bool(terminal["success"][0].item()),
            "deadlock": bool(terminal["deadlock"][0].item()),
            "vehicle_count": int(terminal["vehicle_count"][0].item()),
            "logp": beam["logp"],
        }
        if sim.all_done():
            finished.append(result)
        else:
            unfinished.append(result)

    if finished:
        finished.sort(key=lambda x: (not x["success"], x["tour_length"], x["vehicle_count"], -x["logp"]))
        return finished[0]

    unfinished.sort(key=lambda x: (x["tour_length"], x["vehicle_count"], -x["logp"]))
    return unfinished[0]


def decode_instance(
    actor: Actor,
    instance: Dict[str, Any],
    decode: str,
    beam_size: int,
    capacity_override: Optional[float],
    max_vehicles: Optional[int],
) -> Dict[str, Any]:
    if decode == "greedy":
        return greedy_decode_single(actor, instance, capacity_override, max_vehicles)
    if decode == "beam":
        return beam_decode_single(actor, instance, beam_size, capacity_override, max_vehicles)
    raise ValueError(f"decode khong hop le: {decode}")

"""
[0, 4, 7, 0, 2, 5, 1, 0]

thành:

[0, 4, 7, 0]
[0, 2, 5, 1, 0]


"""
def split_route(route: Sequence[int]) -> List[List[int]]:
    routes: List[List[int]] = []
    current: List[int] = []
    for node in route:
        if not current:
            current = [int(node)]
            continue
        current.append(int(node))
        if node == 0:
            routes.append(current)
            current = [0]
    if len(current) > 1:
        if current[-1] != 0:
            current.append(0)
        routes.append(current)
    return [r for r in routes if any(node != 0 for node in r)]


def clone_routes(routes: Sequence[Sequence[int]]) -> List[List[int]]:
    return [list(route) for route in routes]


def normalize_routes(
    routes: Sequence[Sequence[int]],
    n_customer: int,
) -> Tuple[List[List[int]], Set[int]]:
    seen = set()
    normalized = []
    for route in routes:
        cleaned = [0]
        for node in route:
            node = int(node)
            if node == 0:
                continue
            if 1 <= node <= n_customer and node not in seen:
                cleaned.append(node)
                seen.add(node)
        cleaned.append(0)
        if len(cleaned) > 2:
            normalized.append(cleaned)
    missing = set(range(1, n_customer + 1)) - seen
    return normalized, missing


def build_solution_result(
    routes: Sequence[Sequence[int]],
    loc: torch.Tensor,
) -> Dict[str, Any]:
    flat = []
    total = 0.0
    normalized = []
    for route in routes:
        r = list(route)
        if len(r) <= 2:
            continue
        normalized.append(r)
        total += route_length(r, loc)
        if not flat:
            flat.extend(r)
        else:
            flat.extend(r[1:])
    return {
        "success": True,
        "deadlock": False,
        "tour_length": total,
        "vehicle_count": len(normalized),
        "routes": normalized,
        "route": flat if flat else [0],
    }


def solution_key(result: Dict[str, Any]) -> Tuple[bool, float, int]:
    return (
        not bool(result["success"]),
        float(result["tour_length"]),
        int(result["vehicle_count"]),
    )


def remove_customers_from_routes(
    routes: Sequence[Sequence[int]],
    to_remove: Set[int],
) -> List[List[int]]:
    reduced = []
    for route in routes:
        kept = [0] + [node for node in route[1:-1] if node not in to_remove] + [0]
        if len(kept) > 2:
            reduced.append(kept)
    return reduced


def collect_insertions_for_customer(
    routes: Sequence[Sequence[int]],
    customer: int,
    loc,
    demand,
    service_time,
    te,
    tl,
    capacity: float,
    v: float,
) -> List[Tuple[float, int, int]]:
    options = []
    for route_idx, route in enumerate(routes):
        for pos in range(1, len(route)):
            ok, added = feasible_insertion(route, customer, pos, loc, demand, service_time, te, tl, capacity, v)
            if ok:
                options.append((float(added), route_idx, pos))
    single_route = [0, customer, 0]
    single_ok, _ = simulate_route(single_route, loc, demand, service_time, te, tl, capacity, v)
    if single_ok:
        options.append((route_length(single_route, loc), -1, 1))
    options.sort(key=lambda x: (x[0], x[1], x[2]))
    return options


def regret_repair(
    partial_routes: Sequence[Sequence[int]],
    missing_customers: Set[int],
    loc,
    demand,
    service_time,
    te,
    tl,
    capacity: float,
    v: float,
    rng: random.Random,
) -> Optional[List[List[int]]]:
    routes = clone_routes(partial_routes)
    unserved = set(missing_customers)

    while unserved:
        candidates = []
        for cust in list(unserved):
            options = collect_insertions_for_customer(
                routes,
                cust,
                loc,
                demand,
                service_time,
                te,
                tl,
                capacity,
                v,
            )
            if not options:
                continue
            best_added, best_route_idx, best_pos = options[0]
            second_added = options[1][0] if len(options) > 1 else best_added
            candidates.append({
                "cust": cust,
                "best_added": best_added,
                "regret": second_added - best_added,
                "route_idx": best_route_idx,
                "pos": best_pos,
            })

        if not candidates:
            return None

        candidates.sort(key=lambda x: (-x["regret"], x["best_added"], x["cust"]))
        best_pool = candidates[: min(3, len(candidates))]
        chosen = rng.choice(best_pool)

        if chosen["route_idx"] == -1:
            routes.append([0, chosen["cust"], 0])
        else:
            route = routes[chosen["route_idx"]]
            routes[chosen["route_idx"]] = route[:chosen["pos"]] + [chosen["cust"]] + route[chosen["pos"]:]
        unserved.remove(chosen["cust"])

    return routes


def destroy_repair_iteration(
    routes: Sequence[Sequence[int]],
    n_customer: int,
    destroy_count: int,
    loc,
    demand,
    service_time,
    te,
    tl,
    capacity: float,
    v: float,
    rng: random.Random,
) -> Optional[List[List[int]]]:
    present = []
    for route in routes:
        present.extend(route[1:-1])
    if not present:
        return None

    destroy_count = max(1, min(destroy_count, len(present)))
    removed = set(rng.sample(present, destroy_count))
    partial = remove_customers_from_routes(routes, removed)
    return regret_repair(partial, removed, loc, demand, service_time, te, tl, capacity, v, rng)


"""
Trong run_lns(...), mỗi vòng lặp:

chọn ngẫu nhiên một số customer để bỏ ra khỏi lời giải
số lượng bỏ ra là destroy_count, tính từ destroy_ratio * n_customer
Ý tưởng LNS là: không tối ưu toàn bộ từ đầu, mà phá một lân cận lớn của nghiệm hiện tại để thoát khỏi local optimum
"""
def run_lns(
    initial_routes: Sequence[Sequence[int]],
    n_customer: int,
    loc,
    demand,
    service_time,
    te,
    tl,
    capacity: float,
    v: float,
    iterations: int,
    destroy_ratio: float,
    seed: int,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    normalized_routes, missing = normalize_routes(initial_routes, n_customer)
    repaired = regret_repair(normalized_routes, missing, loc, demand, service_time, te, tl, capacity, v, rng)
    if repaired is None:
        return {
            "success": False,
            "deadlock": True,
            "tour_length": 1e9,
            "vehicle_count": len(normalized_routes),
            "routes": normalized_routes,
            "route": [0],
        }

    current = build_solution_result(repaired, loc)
    best = current
    destroy_count = max(1, int(round(destroy_ratio * n_customer)))

    temperature = max(1e-6, current["tour_length"] * 0.05)
    cooling = 0.995

    for _ in range(max(1, iterations)):
        candidate_routes = destroy_repair_iteration(
            current["routes"],
            n_customer,
            destroy_count,
            loc,
            demand,
            service_time,
            te,
            tl,
            capacity,
            v,
            rng,
        )
        if candidate_routes is None:
            temperature *= cooling
            continue

        candidate = build_solution_result(candidate_routes, loc)
        delta = float(candidate["tour_length"]) - float(current["tour_length"])
        accept = delta <= 0.0 or rng.random() < math.exp(-delta / max(temperature, 1e-6))
        if accept:
            current = candidate
        if solution_key(candidate) < solution_key(best):
            best = candidate
        temperature *= cooling

    return best


def solve_drl_lns_instance(
    actor: Actor,
    instance: Dict[str, Any],
    decode: str,
    beam_size: int,
    capacity_override: Optional[float],
    max_vehicles: Optional[int],
    lns_iterations: int,
    destroy_ratio: float,
    seed: int,
) -> Dict[str, Any]:
    loc, demand, service_time, te, tl, v = instance_to_cpu_arrays(instance)
    n_customer = loc.size(0) - 1
    capacity = float(capacity_override) if capacity_override is not None else CAPACITY_MAP.get(n_customer, 30.0)

    drl_result = decode_instance(actor, instance, decode, beam_size, capacity_override, max_vehicles)
    initial_routes = split_route(drl_result["route"])
    lns_result = run_lns(
        initial_routes,
        n_customer,
        loc,
        demand,
        service_time,
        te,
        tl,
        capacity,
        v,
        iterations=lns_iterations,
        destroy_ratio=destroy_ratio,
        seed=seed,
    )
    return {
        "drl": drl_result,
        "lns": lns_result,
    }


def evaluate_cohort(
    actor: Actor,
    cohort: Dict[str, Any],
    decode: str,
    beam_size: int,
    max_instances: int,
    capacity_override: Optional[float],
    max_vehicles: Optional[int],
    lns_iterations: int,
    destroy_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], float]:
    num_instances = min(max_instances, int(cohort["loc"].size(0)))
    rows = []
    t0 = time.perf_counter()

    for idx in range(num_instances):
        instance = slice_single_instance(cohort, idx)
        out = solve_drl_lns_instance(
            actor=actor,
            instance=instance,
            decode=decode,
            beam_size=beam_size,
            capacity_override=capacity_override,
            max_vehicles=max_vehicles,
            lns_iterations=lns_iterations,
            destroy_ratio=destroy_ratio,
            seed=seed + idx,
        )
        drl = out["drl"]
        lns = out["lns"]
        rows.append({
            "instance_idx": idx,
            "drl_success": bool(drl["success"]),
            "drl_deadlock": bool(drl["deadlock"]),
            "drl_tour_length": float(drl["tour_length"]),
            "drl_vehicle_count": int(drl["vehicle_count"]),
            "lns_success": bool(lns["success"]),
            "lns_deadlock": bool(lns["deadlock"]),
            "lns_tour_length": float(lns["tour_length"]),
            "lns_vehicle_count": int(lns["vehicle_count"]),
            "improvement": float(drl["tour_length"]) - float(lns["tour_length"]),
        })

    return rows, time.perf_counter() - t0


def save_csv(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Ket hop DRL voi Large Neighborhood Search cho VRPTW cohort.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--cohort", type=str, required=True)
    parser.add_argument("--decode", type=str, default="greedy", choices=["greedy", "beam"])
    parser.add_argument("--beam_size", type=int, default=5)
    parser.add_argument("--max_instances", type=int, default=50)
    parser.add_argument("--capacity", type=float, default=None)
    parser.add_argument("--max_vehicles", type=int, default=None)
    parser.add_argument("--lns_iterations", type=int, default=200)
    parser.add_argument("--destroy_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--save_csv", type=str, default=None)
    args = parser.parse_args()

    actor, _ = load_checkpoint(args.checkpoint)
    cohort = load_drl_cohort(args.cohort)

    rows, elapsed = evaluate_cohort(
        actor=actor,
        cohort=cohort,
        decode=args.decode,
        beam_size=args.beam_size,
        max_instances=args.max_instances,
        capacity_override=args.capacity,
        max_vehicles=args.max_vehicles,
        lns_iterations=args.lns_iterations,
        destroy_ratio=args.destroy_ratio,
        seed=args.seed,
    )

    if rows:
        avg_drl = sum(r["drl_tour_length"] for r in rows) / len(rows)
        avg_lns = sum(r["lns_tour_length"] for r in rows) / len(rows)
        drl_success = sum(1 for r in rows if r["drl_success"]) / len(rows)
        lns_success = sum(1 for r in rows if r["lns_success"]) / len(rows)
        avg_improvement = sum(r["improvement"] for r in rows) / len(rows)

        print("=" * 80)
        print(f"Checkpoint             : {args.checkpoint}")
        print(f"Cohort                 : {args.cohort}")
        print(f"Decode                 : {args.decode}")
        print(f"Beam size              : {args.beam_size if args.decode == 'beam' else 1}")
        print(f"Instances              : {len(rows)}")
        print(f"LNS iterations         : {args.lns_iterations}")
        print(f"Destroy ratio          : {args.destroy_ratio:.3f}")
        print(f"DRL success rate       : {drl_success:.4f}")
        print(f"LNS success rate       : {lns_success:.4f}")
        print(f"Avg DRL length         : {avg_drl:.6f}")
        print(f"Avg LNS length         : {avg_lns:.6f}")
        print(f"Avg improvement        : {avg_improvement:.6f}")
        print(f"Total time (sec)       : {elapsed:.4f}")
        print("=" * 80)

    if args.save_csv and rows:
        save_csv(args.save_csv, rows)
        print(f"Saved CSV: {args.save_csv}")


if __name__ == "__main__":
    main()
