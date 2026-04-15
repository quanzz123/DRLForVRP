import argparse
import csv
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from actor import Actor
from eval_heuristics_table2 import CAPACITY_MAP, instance_to_cpu_arrays
from simulator import VRPTW_Simulator
from utils import device

try:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Thieu package `ortools`. Cai bang lenh: python -m pip install ortools"
    ) from exc


SCALE = 1000


def to_int(value: float) -> int:
    return int(round(float(value) * SCALE))


def load_drl_cohort(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Khong tim thay cohort: {path}")
    cohort = torch.load(path, map_location="cpu")
    required = ["loc", "demand", "service_time", "te", "tl", "v"]
    for key in required:
        if key not in cohort:
            raise KeyError(f"Cohort thieu key `{key}`")
    return cohort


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


def slice_single_instance(cohort: Dict, idx: int) -> Dict:
    out = {}
    for k, v in cohort.items():
        if torch.is_tensor(v) and v.ndim >= 1 and v.size(0) == cohort["loc"].size(0):
            out[k] = v[idx:idx + 1].to(device)
        else:
            out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def split_route_to_customers(route: Sequence[int]) -> List[List[int]]:
    routes: List[List[int]] = []
    current: List[int] = []
    for node in route:
        if node == 0:
            if current:
                routes.append(current)
                current = []
        else:
            current.append(int(node))
    if current:
        routes.append(current)
    return routes


@torch.no_grad()
def greedy_decode_single(
    actor: Actor,
    instance: Dict,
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
    instance: Dict,
    beam_size: int = 10,
    capacity_override: Optional[float] = None,
    max_vehicles: Optional[int] = None,
) -> Dict[str, Any]:
    n_customer = instance["loc"].size(1) - 1
    sim = VRPTW_Simulator(batch_size=1, n_customer=n_customer, max_vehicles=max_vehicles)
    if capacity_override is not None:
        sim.capacity = float(capacity_override)

    static, dynamic, cur_pos = sim.reset(instance)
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
    instance: Dict,
    decode: str,
    beam_size: int,
    capacity_override: Optional[float],
    max_vehicles: Optional[int],
) -> Dict[str, Any]:
    if decode == "greedy":
        return greedy_decode_single(
            actor,
            instance,
            capacity_override=capacity_override,
            max_vehicles=max_vehicles,
        )
    if decode == "beam":
        return beam_decode_single(
            actor,
            instance,
            beam_size=beam_size,
            capacity_override=capacity_override,
            max_vehicles=max_vehicles,
        )
    raise ValueError(f"decode khong hop le: {decode}")


def build_or_tools_data(instance: Dict[str, Any], capacity: float) -> Dict[str, Any]:
    loc, demand, service_time, te, tl, v = instance_to_cpu_arrays(instance)
    n_nodes = loc.size(0)

    distance_matrix = []
    for i in range(n_nodes):
        row = []
        for j in range(n_nodes):
            dist = float(torch.norm(loc[i] - loc[j], p=2).item())
            row.append(to_int(dist))
        distance_matrix.append(row)

    data = {
        "distance_matrix": distance_matrix,
        "demands": [to_int(float(x.item())) for x in demand],
        "service_time": [to_int(float(x.item())) for x in service_time],
        "time_windows": [(to_int(float(te[i].item())), to_int(float(tl[i].item()))) for i in range(n_nodes)],
        "vehicle_capacity": to_int(capacity),
        "num_vehicles": max(1, n_nodes - 1),
        "depot": 0,
        "speed": float(v),
    }
    data["demands"][0] = 0
    return data


def create_routing_model(data: Dict[str, Any]):
    manager = pywrapcp.RoutingIndexManager(
        len(data["distance_matrix"]),
        data["num_vehicles"],
        data["depot"],
    )
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return data["distance_matrix"][from_node][to_node]

    distance_cb = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(distance_cb)

    def demand_callback(from_index: int) -> int:
        return data["demands"][manager.IndexToNode(from_index)]

    demand_cb = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_cb,
        0,
        [data["vehicle_capacity"]] * data["num_vehicles"],
        True,
        "Capacity",
    )

    def time_callback(from_index: int, to_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        travel = data["distance_matrix"][from_node][to_node]
        service = data["service_time"][from_node]
        return travel + service

    time_cb = routing.RegisterTransitCallback(time_callback)
    routing.AddDimension(
        time_cb,
        to_int(1000.0),
        to_int(10000.0),
        False,
        "Time",
    )

    time_dim = routing.GetDimensionOrDie("Time")
    for node, (start, end) in enumerate(data["time_windows"]):
        time_dim.CumulVar(manager.NodeToIndex(node)).SetRange(start, end)

    depot_start, depot_end = data["time_windows"][data["depot"]]
    for vehicle_id in range(data["num_vehicles"]):
        time_dim.CumulVar(routing.Start(vehicle_id)).SetRange(depot_start, depot_end)
        time_dim.CumulVar(routing.End(vehicle_id)).SetRange(depot_start, to_int(10000.0))

    penalty = to_int(1000.0)
    for node in range(1, len(data["distance_matrix"])):
        routing.AddDisjunction([manager.NodeToIndex(node)], penalty)

    return manager, routing


def build_search_parameters(
    first_solution_strategy: str,
    local_search_metaheuristic: str,
    time_limit_sec: int,
):
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.time_limit.seconds = int(time_limit_sec)
    params.log_search = False
    params.first_solution_strategy = getattr(
        routing_enums_pb2.FirstSolutionStrategy,
        first_solution_strategy,
    )
    params.local_search_metaheuristic = getattr(
        routing_enums_pb2.LocalSearchMetaheuristic,
        local_search_metaheuristic,
    )
    return params


def assignment_from_routes(manager, routing, routes: Sequence[Sequence[int]]):
    if not routes:
        return None
    try:
        return routing.ReadAssignmentFromRoutes([list(route) for route in routes], True)
    except Exception:
        return None


def extract_solution(manager, routing, assignment) -> Dict[str, Any]:
    if assignment is None:
        return {
            "success": False,
            "deadlock": True,
            "tour_length": 1e9,
            "vehicle_count": 0,
            "routes": [],
            "route": [0],
        }

    routes = []
    full_route = []
    total_cost = 0

    for vehicle_id in range(routing.vehicles()):
        index = routing.Start(vehicle_id)
        route = [0]
        used = False
        while not routing.IsEnd(index):
            next_index = assignment.Value(routing.NextVar(index))
            next_node = manager.IndexToNode(next_index)
            total_cost += routing.GetArcCostForVehicle(index, next_index, vehicle_id)
            index = next_index
            if not routing.IsEnd(index):
                route.append(next_node)
                if next_node != 0:
                    used = True
        route.append(0)
        if used:
            routes.append(route)
            if not full_route:
                full_route.extend(route)
            else:
                full_route.extend(route[1:])

    return {
        "success": True,
        "deadlock": False,
        "tour_length": total_cost / SCALE,
        "vehicle_count": len(routes),
        "routes": routes,
        "route": full_route if full_route else [0],
    }


def solve_with_drl_and_ortools(
    actor: Actor,
    instance: Dict,
    n_customer: int,
    decode: str,
    beam_size: int,
    time_limit_sec: int,
    first_solution_strategy: str,
    local_search_metaheuristic: str,
    capacity_override: Optional[float],
    max_vehicles: Optional[int],
) -> Dict[str, Any]:
    capacity = float(capacity_override) if capacity_override is not None else CAPACITY_MAP.get(n_customer, 30.0)
    drl_result = decode_instance(
        actor=actor,
        instance=instance,
        decode=decode,
        beam_size=beam_size,
        capacity_override=capacity_override,
        max_vehicles=max_vehicles,
    )

    data = build_or_tools_data(instance, capacity)
    manager, routing = create_routing_model(data)
    search_params = build_search_parameters(
        first_solution_strategy=first_solution_strategy,
        local_search_metaheuristic=local_search_metaheuristic,
        time_limit_sec=time_limit_sec,
    )

    drl_routes = split_route_to_customers(drl_result["route"])
    assignment = assignment_from_routes(manager, routing, drl_routes)
    if assignment is not None:
        assignment = routing.SolveFromAssignmentWithParameters(assignment, search_params)
    else:
        assignment = routing.SolveWithParameters(search_params)

    ortools_result = extract_solution(manager, routing, assignment)
    return {
        "drl": drl_result,
        "ortools": ortools_result,
        "used_drl_routes": drl_routes,
    }


def evaluate_cohort(
    actor: Actor,
    cohort: Dict,
    decode: str,
    beam_size: int,
    max_instances: int,
    time_limit_sec: int,
    first_solution_strategy: str,
    local_search_metaheuristic: str,
    capacity_override: Optional[float],
    max_vehicles: Optional[int],
) -> Tuple[List[Dict[str, Any]], float]:
    num_instances = min(max_instances, int(cohort["loc"].size(0)))
    rows = []
    t0 = time.perf_counter()

    for idx in range(num_instances):
        instance = slice_single_instance(cohort, idx)
        n_customer = instance["loc"].size(1) - 1
        out = solve_with_drl_and_ortools(
            actor=actor,
            instance=instance,
            n_customer=n_customer,
            decode=decode,
            beam_size=beam_size,
            time_limit_sec=time_limit_sec,
            first_solution_strategy=first_solution_strategy,
            local_search_metaheuristic=local_search_metaheuristic,
            capacity_override=capacity_override,
            max_vehicles=max_vehicles,
        )
        drl = out["drl"]
        ort = out["ortools"]
        rows.append({
            "instance_idx": idx,
            "drl_success": bool(drl["success"]),
            "drl_deadlock": bool(drl["deadlock"]),
            "drl_tour_length": float(drl["tour_length"]),
            "drl_vehicle_count": int(drl["vehicle_count"]),
            "ortools_success": bool(ort["success"]),
            "ortools_deadlock": bool(ort["deadlock"]),
            "ortools_tour_length": float(ort["tour_length"]),
            "ortools_vehicle_count": int(ort["vehicle_count"]),
            "improvement": float(drl["tour_length"]) - float(ort["tour_length"]),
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
    parser = argparse.ArgumentParser(description="Ket hop DRL va OR-Tools cho VRPTW cohort.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--cohort", type=str, required=True)
    parser.add_argument("--decode", type=str, default="greedy", choices=["greedy", "beam"])
    parser.add_argument("--beam_size", type=int, default=5)
    parser.add_argument("--max_instances", type=int, default=50)
    parser.add_argument("--time_limit_sec", type=int, default=5)
    parser.add_argument("--capacity", type=float, default=None)
    parser.add_argument("--max_vehicles", type=int, default=None)
    parser.add_argument("--first_solution_strategy", type=str, default="PATH_CHEAPEST_ARC")
    parser.add_argument("--local_search_metaheuristic", type=str, default="GUIDED_LOCAL_SEARCH")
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
        time_limit_sec=args.time_limit_sec,
        first_solution_strategy=args.first_solution_strategy,
        local_search_metaheuristic=args.local_search_metaheuristic,
        capacity_override=args.capacity,
        max_vehicles=args.max_vehicles,
    )

    if rows:
        avg_drl = sum(r["drl_tour_length"] for r in rows) / len(rows)
        avg_ort = sum(r["ortools_tour_length"] for r in rows) / len(rows)
        drl_success = sum(1 for r in rows if r["drl_success"]) / len(rows)
        ort_success = sum(1 for r in rows if r["ortools_success"]) / len(rows)
        avg_improvement = sum(r["improvement"] for r in rows) / len(rows)

        print("=" * 80)
        print(f"Checkpoint             : {args.checkpoint}")
        print(f"Cohort                 : {args.cohort}")
        print(f"Decode                 : {args.decode}")
        print(f"Beam size              : {args.beam_size if args.decode == 'beam' else 1}")
        print(f"Instances              : {len(rows)}")
        print(f"DRL success rate       : {drl_success:.4f}")
        print(f"OR-Tools success rate  : {ort_success:.4f}")
        print(f"Avg DRL length         : {avg_drl:.6f}")
        print(f"Avg OR-Tools length    : {avg_ort:.6f}")
        print(f"Avg improvement        : {avg_improvement:.6f}")
        print(f"Total time (sec)       : {elapsed:.4f}")
        print("=" * 80)

    if args.save_csv and rows:
        save_csv(args.save_csv, rows)
        print(f"Saved CSV: {args.save_csv}")


if __name__ == "__main__":
    main()
