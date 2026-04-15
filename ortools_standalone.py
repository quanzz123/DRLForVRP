import argparse
import csv
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from eval_heuristics_table2 import CAPACITY_MAP, instance_to_cpu_arrays, load_cohort

try:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Thieu package `ortools`. Cai bang lenh: python -m pip install ortools"
    ) from exc


SCALE = 1000


def to_int(value: float) -> int:
    return int(round(float(value) * SCALE))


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
        "time_windows": [
            (to_int(float(te[i].item())), to_int(float(tl[i].item())))
            for i in range(n_nodes)
        ],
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


def solve_instance_with_ortools(
    instance: Dict[str, Any],
    n_customer: int,
    time_limit_sec: int,
    first_solution_strategy: str,
    local_search_metaheuristic: str,
) -> Dict[str, Any]:
    capacity = CAPACITY_MAP.get(n_customer, 30.0)
    data = build_or_tools_data(instance, capacity)
    manager, routing = create_routing_model(data)
    params = build_search_parameters(
        first_solution_strategy=first_solution_strategy,
        local_search_metaheuristic=local_search_metaheuristic,
        time_limit_sec=time_limit_sec,
    )
    assignment = routing.SolveWithParameters(params)
    return extract_solution(manager, routing, assignment)


def evaluate_cohort(
    instances: List[Dict[str, Any]],
    n_customer: int,
    max_instances: Optional[int],
    time_limit_sec: int,
    first_solution_strategy: str,
    local_search_metaheuristic: str,
) -> Tuple[List[Dict[str, Any]], float]:
    if max_instances is not None:
        instances = instances[:max_instances]

    rows = []
    t0 = time.perf_counter()

    for idx, instance in enumerate(instances):
        result = solve_instance_with_ortools(
            instance=instance,
            n_customer=n_customer,
            time_limit_sec=time_limit_sec,
            first_solution_strategy=first_solution_strategy,
            local_search_metaheuristic=local_search_metaheuristic,
        )
        rows.append({
            "instance_idx": idx,
            "ortools_success": bool(result["success"]),
            "ortools_deadlock": bool(result["deadlock"]),
            "ortools_tour_length": float(result["tour_length"]),
            "ortools_vehicle_count": int(result["vehicle_count"]),
            "route": " ".join(map(str, result["route"])),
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
    parser = argparse.ArgumentParser(description="Chay OR-Tools doc lap tren tung cohort VRPTW.")
    parser.add_argument("--cohort", type=str, required=True)
    parser.add_argument("--max_instances", type=int, default=None)
    parser.add_argument("--time_limit_sec", type=int, default=5)
    parser.add_argument("--first_solution_strategy", type=str, default="PATH_CHEAPEST_ARC")
    parser.add_argument("--local_search_metaheuristic", type=str, default="GUIDED_LOCAL_SEARCH")
    parser.add_argument("--save_csv", type=str, default=None)
    args = parser.parse_args()

    instances, meta = load_cohort(args.cohort)
    n_customer = meta.get("n_customer", instances[0]["loc"].size(1) - 1)

    rows, elapsed = evaluate_cohort(
        instances=instances,
        n_customer=n_customer,
        max_instances=args.max_instances,
        time_limit_sec=args.time_limit_sec,
        first_solution_strategy=args.first_solution_strategy,
        local_search_metaheuristic=args.local_search_metaheuristic,
    )

    if rows:
        success_rate = sum(1 for r in rows if r["ortools_success"]) / len(rows)
        avg_length = sum(r["ortools_tour_length"] for r in rows) / len(rows)
        avg_vehicles = sum(r["ortools_vehicle_count"] for r in rows) / len(rows)

        print("=" * 80)
        print(f"Cohort                 : {args.cohort}")
        print(f"Instances              : {len(rows)}")
        print(f"First solution         : {args.first_solution_strategy}")
        print(f"Local search           : {args.local_search_metaheuristic}")
        print(f"Success rate           : {success_rate:.4f}")
        print(f"Average tour length    : {avg_length:.6f}")
        print(f"Average vehicle count  : {avg_vehicles:.4f}")
        print(f"Total time (sec)       : {elapsed:.4f}")
        print("=" * 80)

    if args.save_csv and rows:
        save_csv(args.save_csv, rows)
        print(f"Saved CSV: {args.save_csv}")


if __name__ == "__main__":
    main()
