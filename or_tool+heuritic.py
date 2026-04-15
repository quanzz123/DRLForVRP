import argparse
import csv
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from eval_heuristics_table2 import (  # noqa: E402
    CAPACITY_MAP,
    instance_to_cpu_arrays,
    load_cohort,
    solve_instance,
)

try:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Thieu package `ortools`. Cai bang lenh: pip install ortools"
    ) from exc


SCALE = 1000


def to_int(value: float) -> int:
    return int(round(float(value) * SCALE))


def build_or_tools_data(instance: Dict[str, Any], capacity: float) -> Dict[str, Any]:
    loc, demand, service_time, te, tl, v = instance_to_cpu_arrays(instance)
    n_nodes = loc.size(0)

    distance_matrix = []
    time_matrix = []
    for i in range(n_nodes):
        d_row = []
        t_row = []
        for j in range(n_nodes):
            dist = float(torch.norm(loc[i] - loc[j], p=2).item())
            d_row.append(to_int(dist))
            t_row.append(to_int(dist / v + float(service_time[j].item())))
        distance_matrix.append(d_row)
        time_matrix.append(t_row)

    data = {
        "distance_matrix": distance_matrix,
        "time_matrix": time_matrix,
        "demands": [to_int(float(x.item())) for x in demand],
        "service_time": [to_int(float(x.item())) for x in service_time],
        "time_windows": [
            (to_int(float(te[i].item())), to_int(float(tl[i].item())))
            for i in range(n_nodes)
        ],
        "vehicle_capacity": to_int(capacity),
        "num_vehicles": max(1, n_nodes - 1),
        "depot": 0,
    }
    data["demands"][0] = 0
    return data


def routes_from_heuristic_result(result: Dict[str, Any]) -> List[List[int]]:
    routes = []
    for route in result.get("routes", []):
        customers = [node for node in route if node != 0]
        if customers:
            routes.append(customers)
    return routes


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

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    def demand_callback(from_index: int) -> int:
        from_node = manager.IndexToNode(from_index)
        return data["demands"][from_node]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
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

    time_callback_index = routing.RegisterTransitCallback(time_callback)
    routing.AddDimension(
        time_callback_index,
        to_int(1000.0),
        to_int(10000.0),
        False,
        "Time",
    )

    time_dimension = routing.GetDimensionOrDie("Time")
    for node, (start, end) in enumerate(data["time_windows"]):
        index = manager.NodeToIndex(node)
        time_dimension.CumulVar(index).SetRange(start, end)

    for vehicle_id in range(data["num_vehicles"]):
        start_index = routing.Start(vehicle_id)
        end_index = routing.End(vehicle_id)
        depot_start, depot_end = data["time_windows"][data["depot"]]
        time_dimension.CumulVar(start_index).SetRange(depot_start, depot_end)
        time_dimension.CumulVar(end_index).SetRange(depot_start, to_int(10000.0))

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


def assignment_from_heuristic(
    manager,
    routing,
    heuristic_routes: Sequence[Sequence[int]],
):
    if not heuristic_routes:
        return None
    try:
        return routing.ReadAssignmentFromRoutes(
            [list(route) for route in heuristic_routes],
            True,
        )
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


def solve_with_heuristic_and_ortools(
    instance: Dict[str, Any],
    heuristic_method: str,
    n_customer: int,
    seed: int,
    ri_restarts: int,
    time_limit_sec: int,
    first_solution_strategy: str,
    local_search_metaheuristic: str,
) -> Dict[str, Any]:
    capacity = CAPACITY_MAP.get(n_customer, 30.0)
    heuristic_result = solve_instance(
        instance,
        method=heuristic_method,
        n_customer=n_customer,
        seed=seed,
        ri_restarts=ri_restarts,
    )

    data = build_or_tools_data(instance, capacity)
    manager, routing = create_routing_model(data)
    search_params = build_search_parameters(
        first_solution_strategy=first_solution_strategy,
        local_search_metaheuristic=local_search_metaheuristic,
        time_limit_sec=time_limit_sec,
    )

    heuristic_routes = routes_from_heuristic_result(heuristic_result)
    assignment = assignment_from_heuristic(manager, routing, heuristic_routes)
    if assignment is not None:
        assignment = routing.SolveFromAssignmentWithParameters(assignment, search_params)
    else:
        assignment = routing.SolveWithParameters(search_params)

    ortools_result = extract_solution(manager, routing, assignment)
    return {
        "heuristic": heuristic_result,
        "ortools": ortools_result,
        "used_heuristic_routes": heuristic_routes,
    }


def evaluate_cohort(
    instances: List[Dict[str, Any]],
    heuristic_method: str,
    n_customer: int,
    max_instances: Optional[int],
    seed: int,
    ri_restarts: int,
    time_limit_sec: int,
    first_solution_strategy: str,
    local_search_metaheuristic: str,
):
    if max_instances is not None:
        instances = instances[:max_instances]

    rows = []
    t0 = time.perf_counter()

    for idx, instance in enumerate(instances):
        out = solve_with_heuristic_and_ortools(
            instance=instance,
            heuristic_method=heuristic_method,
            n_customer=n_customer,
            seed=seed + idx,
            ri_restarts=ri_restarts,
            time_limit_sec=time_limit_sec,
            first_solution_strategy=first_solution_strategy,
            local_search_metaheuristic=local_search_metaheuristic,
        )
        heur = out["heuristic"]
        ort = out["ortools"]
        rows.append(
            {
                "instance_idx": idx,
                "heuristic_success": bool(heur["success"]),
                "heuristic_tour_length": float(heur["tour_length"]),
                "heuristic_vehicle_count": int(heur["vehicle_count"]),
                "ortools_success": bool(ort["success"]),
                "ortools_tour_length": float(ort["tour_length"]),
                "ortools_vehicle_count": int(ort["vehicle_count"]),
                "improvement": float(heur["tour_length"]) - float(ort["tour_length"]),
            }
        )

    elapsed = time.perf_counter() - t0
    return rows, elapsed


def save_csv(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Ket hop heuristic va OR-Tools cho VRPTW cohort.")
    parser.add_argument("--cohort", type=str, required=True)
    parser.add_argument("--method", type=str, default="ni", choices=["nn", "ni", "ri"])
    parser.add_argument("--max_instances", type=int, default=None)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--ri_restarts", type=int, default=16)
    parser.add_argument("--time_limit_sec", type=int, default=5)
    parser.add_argument(
        "--first_solution_strategy",
        type=str,
        default="PATH_CHEAPEST_ARC",
    )
    parser.add_argument(
        "--local_search_metaheuristic",
        type=str,
        default="GUIDED_LOCAL_SEARCH",
    )
    parser.add_argument("--save_csv", type=str, default=None)
    args = parser.parse_args()

    instances, meta = load_cohort(args.cohort)
    n_customer = meta.get("n_customer", instances[0]["loc"].size(1) - 1)

    rows, elapsed = evaluate_cohort(
        instances=instances,
        heuristic_method=args.method,
        n_customer=n_customer,
        max_instances=args.max_instances,
        seed=args.seed,
        ri_restarts=args.ri_restarts,
        time_limit_sec=args.time_limit_sec,
        first_solution_strategy=args.first_solution_strategy,
        local_search_metaheuristic=args.local_search_metaheuristic,
    )

    if rows:
        avg_heur = sum(r["heuristic_tour_length"] for r in rows) / len(rows)
        avg_ort = sum(r["ortools_tour_length"] for r in rows) / len(rows)
        heur_success = sum(1 for r in rows if r["heuristic_success"]) / len(rows)
        ort_success = sum(1 for r in rows if r["ortools_success"]) / len(rows)
        avg_improvement = sum(r["improvement"] for r in rows) / len(rows)

        print("=" * 80)
        print(f"Cohort                 : {args.cohort}")
        print(f"Heuristic              : {args.method}")
        print(f"Instances              : {len(rows)}")
        print(f"Heuristic success rate : {heur_success:.4f}")
        print(f"OR-Tools success rate  : {ort_success:.4f}")
        print(f"Avg heuristic length   : {avg_heur:.6f}")
        print(f"Avg OR-Tools length    : {avg_ort:.6f}")
        print(f"Avg improvement        : {avg_improvement:.6f}")
        print(f"Total time (sec)       : {elapsed:.4f}")
        print("=" * 80)

    if args.save_csv and rows:
        save_csv(args.save_csv, rows)
        print(f"Saved CSV: {args.save_csv}")


if __name__ == "__main__":
    main()
