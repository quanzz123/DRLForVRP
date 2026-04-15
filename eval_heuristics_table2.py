import argparse
import csv
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import torch


CAPACITY_MAP = {
    20: 30.0,
    50: 40.0,
    100: 50.0,
}


def load_cohort(cohort_path: str):
    if not os.path.exists(cohort_path):
        raise FileNotFoundError(f"Khong tim thay cohort: {cohort_path}")

    obj = torch.load(cohort_path, map_location="cpu")

    meta = {}
    if isinstance(obj, dict) and "instances" in obj:
        instances = obj["instances"]
        meta["problem"] = obj.get("problem", "vrptw")
        meta["n_customer"] = obj.get("n_customer", instances[0]["loc"].size(1) - 1)
        return instances, meta

    if isinstance(obj, list):
        instances = obj
        meta["problem"] = "vrptw"
        meta["n_customer"] = instances[0]["loc"].size(1) - 1
        return instances, meta

    if isinstance(obj, dict):
        required = ["loc", "demand", "service_time", "te", "tl"]
        if not all(k in obj for k in required):
            raise ValueError("Khong nhan ra format cohort .pt")
        num_instances = obj["loc"].size(0)
        instances = []
        for i in range(num_instances):
            inst = {
                "loc": obj["loc"][i:i + 1],
                "demand": obj["demand"][i:i + 1],
                "service_time": obj["service_time"][i:i + 1],
                "te": obj["te"][i:i + 1],
                "tl": obj["tl"][i:i + 1],
                "v": obj.get("v", torch.tensor(1.0)),
            }
            if "T" in obj:
                inst["T"] = obj["T"]
            instances.append(inst)
        meta["problem"] = obj.get("problem", "vrptw")
        meta["n_customer"] = obj.get("n_customer", instances[0]["loc"].size(1) - 1)
        return instances, meta

    raise ValueError("Format cohort .pt khong duoc ho tro")


def instance_to_cpu_arrays(instance: Dict[str, Any]):
    loc = instance["loc"][0].detach().cpu().float()
    demand = instance["demand"][0].detach().cpu().float()
    service_time = instance["service_time"][0].detach().cpu().float()
    te = instance["te"][0].detach().cpu().float()
    tl = instance["tl"][0].detach().cpu().float()
    v = instance.get("v", torch.tensor(1.0))
    if torch.is_tensor(v):
        if v.ndim == 0:
            v = float(v.item())
        else:
            v = float(v.reshape(-1)[0].item())
    else:
        v = float(v)
    return loc, demand, service_time, te, tl, v


def euclidean(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.norm(a - b, p=2).item())


def route_length(route: List[int], loc: torch.Tensor) -> float:
    total = 0.0
    for i in range(len(route) - 1):
        total += euclidean(loc[route[i]], loc[route[i + 1]])
    return total


def simulate_route(
    route: List[int],
    loc,
    demand,
    service_time,
    te,
    tl,
    capacity: float,
    v: float,
) -> Tuple[bool, float]:
    q = capacity
    t = 0.0
    total_dist = 0.0

    for i in range(1, len(route)):
        prev = route[i - 1]
        cur = route[i]
        d = euclidean(loc[prev], loc[cur])
        total_dist += d

        arrival = t + d / v
        start = max(arrival, float(te[cur].item()))
        if start > float(tl[cur].item()) + 1e-6:
            return False, total_dist

        t = start + float(service_time[cur].item())

        if cur == 0:
            q = capacity
        else:
            q -= float(demand[cur].item())
            if q < -1e-6:
                return False, total_dist

    return True, total_dist


def feasible_insertion(
    route: List[int],
    customer: int,
    insert_pos: int,
    loc,
    demand,
    service_time,
    te,
    tl,
    capacity,
    v,
) -> Tuple[bool, float]:
    new_route = route[:insert_pos] + [customer] + route[insert_pos:]
    ok, _ = simulate_route(new_route, loc, demand, service_time, te, tl, capacity, v)
    if not ok:
        return False, float("inf")
    added = (
        euclidean(loc[new_route[insert_pos - 1]], loc[new_route[insert_pos]])
        + euclidean(loc[new_route[insert_pos]], loc[new_route[insert_pos + 1]])
        - euclidean(loc[new_route[insert_pos - 1]], loc[new_route[insert_pos + 1]])
    )
    return True, added


def _build_failed_result(routes: List[List[int]]) -> Dict[str, Any]:
    return {
        "success": False,
        "deadlock": True,
        "vehicle_count": len(routes),
        "route": [0] if not routes else [node for r in routes for node in r[:-1]] + [0],
        "tour_length": 1e9,
        "routes": routes,
    }


def _build_success_result(routes: List[List[int]], loc: torch.Tensor) -> Dict[str, Any]:
    full_route = []
    for r in routes:
        if not full_route:
            full_route.extend(r)
        else:
            full_route.extend(r[1:])
    total = sum(route_length(r, loc) for r in routes)
    return {
        "success": True,
        "deadlock": False,
        "vehicle_count": len(routes),
        "route": full_route,
        "tour_length": total,
        "routes": routes,
    }


def solve_nn(instance: Dict[str, Any], capacity: float) -> Dict[str, Any]:
    loc, demand, service_time, te, tl, v = instance_to_cpu_arrays(instance)
    n_customer = loc.size(0) - 1
    unserved = set(range(1, n_customer + 1))
    routes: List[List[int]] = []

    while unserved:
        route = [0]
        cur = 0
        q = capacity
        t = 0.0
        served_any = False

        while True:
            feasible = []
            for j in unserved:
                if float(demand[j].item()) > q + 1e-6:
                    continue
                d = euclidean(loc[cur], loc[j])
                arrival = t + d / v
                start = max(arrival, float(te[j].item()))
                if start <= float(tl[j].item()) + 1e-6:
                    slack = float(tl[j].item()) - start
                    feasible.append((d, slack, j, start))

            if not feasible:
                route.append(0)
                break

            feasible.sort(key=lambda x: (x[0], x[1], x[2]))
            _, _, nxt, start = feasible[0]
            route.append(nxt)
            q -= float(demand[nxt].item())
            t = start + float(service_time[nxt].item())
            cur = nxt
            unserved.remove(nxt)
            served_any = True

        if not served_any:
            return _build_failed_result(routes)

        routes.append(route)

    return _build_success_result(routes, loc)


def _collect_customer_insertions(
    route: List[int],
    customer: int,
    loc,
    demand,
    service_time,
    te,
    tl,
    capacity,
    v,
) -> List[Tuple[int, float]]:
    options = []
    for pos in range(1, len(route)):
        ok, added = feasible_insertion(route, customer, pos, loc, demand, service_time, te, tl, capacity, v)
        if ok:
            options.append((pos, added))
    options.sort(key=lambda x: (x[1], x[0]))
    return options


def solve_insertion(instance: Dict[str, Any], capacity: float, mode: str = "regret", seed: int = 123) -> Dict[str, Any]:
    rng = random.Random(seed)

    loc, demand, service_time, te, tl, v = instance_to_cpu_arrays(instance)
    n_customer = loc.size(0) - 1
    unserved = set(range(1, n_customer + 1))
    routes: List[List[int]] = []

    while unserved:
        route = [0, 0]
        built_any = False

        while True:
            feasible_customers = []

            for cust in list(unserved):
                insertions = _collect_customer_insertions(route, cust, loc, demand, service_time, te, tl, capacity, v)
                if not insertions:
                    continue

                best_pos, best_added = insertions[0]
                second_added = insertions[1][1] if len(insertions) > 1 else best_added
                feasible_customers.append(
                    {
                        "cust": cust,
                        "best_pos": best_pos,
                        "best_added": best_added,
                        "regret": second_added - best_added,
                        "num_insertions": len(insertions),
                    }
                )

            if not feasible_customers:
                break

            if mode == "regret":
                feasible_customers.sort(
                    key=lambda x: (-x["regret"], x["best_added"], -x["num_insertions"], x["cust"])
                )
                chosen = feasible_customers[0]
            elif mode == "random":
                chosen = rng.choice(feasible_customers)
            else:
                raise ValueError(f"mode khong hop le: {mode}")

            route = route[:chosen["best_pos"]] + [chosen["cust"]] + route[chosen["best_pos"]:]
            unserved.remove(chosen["cust"])
            built_any = True

        if not built_any:
            return _build_failed_result(routes)

        routes.append(route)

    return _build_success_result(routes, loc)


def solve_random_insertion_multistart(
    instance: Dict[str, Any],
    capacity: float,
    seed: int = 123,
    restarts: int = 16,
) -> Dict[str, Any]:
    best_result = None
    best_key = None

    for restart_idx in range(max(1, restarts)):
        candidate = solve_insertion(
            instance,
            capacity=capacity,
            mode="random",
            seed=seed + 9973 * restart_idx,
        )
        candidate_key = (
            not candidate["success"],
            float(candidate["tour_length"]),
            int(candidate["vehicle_count"]),
        )
        if best_result is None or candidate_key < best_key:
            best_result = candidate
            best_key = candidate_key

    if best_result is None:
        return _build_failed_result([])
    return best_result


def _result_key(result: Dict[str, Any]) -> Tuple[bool, float, int]:
    return (
        not bool(result["success"]),
        float(result["tour_length"]),
        int(result["vehicle_count"]),
    )


def solve_instance(
    instance: Dict[str, Any],
    method: str,
    n_customer: int,
    seed: int = 123,
    ri_restarts: int = 16,
) -> Dict[str, Any]:
    capacity = CAPACITY_MAP.get(n_customer, 30.0)
    nn_result = solve_nn(instance, capacity)

    if method == "nn":
        return nn_result

    if method == "ni":
        candidate = solve_insertion(instance, capacity, mode="regret", seed=seed)
        return candidate if _result_key(candidate) < _result_key(nn_result) else nn_result

    if method == "ri":
        candidate = solve_random_insertion_multistart(instance, capacity, seed=seed, restarts=ri_restarts)
        return candidate if _result_key(candidate) < _result_key(nn_result) else nn_result

    raise ValueError(f"method khong hop le: {method}")


def evaluate(
    method: str,
    instances: List[Dict[str, Any]],
    n_customer: int,
    max_instances: Optional[int] = None,
    progress_every: int = 50,
    seed: int = 123,
    ri_restarts: int = 16,
):
    if max_instances is not None:
        instances = instances[:max_instances]

    details = []
    t0 = time.perf_counter()

    for idx, instance in enumerate(instances):
        res = solve_instance(
            instance,
            method=method,
            n_customer=n_customer,
            seed=seed + idx,
            ri_restarts=ri_restarts,
        )

        details.append({
            "instance_idx": idx,
            "tour_length": float(res["tour_length"]),
            "success": bool(res["success"]),
            "deadlock": bool(res["deadlock"]),
            "vehicle_count": int(res["vehicle_count"]),
            "route": " ".join(map(str, res["route"])),
        })

        if progress_every and ((idx + 1) % progress_every == 0 or (idx + 1) == len(instances)):
            elapsed = time.perf_counter() - t0
            print(f"[Progress] {idx + 1}/{len(instances)} | elapsed={elapsed:.2f}s")

    total_time = time.perf_counter() - t0

    avg_tour = sum(d["tour_length"] for d in details) / len(details)
    success_rate = sum(1.0 for d in details if d["success"]) / len(details)
    deadlock_rate = sum(1.0 for d in details if d["deadlock"]) / len(details)
    avg_vehicle_count = sum(float(d["vehicle_count"]) for d in details) / len(details)

    summary = {
        "avg_tour_length": avg_tour,
        "success_rate": success_rate,
        "deadlock_rate": deadlock_rate,
        "avg_vehicle_count": avg_vehicle_count,
        "total_time_sec": total_time,
        "avg_time_per_instance_ms": total_time * 1000.0 / len(details),
    }
    return summary, details


def save_summary_csv(path: str, method: str, cohort: str, problem: str, n_customer: int, summary: Dict[str, Any]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "cohort",
                "problem",
                "n_customer",
                "avg_tour_length",
                "success_rate",
                "deadlock_rate",
                "avg_vehicle_count",
                "total_time_sec",
                "avg_time_per_instance_ms",
            ],
        )
        writer.writeheader()
        row = {
            "method": method,
            "cohort": cohort,
            "problem": problem,
            "n_customer": n_customer,
            **summary,
        }
        writer.writerow(row)


def save_details_csv(path: str, details: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["instance_idx", "tour_length", "success", "deadlock", "vehicle_count", "route"],
        )
        writer.writeheader()
        for row in details:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, required=True, choices=["nn", "ni", "ri"])
    parser.add_argument("--cohort", type=str, required=True)
    parser.add_argument("--max_instances", type=int, default=None)
    parser.add_argument("--progress_every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--ri_restarts", type=int, default=16)
    parser.add_argument("--save_summary_csv", type=str, default=None)
    parser.add_argument("--save_details_csv", type=str, default=None)
    args = parser.parse_args()

    instances, meta = load_cohort(args.cohort)
    problem = meta.get("problem", "vrptw")
    n_customer = meta.get("n_customer", instances[0]["loc"].size(1) - 1)

    summary, details = evaluate(
        method=args.method,
        instances=instances,
        n_customer=n_customer,
        max_instances=args.max_instances,
        progress_every=args.progress_every,
        seed=args.seed,
        ri_restarts=args.ri_restarts,
    )

    print("=" * 80)
    print(f"Method                 : {args.method}")
    print(f"Cohort                 : {args.cohort}")
    print(f"Problem                : {problem}")
    print(f"Customers              : {n_customer}")
    print(f"Instances              : {len(details)}")
    print(f"Average tour length    : {summary['avg_tour_length']:.6f}")
    print(f"Success rate           : {summary['success_rate']:.4f}")
    print(f"Deadlock rate          : {summary['deadlock_rate']:.4f}")
    print(f"Average vehicle count  : {summary['avg_vehicle_count']:.4f}")
    print(f"Total time (sec)       : {summary['total_time_sec']:.4f}")
    print(f"Time / instance (ms)   : {summary['avg_time_per_instance_ms']:.4f}")
    print("=" * 80)

    if args.save_summary_csv:
        save_summary_csv(args.save_summary_csv, args.method, args.cohort, problem, n_customer, summary)

    if args.save_details_csv:
        save_details_csv(args.save_details_csv, details)


if __name__ == "__main__":
    main()

