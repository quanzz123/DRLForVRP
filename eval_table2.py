import argparse
import math
import os
import time
from typing import Dict, List, Optional

import pandas as pd
import torch

from actor import Actor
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


def load_cohort(path: str) -> Dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Khong tim thay cohort: {path}")
    cohort = torch.load(path, map_location="cpu")
    required = ["loc", "demand", "service_time", "te", "tl", "v"]
    for k in required:
        if k not in cohort:
            raise KeyError(f"Cohort thieu key `{k}`")
    return cohort


def slice_instance_batch(cohort: Dict, start: int, end: int) -> Dict:
    out = {}
    for k, v in cohort.items():
        if torch.is_tensor(v) and v.ndim >= 1 and v.size(0) == cohort["loc"].size(0):
            out[k] = v[start:end].to(device)
        else:
            out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def slice_single_instance(cohort: Dict, idx: int) -> Dict:
    return slice_instance_batch(cohort, idx, idx + 1)


@torch.no_grad()
def greedy_decode_batch(
    actor: Actor,
    instance: Dict,
    capacity_override: Optional[float] = None,
    max_vehicles: Optional[int] = None,
):
    batch_size = instance["loc"].size(0)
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
    max_steps = 4 * (n_customer + 1)

    for _ in range(max_steps):
        if sim.all_done():
            break

        mask = sim.get_mask()
        probs, hidden = actor(static, dynamic, cur_pos, mask, hidden)
        action = probs.argmax(dim=-1)

        static, dynamic, reward, done, cur_pos = sim.step(action)
        total_reward += reward

        if done.all():
            break

    terminal = sim.get_terminal_info()
    return {
        "tour_length": (-total_reward).detach().cpu(),
        "success": terminal["success"].detach().cpu(),
        "deadlock": terminal["deadlock"].detach().cpu(),
        "vehicle_count": terminal.get("vehicle_count", torch.zeros(batch_size)).detach().cpu(),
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
):
    n_customer = instance["loc"].size(1) - 1
    sim = VRPTW_Simulator(batch_size=1, n_customer=n_customer, max_vehicles=max_vehicles)
    if capacity_override is not None:
        sim.capacity = float(capacity_override)

    static, dynamic, cur_pos = sim.reset(instance)
    init_hidden = actor.init_hidden(1, static.device)

    beams = [
        {
            "sim": _snapshot_sim(sim),
            "hidden": (init_hidden[0].clone(), init_hidden[1].clone()),
            "logp": 0.0,
            "reward": 0.0,
            "route": [0],
        }
    ]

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

                candidates.append(
                    {
                        "sim": _snapshot_sim(sim),
                        "hidden": (hidden_new[0].clone(), hidden_new[1].clone()),
                        "logp": beam["logp"] + math.log(max(prob, 1e-12)),
                        "reward": beam["reward"] + float(reward.item()),
                        "route": new_route,
                    }
                )

        if all_done:
            break

        candidates.sort(key=lambda x: x["logp"], reverse=True)
        beams = candidates[:beam_size]

    finished = []
    unfinished = []
    for beam in beams:
        _restore_sim(sim, beam["sim"])
        terminal = sim.get_terminal_info()
        result = {
            "tour_length": -beam["reward"],
            "success": bool(terminal["success"][0].item()),
            "deadlock": bool(terminal["deadlock"][0].item()),
            "vehicle_count": int(terminal["vehicle_count"][0].item()) if "vehicle_count" in terminal else None,
            "route": beam["route"],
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


@torch.no_grad()
def evaluate_cohort(
    actor: Actor,
    cohort: Dict,
    decode: str,
    beam_size: int,
    eval_batch_size: int,
    capacity_override: Optional[float],
    max_vehicles: Optional[int],
    max_instances: Optional[int] = None,
):
    num_instances = int(cohort["num_instances"]) if "num_instances" in cohort else cohort["loc"].size(0)
    effective_num = min(num_instances, max_instances) if max_instances else num_instances
    t0 = time.perf_counter()

    records: List[Dict] = []

    if decode == "greedy":
        for start in range(0, effective_num, eval_batch_size):
            end = min(start + eval_batch_size, effective_num)
            instance = slice_instance_batch(cohort, start, end)
            out = greedy_decode_batch(
                actor,
                instance,
                capacity_override=capacity_override,
                max_vehicles=max_vehicles,
            )
            bs = end - start
            for i in range(bs):
                records.append(
                    {
                        "instance_idx": start + i,
                        "tour_length": float(out["tour_length"][i].item()),
                        "success": bool(out["success"][i].item()),
                        "deadlock": bool(out["deadlock"][i].item()),
                        "vehicle_count": int(out["vehicle_count"][i].item()),
                    }
                )
    elif decode == "beam":
        for idx in range(effective_num):
            instance = slice_single_instance(cohort, idx)
            out = beam_decode_single(
                actor,
                instance,
                beam_size=beam_size,
                capacity_override=capacity_override,
                max_vehicles=max_vehicles,
            )
            records.append(
                {
                    "instance_idx": idx,
                    "tour_length": float(out["tour_length"]),
                    "success": bool(out["success"]),
                    "deadlock": bool(out["deadlock"]),
                    "vehicle_count": int(out["vehicle_count"]) if out["vehicle_count"] is not None else -1,
                    "logp": float(out["logp"]),
                }
            )
    else:
        raise ValueError("decode phai la `greedy` hoac `beam`")

    elapsed = time.perf_counter() - t0
    df = pd.DataFrame(records)

    summary = {
        "cohort": None,
        "num_instances": effective_num,
        "decode": decode,
        "beam_size": beam_size if decode == "beam" else 1,
        "avg_tour_length": float(df["tour_length"].mean()),
        "success_rate": float(df["success"].mean()),
        "deadlock_rate": float(df["deadlock"].mean()),
        "avg_vehicle_count": float(df["vehicle_count"].mean()),
        "total_time_sec": float(elapsed),
        "avg_time_per_instance_ms": float(1000.0 * elapsed / max(effective_num, 1)),
    }
    return summary, df


def main():
    parser = argparse.ArgumentParser(description="Evaluate DRL on fixed cohorts (partial Table II reproduction).")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--cohort", type=str, required=True)
    parser.add_argument("--decode", type=str, default="greedy", choices=["greedy", "beam"])
    parser.add_argument("--beam_size", type=int, default=10)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--capacity", type=float, default=None)
    parser.add_argument("--max_vehicles", type=int, default=None)
    parser.add_argument("--max_instances", type=int, default=None)
    parser.add_argument("--save_summary_csv", type=str, default=None)
    parser.add_argument("--save_details_csv", type=str, default=None)
    args = parser.parse_args()

    actor, _ = load_checkpoint(args.checkpoint)
    cohort = load_cohort(args.cohort)

    summary, details_df = evaluate_cohort(
        actor=actor,
        cohort=cohort,
        decode=args.decode,
        beam_size=args.beam_size,
        eval_batch_size=args.eval_batch_size,
        capacity_override=args.capacity,
        max_vehicles=args.max_vehicles,
        max_instances=args.max_instances,
    )
    summary["cohort"] = os.path.basename(args.cohort)
    summary["problem"] = cohort.get("problem", "unknown")
    summary["n_customer"] = cohort.get("n_customer", cohort["loc"].size(1) - 1)

    print("=" * 80)
    print(f"Checkpoint             : {args.checkpoint}")
    print(f"Cohort                 : {args.cohort}")
    print(f"Problem                : {summary['problem']}")
    print(f"Customers              : {summary['n_customer']}")
    print(f"Instances              : {summary['num_instances']}")
    print(f"Decode                 : {summary['decode']}")
    print(f"Beam size              : {summary['beam_size']}")
    print(f"Average tour length    : {summary['avg_tour_length']:.6f}")
    print(f"Success rate           : {summary['success_rate']:.4f}")
    print(f"Deadlock rate          : {summary['deadlock_rate']:.4f}")
    print(f"Average vehicle count  : {summary['avg_vehicle_count']:.4f}")
    print(f"Total time (sec)       : {summary['total_time_sec']:.4f}")
    print(f"Time / instance (ms)   : {summary['avg_time_per_instance_ms']:.4f}")
    print("=" * 80)

    if args.save_summary_csv:
        os.makedirs(os.path.dirname(args.save_summary_csv) or ".", exist_ok=True)
        pd.DataFrame([summary]).to_csv(args.save_summary_csv, index=False)
        print(f"Saved summary CSV: {args.save_summary_csv}")

    if args.save_details_csv:
        os.makedirs(os.path.dirname(args.save_details_csv) or ".", exist_ok=True)
        details_df.to_csv(args.save_details_csv, index=False)
        print(f"Saved details CSV: {args.save_details_csv}")


if __name__ == "__main__":
    main()
