import os
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from simulator import VRPTW_Simulator
from utils import device, generate_instance


def sample_instance(batch_size: int, n_customer: int):
    """
    Workaround cho utils.generate_instance đang reset seed cố định mỗi lần gọi.
    """
    seed = torch.randint(0, 2**31 - 1, (1,), device="cpu").item()
    return generate_instance(batch_size, n_customer, seed=seed)


@torch.no_grad()
def evaluate_greedy(actor, batch_size: int = 256, n_customer: int = 20, max_steps: Optional[int] = None):
    actor.eval()

    instance = sample_instance(batch_size, n_customer)
    sim = VRPTW_Simulator(batch_size=batch_size, n_customer=n_customer)
    static, dynamic, cur_pos = sim.reset(instance)

    hidden = actor.init_hidden(batch_size, static.device)
    total_reward = torch.zeros(batch_size, device=static.device)

    if max_steps is None:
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
        "reward_mean": total_reward.mean().item(),
        "tour_length_mean": (-total_reward.mean()).item(),
        "success_rate": terminal["success"].float().mean().item(),
        "deadlock_rate": terminal["deadlock"].float().mean().item(),
    }


def rollout_sample(actor, instance: dict, n_customer: int, max_steps: Optional[int] = None):
    """
    Rollout stochastic để train policy gradient.
    """
    batch_size = instance["loc"].size(0)
    sim = VRPTW_Simulator(batch_size=batch_size, n_customer=n_customer)

    static, dynamic, cur_pos = sim.reset(instance)

    # initial state cho critic simple mode
    static0 = static.detach()
    dynamic0 = dynamic.detach()

    hidden = actor.init_hidden(batch_size, static.device)

    if max_steps is None:
        max_steps = 4 * (n_customer + 1)

    total_reward = torch.zeros(batch_size, device=static.device)
    log_prob_sum = torch.zeros(batch_size, device=static.device)
    entropy_sum = torch.zeros(batch_size, device=static.device)
    active_step_count = torch.zeros(batch_size, device=static.device)

    steps_taken = 0

    for _ in range(max_steps):
        if sim.all_done():
            break

        active = (~sim.done).float()  # trạng thái trước khi chọn action
        mask = sim.get_mask()

        probs, hidden = actor(static, dynamic, cur_pos, mask, hidden)
        dist = Categorical(probs)

        action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        static, dynamic, reward, done, cur_pos = sim.step(action)

        total_reward += reward
        log_prob_sum += log_prob * active
        entropy_sum += entropy * active
        active_step_count += active
        steps_taken += 1

        if done.all():
            break

    terminal = sim.get_terminal_info()
    mean_entropy = entropy_sum / active_step_count.clamp_min(1.0)

    return {
        "instance": instance,
        "static0": static0,
        "dynamic0": dynamic0,
        "total_reward": total_reward,
        "log_prob_sum": log_prob_sum,
        "mean_entropy": mean_entropy,
        "steps_taken": steps_taken,
        "success_rate": terminal["success"].float().mean().item(),
        "deadlock_rate": terminal["deadlock"].float().mean().item(),
    }


def train_one_epoch(
    actor,
    critic,
    optimizer_actor,
    optimizer_critic,
    batch_size: int = 256,
    n_customer: int = 20,
    epoch: int = 0,
    entropy_coef: float = 1e-3,
    grad_clip: float = 2.0,
    max_steps: Optional[int] = None,
) -> Dict[str, float]:
    actor.train()

    instance = sample_instance(batch_size, n_customer)
    rollout = rollout_sample(actor, instance, n_customer, max_steps=max_steps)

    total_reward = rollout["total_reward"]
    log_prob_sum = rollout["log_prob_sum"]
    mean_entropy = rollout["mean_entropy"]

    # ----- baseline -----
    if critic.mode == "simple":
        baseline = critic(rollout["static0"], rollout["dynamic0"])
        loss_critic = F.mse_loss(baseline, total_reward.detach())
    else:
        with torch.no_grad():
            baseline = critic(
                rollout["static0"],
                rollout["dynamic0"],
                instance=rollout["instance"],
                n_customer=n_customer,
                max_steps=max_steps,
            )
        loss_critic = torch.zeros((), device=device)

    # ----- actor loss -----
    advantage = total_reward - baseline.detach()
    loss_actor = -(advantage * log_prob_sum).mean() - entropy_coef * mean_entropy.mean()

    optimizer_actor.zero_grad(set_to_none=True)
    loss_actor.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), grad_clip)
    optimizer_actor.step()

    if critic.mode == "simple":
        optimizer_critic.zero_grad(set_to_none=True)
        loss_critic.backward()
        torch.nn.utils.clip_grad_norm_(critic.simple_net.parameters(), grad_clip)
        optimizer_critic.step()

    event = critic.maybe_switch_or_update_target(
        actor=actor,
        epoch=epoch,
        reward_mean=total_reward.mean().item(),
    )

    metrics = {
        "reward_mean": total_reward.mean().item(),
        "tour_length_mean": (-total_reward.mean()).item(),
        "loss_actor": loss_actor.item(),
        "loss_critic": loss_critic.item(),
        "baseline_mean": baseline.mean().item(),
        "advantage_mean": advantage.mean().item(),
        "entropy_mean": mean_entropy.mean().item(),
        "success_rate": rollout["success_rate"],
        "deadlock_rate": rollout["deadlock_rate"],
        "steps_taken": float(rollout["steps_taken"]),
        "critic_mode": critic.mode,
    }

    if event is not None:
        metrics["event"] = event

    return metrics


def save_checkpoint(path: str, actor, critic, optimizer_actor, optimizer_critic, epoch: int, metrics: Dict[str, float]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "actor_state_dict": actor.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "optimizer_actor_state_dict": optimizer_actor.state_dict(),
            "optimizer_critic_state_dict": optimizer_critic.state_dict(),
            "metrics": metrics,
            "model_kwargs": {
                "embed_dim": actor.embed_dim,
                "hidden_dim": actor.hidden_dim,
            },
        },
        path,
    )


def train(
    actor,
    critic,
    optimizer_actor,
    optimizer_critic,
    epochs: int = 200,
    batch_size: int = 256,
    n_customer: int = 20,
    entropy_coef: float = 1e-3,
    grad_clip: float = 2.0,
    max_steps: Optional[int] = None,
    eval_every: int = 5,
    checkpoint_path: str = "best_checkpoint.pt",
):
    best_eval_reward = float("-inf")
    history = []

    for epoch in range(epochs):
        metrics = train_one_epoch(
            actor=actor,
            critic=critic,
            optimizer_actor=optimizer_actor,
            optimizer_critic=optimizer_critic,
            batch_size=batch_size,
            n_customer=n_customer,
            epoch=epoch,
            entropy_coef=entropy_coef,
            grad_clip=grad_clip,
            max_steps=max_steps,
        )

        log_msg = (
            f"Epoch {epoch:03d} | "
            f"mode={metrics['critic_mode']} | "
            f"tour={metrics['tour_length_mean']:.4f} | "
            f"actor={metrics['loss_actor']:.4f} | "
            f"critic={metrics['loss_critic']:.4f} | "
            f"entropy={metrics['entropy_mean']:.4f} | "
            f"success={metrics['success_rate']:.3f} | "
            f"deadlock={metrics['deadlock_rate']:.3f}"
        )
        if "event" in metrics:
            log_msg += f" | event={metrics['event']}"
        print(log_msg)

        history.append(metrics)

        if (epoch + 1) % eval_every == 0:
            eval_metrics = evaluate_greedy(
                actor=actor,
                batch_size=batch_size,
                n_customer=n_customer,
                max_steps=max_steps,
            )
            print(
                f"  [Eval] tour={eval_metrics['tour_length_mean']:.4f} | "
                f"success={eval_metrics['success_rate']:.3f} | "
                f"deadlock={eval_metrics['deadlock_rate']:.3f}"
            )

            if eval_metrics["reward_mean"] > best_eval_reward:
                best_eval_reward = eval_metrics["reward_mean"]
                save_checkpoint(
                    checkpoint_path,
                    actor,
                    critic,
                    optimizer_actor,
                    optimizer_critic,
                    epoch,
                    eval_metrics,
                )
                print(f"  Saved best checkpoint -> {checkpoint_path}")

    return history