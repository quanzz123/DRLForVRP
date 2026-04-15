import copy
import torch
import torch.nn as nn

from utils import device
from simulator import VRPTW_Simulator


class AdaptiveCritic(nn.Module):
    """
    Adaptive critic gồm 2 mode:

    1) simple:
       - value network dự đoán baseline từ initial instance/state

    2) self:
       - baseline = greedy rollout length bằng actor_target (frozen copy của actor)

    Lưu ý:
    - actor_target là bản copy tách riêng, KHÔNG chia sẻ tham số với actor train.
    """

    def __init__(
        self,
        actor,
        hidden_dim: int = 128,
        switch_epoch: int = 20,
        update_target_every: int = 5,
        min_improve: float = 1e-4,
    ):
        super().__init__()

        # feature đầu vào = mean(static, dim=1)[5] + mean(dynamic, dim=1)[3] => 8
        self.simple_net = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.actor_target = copy.deepcopy(actor).to(device)
        self._freeze_target()

        self.mode = "simple"
        self.switch_epoch = switch_epoch
        self.update_target_every = update_target_every
        self.min_improve = min_improve
        self.best_target_reward = float("-inf")

    def _freeze_target(self):
        self.actor_target.eval()
        for p in self.actor_target.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _features(static: torch.Tensor, dynamic: torch.Tensor) -> torch.Tensor:
        return torch.cat([static.mean(dim=1), dynamic.mean(dim=1)], dim=-1)

    def value(self, static: torch.Tensor, dynamic: torch.Tensor) -> torch.Tensor:
        feat = self._features(static, dynamic)
        return self.simple_net(feat).squeeze(-1)

    @torch.no_grad()
    def greedy_baseline(
        self,
        instance: dict,
        n_customer: int,
        max_steps: int = None,
    ) -> torch.Tensor:
        batch_size = instance["loc"].size(0)
        sim = VRPTW_Simulator(batch_size=batch_size, n_customer=n_customer)

        static, dynamic, cur_pos = sim.reset(instance)
        hidden = self.actor_target.init_hidden(batch_size, static.device)

        if max_steps is None:
            max_steps = 4 * (n_customer + 1)

        total_reward = torch.zeros(batch_size, device=static.device)

        for _ in range(max_steps):
            if sim.all_done():
                break

            mask = sim.get_mask()
            probs, hidden = self.actor_target(static, dynamic, cur_pos, mask, hidden)
            action = probs.argmax(dim=-1)

            static, dynamic, reward, done, cur_pos = sim.step(action)
            total_reward += reward

            if done.all():
                break

        return total_reward

    def forward(
        self,
        static: torch.Tensor,
        dynamic: torch.Tensor,
        instance: dict = None,
        n_customer: int = None,
        max_steps: int = None,
    ) -> torch.Tensor:
        if self.mode == "simple":
            return self.value(static, dynamic)

        if instance is None or n_customer is None:
            raise ValueError("Self-critic mode cần `instance` và `n_customer`.")
        return self.greedy_baseline(instance, n_customer, max_steps=max_steps)

    @torch.no_grad()
    def update_target(self, actor):
        self.actor_target.load_state_dict(actor.state_dict())
        self._freeze_target()

    @torch.no_grad()
    def maybe_switch_or_update_target(self, actor, epoch: int, reward_mean: float):
        """
        Quy tắc đơn giản hơn paper:
        - tới switch_epoch thì chuyển simple -> self và copy actor hiện tại
        - sau đó, cứ mỗi update_target_every epoch, nếu reward_mean cải thiện đủ
          thì update actor_target
        """
        reward_mean = float(reward_mean)

        if self.mode == "simple" and epoch >= self.switch_epoch:
            self.mode = "self"
            self.update_target(actor)
            self.best_target_reward = reward_mean
            return "switch_to_self"

        if self.mode == "self":
            should_check = (epoch % self.update_target_every == 0)
            improved = reward_mean > (self.best_target_reward + self.min_improve)
            if should_check and improved:
                self.update_target(actor)
                self.best_target_reward = reward_mean
                return "update_target"

        return None