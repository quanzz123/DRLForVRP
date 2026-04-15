import torch
from utils import device, generate_instance

# Capacity theo số khách hàng (đúng như paper)
CAPACITY_MAP = {
    20: 30.0,
    50: 40.0,
    100: 50.0,
}


class VRPTW_Simulator:
    """
    Simulator cho VRPTW theo logic paper:

    - Node 0 là depot.
    - Ta chỉ theo dõi "operating vehicle" tại mỗi thời điểm.
    - Khi action = 0 và vẫn còn khách chưa phục vụ:
        => route hiện tại kết thúc, chuyển sang một vehicle mới
        => reset Q_cur, time_cur, pos cho vehicle mới.
    - Episode kết thúc khi:
        (1) tất cả demand đã được phục vụ
        (2) route cuối cùng đã đóng ở depot
    - reward là dense reward theo từng bước: -distance
      => tổng reward rollout bằng -tổng chiều dài lời giải nếu rollout chạy đến done.

    max_vehicles:
    - None  : không giới hạn số xe
    - int   : giới hạn số xe được dùng trong mỗi instance
    """

    def __init__(
        self,
        batch_size: int,
        n_customer: int,
        eps: float = 1e-6,
        deadlock_penalty: float = 1e3,
        max_vehicles: int = None,
    ):
        self.batch_size = batch_size
        self.n = n_customer
        self.capacity = CAPACITY_MAP.get(n_customer, 30.0)

        self.eps = eps
        self.deadlock_penalty = deadlock_penalty
        self.max_vehicles = max_vehicles

        self.data = None

        # runtime state của operating vehicle
        self.Q_cur = None
        self.time_cur = None
        self.pos = None

        # global instance state
        self.demand_left = None
        self.mask = None
        self.done = None
        self.success = None
        self.deadlock = None

        # số vehicle đã dùng cho mỗi sample
        self.vehicle_count = None

        self.reset()

    def reset(self, instance=None):
        """
        Reset môi trường.

        Returns:
            static, dynamic, cur_pos
        """
        if instance is None:
            instance = generate_instance(self.batch_size, self.n)

        self._validate_instance(instance)
        self.data = instance

        B, N1 = self.batch_size, self.n + 1

        # Vehicle đầu tiên bắt đầu từ depot tại time = 0
        self.Q_cur = torch.full(
            (B,),
            float(self.capacity),
            device=device,
            dtype=torch.float32,
        )
        self.time_cur = torch.zeros(B, device=device, dtype=torch.float32)
        self.pos = torch.zeros(B, dtype=torch.long, device=device)

        self.demand_left = self.data["demand"].clone().to(device)

        # mask=True nghĩa là action bị cấm chọn
        self.mask = torch.zeros(B, N1, dtype=torch.bool, device=device)

        self.done = torch.zeros(B, dtype=torch.bool, device=device)
        self.success = torch.zeros(B, dtype=torch.bool, device=device)
        self.deadlock = torch.zeros(B, dtype=torch.bool, device=device)

        # sample nào cũng bắt đầu với vehicle đầu tiên
        self.vehicle_count = torch.ones(B, dtype=torch.long, device=device)

        self._update_mask()
        return *self.get_state(), self.pos.clone()

    def get_state(self):
        """
        Trả về:
            static:  (B, N+1, 5) = [x, y, service_time, te, tl]
            dynamic: (B, N+1, 3) = [demand_left, Q_cur, time_cur]
        """
        B, N1 = self.batch_size, self.n + 1

        static = torch.cat(
            [
                self.data["loc"],
                self.data["service_time"].unsqueeze(-1),
                self.data["te"].unsqueeze(-1),
                self.data["tl"].unsqueeze(-1),
            ],
            dim=-1,
        )  # (B, N+1, 5)

        dynamic = torch.stack(
            [
                self.demand_left,
                self.Q_cur.unsqueeze(1).expand(B, N1),
                self.time_cur.unsqueeze(1).expand(B, N1),
            ],
            dim=-1,
        )  # (B, N+1, 3)

        return static, dynamic

    def step(self, action: torch.Tensor):
        """
        action: (B,) long

        Returns:
            static, dynamic, reward, done, cur_pos

        Logic chính:
        - action = customer j: vehicle hiện tại đi phục vụ j
        - action = 0:
            + nếu đã phục vụ hết khách => đóng route cuối, episode có thể done
            + nếu còn khách => kết thúc route hiện tại, chuyển sang vehicle mới
        """
        if action.dim() != 1 or action.size(0) != self.batch_size:
            raise ValueError(
                f"`action` phải có shape ({self.batch_size},), "
                f"nhưng nhận được {tuple(action.shape)}"
            )

        action = action.to(device=device, dtype=torch.long).clone()

        B = self.batch_size
        bidx = torch.arange(B, device=device)

        reward = torch.zeros(B, device=device, dtype=torch.float32)

        # Chỉ update những sample chưa done
        active = ~self.done

        # Với sample đã done, ép action về depot
        action[~active] = 0

        # Check invalid action ở các sample active
        invalid = torch.zeros(B, dtype=torch.bool, device=device)
        invalid[active] = self.mask[bidx[active], action[active]]
        if invalid.any():
            bad_rows = torch.nonzero(invalid).flatten().tolist()
            raise ValueError(
                f"Policy chọn action không hợp lệ ở batch rows: {bad_rows}"
            )

        if active.any():
            prev = self.pos.clone()
            active_rows = bidx[active]

            # Quãng đường từ vị trí hiện tại -> action
            d = torch.norm(
                self.data["loc"][active_rows, prev[active]]
                - self.data["loc"][active_rows, action[active]],
                dim=1,
            )

            t_travel = self._travel_time(d, active_mask=active)

            # arrival / waiting / service
            arrival = self.time_cur[active] + t_travel
            service_start = torch.max(
                arrival,
                self.data["te"][active_rows, action[active]],
            )
            service_time = self.data["service_time"][active_rows, action[active]]
            new_time = service_start + service_time

            # Demand được phục vụ tại action
            served = self.demand_left[active_rows, action[active]]

            # Update state của operating vehicle
            self.time_cur[active] = new_time
            self.Q_cur[active] = (self.Q_cur[active] - served).clamp(min=0.0)
            self.demand_left[active_rows, action[active]] = 0.0
            self.pos[active] = action[active]

            # Dense reward
            reward[active] = -d

            # Nếu vehicle hiện tại vừa quay về depot:
            # - nếu còn khách: chuyển sang vehicle mới
            back_to_depot = action[active] == 0
            if back_to_depot.any():
                depot_rows = active_rows[back_to_depot]

                remaining_after_return = (
                    self.demand_left[depot_rows, 1:].sum(dim=1) > self.eps
                )

                # Case 1: còn khách => mở vehicle mới
                if remaining_after_return.any():
                    switch_rows = depot_rows[remaining_after_return]

                    self.vehicle_count[switch_rows] += 1
                    self.Q_cur[switch_rows] = float(self.capacity)
                    self.time_cur[switch_rows] = 0.0
                    self.pos[switch_rows] = 0

                # Case 2: hết khách => giữ nguyên pos=0, time là thời điểm kết thúc route cuối
                no_remaining_rows = depot_rows[~remaining_after_return]
                if no_remaining_rows.numel() > 0:
                    self.Q_cur[no_remaining_rows] = float(self.capacity)

        prev_done = self.done.clone()
        self._update_mask()

        # Nếu vừa rơi vào deadlock thì phạt thêm 1 lần
        newly_deadlocked = (~prev_done) & self.deadlock
        if newly_deadlocked.any():
            reward[newly_deadlocked] -= float(self.deadlock_penalty)

        return *self.get_state(), reward, self.done.clone(), self.pos.clone()

    def _update_mask(self):
        """
        Mask theo Eq.(5)-(8) trong paper:
        - C_d: còn demand
        - C_Q: đủ tải
        - C_t: đến kịp deadline

        self.mask=True => action bị cấm chọn
        """
        B = self.batch_size
        bidx = torch.arange(B, device=device)

        # Khoảng cách từ vị trí hiện tại của operating vehicle đến mọi node
        cur_loc = self.data["loc"][bidx, self.pos].unsqueeze(1)  # (B, 1, 2)
        dist_to_node = torch.norm(self.data["loc"] - cur_loc, dim=-1)  # (B, N+1)

        arrival = self.time_cur.unsqueeze(1) + self._travel_time(dist_to_node)

        # Eq.(5): còn demand
        C_d = self.demand_left > self.eps

        # Eq.(6): đủ tải
        C_Q = self.demand_left <= (self.Q_cur.unsqueeze(1) + self.eps)

        # Eq.(7): đến kịp deadline
        C_t = arrival <= (self.data["tl"] + self.eps)

        # Node vi phạm điều kiện nào thì bị mask
        self.mask = ~(C_d & C_Q & C_t)

        # Không cho đứng yên tại node hiện tại
        self.mask[bidx, self.pos] = True

        # Depot logic:
        # - nếu đang ở giữa route và còn tải/đã đi khỏi depot, cho phép quay về depot
        # - nếu đang ở depot và còn customer khả thi, depot phải bị mask để tránh đứng yên
        no_valid_customer = self.mask[:, 1:].all(dim=1)
        at_depot = self.pos == 0
        away_from_depot = ~at_depot

        # Cho phép quay depot khi đang ở ngoài depot
        self.mask[away_from_depot, 0] = False

        # Ở depot:
        # - nếu còn customer khả thi => mask depot
        # - nếu không còn customer khả thi => tạm mở depot, deadlock sẽ xử lý
        self.mask[at_depot, 0] = ~no_valid_customer[at_depot]

        # Tính terminal flags
        remaining = self.demand_left[:, 1:].sum(dim=1)

        # Thành công khi đã phục vụ hết demand và đang ở depot
        self.success = (remaining <= self.eps) & (self.pos == 0)

        # Hết quyền dùng xe?
        if self.max_vehicles is None:
            vehicle_limit_reached = torch.zeros(B, dtype=torch.bool, device=device)
        else:
            vehicle_limit_reached = self.vehicle_count >= int(self.max_vehicles)

        # Deadlock:
        # - vẫn còn demand
        # - đang ở depot
        # - và:
        #   + không có customer nào khả thi từ vehicle hiện tại mới, hoặc
        #   + đã dùng hết số xe cho phép
        self.deadlock = (
            (remaining > self.eps)
            & (self.pos == 0)
            & (no_valid_customer | vehicle_limit_reached)
        )

        self.done = self.success | self.deadlock

        # Với sample đã done: chỉ để depot là action hợp lệ
        done_rows = self.done.nonzero(as_tuple=False).flatten()
        if done_rows.numel() > 0:
            self.mask[done_rows] = True
            self.mask[done_rows, 0] = False
            self.pos[self.success] = 0

    def get_final_reward(self):
        """
        Khoảng cách quay về depot từ vị trí hiện tại.

        Chỉ dùng để tham khảo nhanh trạng thái hiện tại.
        Nếu rollout chạy đến done theo simulator này thì không cần cộng thêm.
        """
        B = self.batch_size
        bidx = torch.arange(B, device=device)
        d_back = torch.norm(
            self.data["loc"][bidx, self.pos] - self.data["loc"][bidx, 0],
            dim=1,
        )
        return -d_back

    def all_done(self) -> bool:
        return bool(self.done.all().item())

    def get_mask(self) -> torch.Tensor:
        return self.mask.clone()

    def get_terminal_info(self):
        return {
            "done": self.done.clone(),
            "success": self.success.clone(),
            "deadlock": self.deadlock.clone(),
            "vehicle_count": self.vehicle_count.clone(),
        }

    def _travel_time(self, distance: torch.Tensor, active_mask: torch.Tensor = None):
        """
        distance:
            - (B,) hoặc (B, N+1)

        self.data['v'] có thể là:
            - scalar
            - tensor 0-dim
            - tensor (B,)
            - tensor (B,1)
        """
        v = self.data["v"]

        if not torch.is_tensor(v):
            return distance / float(v)

        v = v.to(device=device, dtype=torch.float32)

        if active_mask is not None:
            v = self._select_speed(v, active_mask)

        if v.ndim == 0:
            return distance / v

        if v.ndim == 1:
            if distance.ndim == 1:
                return distance / v
            return distance / v.unsqueeze(1)

        if v.ndim == 2 and v.size(-1) == 1:
            if distance.ndim == 1:
                return distance / v.squeeze(-1)
            return distance / v

        raise ValueError(f"Không hỗ trợ shape của v: {tuple(v.shape)}")

    def _select_speed(self, v: torch.Tensor, active_mask: torch.Tensor):
        if v.ndim == 0:
            return v
        if v.ndim == 1:
            return v[active_mask]
        if v.ndim == 2 and v.size(-1) == 1:
            return v[active_mask]
        raise ValueError(f"Không hỗ trợ shape của v: {tuple(v.shape)}")

    def _validate_instance(self, instance):
        required_keys = ["loc", "demand", "service_time", "te", "tl", "v"]
        for k in required_keys:
            if k not in instance:
                raise KeyError(f"Thiếu key `{k}` trong instance")

        B, N1, two = instance["loc"].shape
        if B != self.batch_size:
            raise ValueError(
                f"batch_size không khớp: constructor={self.batch_size}, instance={B}"
            )
        if N1 != self.n + 1:
            raise ValueError(
                f"số node không khớp: constructor expects {self.n + 1}, instance={N1}"
            )
        if two != 2:
            raise ValueError(
                f"`loc` phải có shape (B, N+1, 2), nhưng nhận được {instance['loc'].shape}"
            )

        expected_node_shape = (self.batch_size, self.n + 1)
        for k in ["demand", "service_time", "te", "tl"]:
            if tuple(instance[k].shape) != expected_node_shape:
                raise ValueError(
                    f"`{k}` phải có shape {expected_node_shape}, nhưng nhận được {tuple(instance[k].shape)}"
                )