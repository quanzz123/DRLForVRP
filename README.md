# DRLForVRP

Project này cài đặt mô hình Deep Reinforcement Learning cho bài toán `Vehicle Routing Problem with Time Windows` (VRPTW), kèm theo các script benchmark với heuristic, OR-Tools và biến thể hậu xử lý như `DRL + LNS`.

Repo hiện có sẵn:

- Mô hình `Actor-Critic` viết bằng PyTorch.
- Simulator VRPTW tự cài đặt để train theo policy gradient.
- Script suy luận từ file CSV thực tế.
- Script sinh cohort benchmark cố định.
- Script đánh giá DRL, heuristic, OR-Tools, `DRL + OR-Tools`, `DRL + LNS`.
- Checkpoint và cohort mẫu trong `checkpoints/` và `cohorts/`.

## 1. Cấu trúc chính

- `actor.py`: mạng policy chọn node tiếp theo.
- `critic.py`: critic thích nghi, chuyển từ value network sang self-critic.
- `simulator.py`: môi trường VRPTW, quản lý tải trọng, thời gian, deadlock, reward.
- `train.py`: rollout, train theo policy gradient, greedy evaluation, lưu checkpoint tốt nhất.
- `main.py`: entrypoint huấn luyện mặc định.
- `inference.py`: chạy mô hình trên dữ liệu CSV và xuất tuyến đường.
- `generate_cohorts.py`: sinh bộ test cố định cho VRP/VRPTW.
- `eval_table2.py`: đánh giá DRL trên cohort.
- `eval_heuristics_table2.py`: benchmark heuristic `NN`, `NI`, `RI`.
- `ortools_standalone.py`: chạy OR-Tools độc lập.
- `or_tool_drl.py`: dùng nghiệm DRL làm khởi tạo cho OR-Tools.
- `drl_lns.py`: hậu xử lý nghiệm DRL bằng Large Neighborhood Search.

## 2. Mô tả ngắn về mô hình

- `Actor` nhận:
  - `static = [x, y, service_time, te, tl]`
  - `dynamic = [demand_left, Q_cur, time_cur]`
- Mỗi bước, actor sinh phân phối xác suất trên tất cả node hợp lệ.
- Reward dense là `-distance`, nên tối đa hóa reward tương đương tối thiểu hóa tổng quãng đường.
- `Critic` có hai pha:
  - `simple`: value network học baseline từ trạng thái ban đầu.
  - `self`: baseline được lấy từ greedy rollout của một bản sao actor đã đóng băng.
- Simulator hỗ trợ:
  - ràng buộc tải trọng theo số lượng khách (`20 -> 30`, `50 -> 40`, `100 -> 50`)
  - time window
  - nhiều xe
  - `deadlock penalty`

## 3. Yêu cầu môi trường

Python `3.10+` được khuyến nghị.

Các package cần thiết:

```bash
pip install torch numpy pandas ortools
```

`ortools` chỉ cần cho các script benchmark OR-Tools.

## 4. Huấn luyện

Chạy cấu hình mặc định trong `main.py`:

```bash
python main.py
```

Cấu hình mặc định hiện tại:

- `epochs=200`
- `batch_size=256`
- `n_customer=50`
- `embed_dim=128`
- `hidden_dim=128`
- checkpoint tốt nhất được lưu vào `best_checkpoint.pt`

Nếu muốn tự chỉnh tham số, cách trực tiếp nhất hiện tại là sửa trong [main.py](/z:/DOCUMENTS/CTDLGT/DRLForVRP/main.py).

## 5. Suy luận từ CSV

Script [inference.py](/z:/DOCUMENTS/CTDLGT/DRLForVRP/inference.py) đọc một file CSV gồm depot và các customer, sau đó xuất route chi tiết ra CSV.

### Định dạng CSV đầu vào

Các cột bắt buộc:

- `x`
- `y`
- `demand`
- `service_time`
- `te`
- `tl`

Quy ước:

- Dòng đầu tiên phải là depot.
- Depot phải có `demand = 0`.
- File phải có ít nhất `1 depot + 1 customer`.

Ví dụ file mẫu: [my_data_relaxed.csv](/z:/DOCUMENTS/CTDLGT/DRLForVRP/my_data_relaxed.csv)

### Ví dụ chạy

```bash
python inference.py --checkpoint checkpoints/vrptw20_best.pt --csv my_data_relaxed.csv --output_csv route_output.csv
```

Một số tùy chọn hữu ích:

- `--capacity`: ghi đè sức chứa xe, hữu ích khi số customer không phải `20/50/100`
- `--max_vehicles`: giới hạn số xe tối đa
- `--no_normalize`: tắt normalize tọa độ đầu vào

Kết quả:

- In route, số xe, trạng thái `success/deadlock`, độ dài route.
- Lưu bảng route chi tiết ra [route_output.csv](/z:/DOCUMENTS/CTDLGT/DRLForVRP/route_output.csv).

## 6. Sinh cohort benchmark

Sinh cohort cố định cho VRPTW:

```bash
python generate_cohorts.py --problem vrptw --sizes 20 50 100 --num_instances 1280 --out_dir cohorts
```

Sinh cohort cho VRP không có time window:

```bash
python generate_cohorts.py --problem vrp --sizes 20 50 100 --num_instances 1280 --out_dir cohorts
```

Repo hiện đã có sẵn một số file trong `cohorts/`, ví dụ:

- `cohorts/cohort_20TW.pt`
- `cohorts/cohort_50TW.pt`
- `cohorts/cohort_100TW.pt`

## 7. Đánh giá mô hình DRL

Đánh giá greedy decode trên cohort:

```bash
python eval_table2.py --checkpoint checkpoints/vrptw20_best.pt --cohort cohorts/cohort_20TW.pt --decode greedy --eval_batch_size 128
```

Đánh giá beam search:

```bash
python eval_table2.py --checkpoint checkpoints/vrptw20_best.pt --cohort cohorts/cohort_20TW.pt --decode beam --beam_size 10
```

Có thể lưu kết quả:

```bash
python eval_table2.py --checkpoint checkpoints/vrptw20_best.pt --cohort cohorts/cohort_20TW.pt --save_summary_csv results/drl_summary.csv --save_details_csv results/drl_details.csv
```

## 8. Benchmark heuristic

Ba heuristic hiện có:

- `nn`: nearest neighbor
- `ni`: insertion với regret
- `ri`: random insertion multi-start

Ví dụ:

```bash
python eval_heuristics_table2.py --method ni --cohort cohorts/cohort_20TW.pt --save_summary_csv results/ni_summary.csv --save_details_csv results/ni_details.csv
```

## 9. OR-Tools và các pipeline lai

### OR-Tools độc lập

```bash
python ortools_standalone.py --cohort cohorts/cohort_20TW.pt --time_limit_sec 5 --save_csv results/ortools_only.csv
```

### DRL làm lời giải khởi tạo cho OR-Tools

```bash
python or_tool_drl.py --checkpoint checkpoints/vrptw20_best.pt --cohort cohorts/cohort_20TW.pt --decode greedy --time_limit_sec 5 --save_csv results/drl_ortools.csv
```

### DRL + Large Neighborhood Search

```bash
python drl_lns.py --checkpoint checkpoints/vrptw20_best.pt --cohort cohorts/cohort_20TW.pt --decode greedy --lns_iterations 200 --destroy_ratio 0.2 --save_csv results/drl_lns.csv
```

### Heuristic + OR-Tools

```bash
python "or_tool+heuritic.py" --cohort cohorts/cohort_20TW.pt --method ni --time_limit_sec 5 --save_csv results/heuristic_ortools.csv
```

## 10. Checkpoint và dữ liệu mẫu hiện có

- Checkpoint:
  - `checkpoints/vrptw20_best.pt`
  - `checkpoints/vrptw50_best.pt`
- Cohort:
  - `cohorts/cohort_20TW.pt`
  - `cohorts/cohort_50TW.pt`
  - `cohorts/cohort_100TW.pt`
  - các bản `_small.pt`
- Kết quả/thực nghiệm:
  - thư mục `results/`
  - thư mục `Thuc_nghiem/`

## 11. Một số lưu ý kỹ thuật

- Hàm `generate_instance` trong `utils.py` sinh dữ liệu ngẫu nhiên chuẩn hóa trong miền `[0, 1]`.
- `inference.py` mặc định sẽ normalize tọa độ CSV trước khi đưa vào mô hình.
- `tour_length` trong các script DRL thường được tính trên tọa độ đã normalize.
- `Raw CSV length` trong `inference.py` là độ dài tính trên tọa độ gốc của file CSV.
- Nếu mô hình rơi vào `deadlock`, chi phí có thể đã bao gồm penalty lớn từ simulator.

## 12. Hướng phát triển tiếp

- Thêm `requirements.txt`.
- Thêm parser CLI cho `main.py` để tránh phải sửa tay tham số train.
- Thêm notebook hoặc script vẽ route trực quan.
- Bổ sung tài liệu về nguồn dữ liệu và cách tái lập thí nghiệm đầy đủ.
