# Tái lập kết quả Smart Buildings 2026

Bài nộp cuối **sub06-1** dùng một mô hình Attention, seed 42, sau vòng
DAgger đầu tiên. Run ID là `tv1_attention_v2_dagger_20261210a_r1`.

- Có sẵn `best.pt` của lượt chạy này → [chạy notebook nộp bài](#1-chạy-bài-nộp-trên-kaggle).
- Muốn kiểm tra mô hình trên dữ liệu validation → [chạy benchmark](#2-đánh-giá-mô-hình).
- Chỉ có mã nguồn → [tạo dữ liệu và huấn luyện lại](#3-huấn-luyện-lại-từ-đầu).

Git bỏ qua checkpoint `.pt` và dữ liệu rollout `.npz`. Các tệp JSON trong
`artifacts/manifests/` ghi thông tin từng lượt chạy. Để chấm lại đúng bộ
trọng số của nhóm, lấy `checkpoints/tv1_attention_v2_dagger_20261210a_r1/best.pt`
từ [Kaggle Dataset của nhóm](https://www.kaggle.com/datasets/ndtthanh/attention-v2-r1-bundle).

## 1. Chạy bài nộp trên Kaggle

1. Import [final_submission_offline.ipynb](kaggle_notebooks/final_submission_offline.ipynb)
   vào Kaggle và gắn dữ liệu cuộc thi.
2. Tạo hoặc gắn một **Private Dataset** có `best.pt` ngay ở thư mục gốc.
   Notebook đã tích hợp parser, bộ nhớ lịch sử và mã mô hình. Chỉ cần tải
   tệp trọng số lên dataset này.
3. Trong cell thiết lập, thay giá trị `BUNDLE_DIR` bằng đường dẫn thư mục
   chứa `best.pt` hiển thị trong **Input**. Notebook tự nối tên tệp vào đường dẫn.
4. Chọn **Accelerator = None** và **Internet = Off**. Chạy tất cả các cell
   với public example test. Cell nạp mô hình kiểm tra run ID, owner `tv1`,
   seed `42`, kiến trúc `attention` và thông tin chuẩn hóa. Cell cuối gọi
   `SmartBuildingsInferenceServer`.
5. Khi chạy thử thành công, chọn **Save Version → Save & Run All** và nộp
   phiên bản đã chạy xong.

Để kiểm tra bản sao trên máy, chạy PowerShell từ thư mục gốc repo.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath checkpoints/tv1_attention_v2_dagger_20261210a_r1/best.pt |
  Select-Object -ExpandProperty Hash
```

SHA-256 của checkpoint trong [manifest Full 30](artifacts/manifests/ensemble/tv1_single_eval_full_30_20261211attn.json)
là `a341702a73649075cdad205295e47c93237fe798f7dc8dec6a7f91017590a7be`.
Khi huấn luyện lại, trọng số và điểm có thể thay đổi theo môi trường chạy.

## 2. Đánh giá mô hình

### Kết quả đối chiếu

| Phép đánh giá | Điểm của sub06-1 | Nguồn |
| --- | ---: | --- |
| Proxy 6 | 0.022863 | [6 kịch bản](artifacts/results/ensemble/per_scenario_results_tv1_single_eval_proxy_6_20261211attn.csv) |
| Full 30 | 0.030365 | [30 kịch bản](artifacts/results/ensemble/per_scenario_results_tv1_single_eval_full_30_20261211attn.csv) |
| Kaggle Public LB | 0.02728 | [Dòng sub06-1](artifacts/results/leaderboard_submissions.csv) |

Với hai tập validation, mỗi kịch bản chạy 8.640 bước. Lấy trung bình
cột `abs_mean_reward` trên các kịch bản, điểm càng thấp càng tốt.
Kaggle tính Public LB riêng khi chấm bài. Hai CSV trên nằm trong thư mục
`ensemble/` vì nhóm dùng chung notebook đánh giá mô hình đơn và tổ hợp.

Có thể kiểm tra lại cả hai điểm validation từ CSV bằng PowerShell ngay sau khi clone.

```powershell
Get-ChildItem artifacts/results/ensemble/per_scenario_results_tv1_single_eval_*_20261211attn.csv |
  ForEach-Object {
    $rows = Import-Csv -LiteralPath $_.FullName
    $scores = $rows | Measure-Object -Property abs_mean_reward -Average
    "{0}  n={1}  score={2:F6}" -f $_.Name, $scores.Count, $scores.Average
  }
```

### Chạy benchmark trên Kaggle

Mở [ensemble_eval_benchmark.ipynb](kaggle_notebooks/evaluation/ensemble_eval_benchmark.ipynb)
trên CPU, bật Internet để tải repo và gắn dataset chứa checkpoint R1.
Đặt `MODEL_MODE = "single"`, `ATTENTION_CHECKPOINT` trỏ tới **tệp** `best.pt`
và `RUN_TAG = "20261211attn"` để dùng tên lượt chạy trong bảng.
Giữ nguyên checkpoint, `RUN_TAG` và `REPO_REF` giữa các phiên của một phép đo.

1. Chạy `OPERATION = "smoke"` để kiểm tra đầu vào và suy luận.
2. Với Proxy 6, chạy hai phiên `proxy6_shard0` và `proxy6_shard1`.
   Với Full 30, chạy năm phiên từ `full30_shard0` đến `full30_shard4`.
3. Gom các ZIP đầu ra của từng tập vào một Kaggle Dataset, gắn lại vào
   notebook rồi chạy `proxy6_merge` hoặc `full30_merge`. Kiểm tra số dòng,
   `total_steps = 8640` và `nan_count = 0` trong CSV trước khi so điểm.

### Chạy trên máy bằng PowerShell

Dùng Python 3.12 tại thư mục gốc repo. Các lệnh bên dưới dùng cùng môi trường
cho benchmark và huấn luyện Student.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[learned]"
```

Script ghi mã commit vào manifest. Nếu chạy từ bản ZIP thiếu thư mục
`.git`, đặt `$env:GIT_COMMIT_HASH` bằng mã commit đã dùng để tạo ZIP.

Chạy thử 288 bước mỗi kịch bản với checkpoint R1. Biến môi trường chỉ có hiệu lực trong
phiên PowerShell hiện tại và các tiến trình con. Khi thiếu checkpoint,
policy `transfer` mặc định dùng V28.

```powershell
$env:SMART_BUILDINGS_STUDENT_CHECKPOINT = (Resolve-Path -ErrorAction Stop "checkpoints/tv1_attention_v2_dagger_20261210a_r1/best.pt").Path
$split = "smoke"
python -m scripts.run_benchmark --policies transfer --owner tv1 --workers 1 `
  --split $split --run-id "repro_r1_$split" `
  --output-csv "results/repro/results/$split.csv" `
  --manifest-dir results/repro/manifests `
  --shards-dir results/repro/shards --eval-trees-dir results/repro/trees
```

Đổi `$split` thành `"proxy_6"` hoặc `"full_30"` rồi chạy lại lệnh Python
để chấm toàn bộ tập tương ứng. Dùng run ID mới khi chạy lại cùng một tập.
Kết quả nằm trong `results/repro/`. Khi muốn quay lại V28, chạy
`Remove-Item Env:SMART_BUILDINGS_STUDENT_CHECKPOINT`.

## 3. Huấn luyện lại từ đầu

Các notebook dưới đây tải mã từ GitHub nên cần bật Internet. Kiểm tra
`REPO_URL` và nhánh ở cell thiết lập, nhất là `BRANCH` trong notebook BC
đang trỏ tới `dev-tv1`. Dùng `main` nếu muốn chạy mã hiện tại. Để đối chiếu
phiên bản đã chạy, xem trường `git_commit_hash` trong từng manifest.
Chuyển đầu ra giữa các phiên bằng Kaggle Private Dataset và thay các đường
dẫn mẫu bằng đường dẫn trong **Input**.

### Bước 1. Tạo 60 kịch bản tổng hợp trên CPU

Trong [tv2_synthetic_factory.ipynb](kaggle_notebooks/data_factory/tv2_synthetic_factory.ipynb),
đặt `TEST_ONE_BUILDING = False` và `RUN_SCENARIO_GENERATION = True` cho
lần tạo dữ liệu. Dùng seed bắt đầu 500, kiểm tra đủ 60 tòa nhà, 60 kịch bản
và `Audit Overlap = 0`. Giữ gói `sb2026-synthetic-60` gồm thông tin tòa nhà,
kịch bản và `synthetic_set.yaml` cho cả rollout BC và DAgger.

### Bước 2. Thu thập dữ liệu Multi-Teacher trên CPU

Gắn bộ dữ liệu bước 1 vào [tv2_rollout_60.ipynb](kaggle_notebooks/data_factory/tv2_rollout_60.ipynb).
**Đổi `RUN_ID` từ `tv2_rollout_60b_v1` thành `tv2_rollout_60b_v2`** trước
khi chạy shard đầu tiên để khớp với `EXPECTED_ROLLOUT_RUN_ID` ở bước 3.

Chạy lần lượt `MODE = "shard0"` đến `"shard4"`, mỗi phiên 12 kịch bản.
Gắn đủ năm cặp `.npz` và `.json` vào phiên `MODE = "merge"`.
Kiểm tra [lượt rollout v2](artifacts/manifests/teacher/tv2_rollout_60b_v2.json)
gồm 60 episode × 8.640 bước = 518.400 bước. Lưu
`rollout_tv2_rollout_60b_v2_merged.npz` vào dataset `sb2026-multiteacher-v2`.

### Bước 3. Huấn luyện Attention bằng Behavior Cloning (BC) trên GPU

Gắn archive đã gộp vào [tv1_training_attention.ipynb](kaggle_notebooks/training/tv1_training_attention.ipynb).
Sửa các giá trị trong cell cấu hình **trước khi tạo** `selected_runs`.

| Tham số | Giá trị cho [lượt BC của nhóm](artifacts/manifests/bc/tv1_attn_h128_l2_s42.json) |
| --- | --- |
| `MODEL_ARCH` | `"attention"` |
| `RUN_ID` | `"tv1_attn_h128_l2_s42"` |
| Trường `seed` trong `EXPERIMENT` | `42` |
| Lịch sử, hidden dim, số lớp, số head | 16, 128, 2, 4 |
| Epoch, batch size, learning rate | 5, 128, 0.0003 |

Giữ `best.pt` của lượt BC để thu thập dữ liệu và khởi tạo mô hình ở vòng R1.

### Bước 4. Thu thập DAgger R1 trên CPU

Gắn `sb2026-synthetic-60` và checkpoint BC vào
[dagger_rollout_r1.ipynb](kaggle_notebooks/training/dagger_rollout_r1.ipynb).
Đặt `MODEL_NAME = "attention_v2"`, `RUN_TAG = "20261210a"` và
`CHECKPOINT_PATH` trỏ tới `best.pt` của bước 3. Chạy bốn phiên với
`SHARD_INDEX` từ 0 đến 3, giữ `BETA = 0.5`. Gom đủ bốn shard của cùng
lượt chạy, tổng cộng 15 kịch bản × 8.640 bước.

### Bước 5. Fine-tune DAgger R1 trên GPU

Mở [dagger_train_r1.ipynb](kaggle_notebooks/training/dagger_train_r1.ipynb).
Đặt `MODEL_NAME = "attention_v2"` và `RUN_TAG = "20261210a"`.
Cấu hình ba đầu vào sau trong cùng phiên.

| Biến | Đầu vào |
| --- | --- |
| `BC_DATASET_PATH` | Thư mục chứa archive BC đã gộp ở bước 2 |
| `INIT_CHECKPOINT_PATH` | Tệp `best.pt` của bước 3 |
| `DAGGER_R1_DATASET_PATH` | Thư mục chứa bốn shard Attention ở bước 4 |

Huấn luyện 3 epoch với batch size 128 và learning rate 0.0001 trên 60 episode
BC và 15 episode DAgger. Kiểm tra [manifest R1](artifacts/manifests/dagger/tv1_attention_v2_dagger_20261210a_r1.json)
và lấy `best.pt` từ ZIP đầu ra để chạy phần 1 hoặc 2. Bài nộp sub06-1
dừng ở vòng này.

## 4. Huấn luyện BC trên máy với cấu hình riêng

Lệnh sau dùng [train_config.yaml](configs/train_config.yaml) mặc định
(seed 17, hidden dim 256, 3 lớp, 20 epoch). Để dùng cấu hình BC của sub06-1,
tạo bản sao YAML và chỉnh theo bảng ở bước 3, thêm `training.num_workers: 2`
rồi truyền đường dẫn bản sao qua `--config`.

```powershell
python -m src.training.train_distill `
  --config configs/train_config.yaml `
  --run-id tv1_attn_bc01 `
  --dataset-path data/tv2/rollouts/rollout_tv2_rollout_60b_v2_merged.npz `
  --output-dir checkpoints/tv1_attn_bc01
```

`--dataset-path` nhận một archive hoặc thư mục các shard. Chọn một trong
hai cách để mỗi episode chỉ xuất hiện một lần. Cấu hình YAML quy định cả
trọng số loss và kiểm tra overfit trên một batch nhỏ. Để thử GRU hoặc
Residual MLP, đặt `model.arch_type` thành `gru` hoặc `mlp`.

Script ghi `best.pt`, `last.pt` và `history.csv` vào thư mục checkpoint,
đồng thời ghi manifest vào `artifacts/manifests/`. Để tiếp tục lượt chạy,
thêm `--resume-from checkpoints/tv1_attn_bc01/last.pt` vào lệnh trên.
Dùng run ID và thư mục đầu ra mới khi đổi cấu hình.

## 5. Cập nhật danh sách lượt chạy

Sau khi thêm, xóa hoặc di chuyển manifest trong `artifacts/manifests/`,
chạy lệnh sau từ thư mục gốc.

```powershell
python -m src.utils.manifest --rebuild-registry
```

Lệnh tạo lại [run_registry.csv](artifacts/results/run_registry.csv) từ JSON
trong các thư mục con. Điểm Public LB và trạng thái nộp bài được ghi riêng
trong [leaderboard_submissions.csv](artifacts/results/leaderboard_submissions.csv)
bằng [update_leaderboard.py](scripts/update_leaderboard.py).
