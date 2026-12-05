# Huấn luyện Student bằng chưng cất (Chặng 2)

Cài thêm gói tùy chọn dành cho huấn luyện bên cạnh các gói thông thường của
repository:

```powershell
python -m pip install -e ".[learned]"
```

Có thể huấn luyện từ một tệp rollout hoặc thư mục chứa các tệp rollout `.npz`.
Tệp cấu hình YAML quy định H=16, kiến trúc mô hình, bộ tối ưu, trọng số loss và
cổng kiểm tra bắt buộc: mô hình phải overfit được một batch nhỏ.

```powershell
python -m src.training.train_distill `
  --config configs/train_config.yaml `
  --run-id tv1_attn_bc01 `
  --dataset-path data/tv2/rollouts `
  --output-dir checkpoints/tv1_attn_bc01
```

Script ghi `best.pt`, `last.pt` (để tiếp tục huấn luyện) và `history.csv` vào thư
mục checkpoint riêng của lượt chạy; đồng thời ghi manifest vào
`artifacts/manifests/`. Dùng `--resume-from` cùng `last.pt` để tiếp tục huấn
luyện. Hãy dùng run ID mới nếu thay đổi cấu hình. Để huấn luyện ứng viên GRU hoặc
Residual MLP, đặt `model.arch_type` trong một tệp cấu hình riêng thành `gru` hoặc
`mlp`.

Policy `transfer` trên máy vẫn dùng V28, trừ khi chỉ định rõ một checkpoint đã
huấn luyện. Để đánh giá Student trên máy, đặt biến môi trường
`SMART_BUILDINGS_STUDENT_CHECKPOINT` trỏ tới tệp `best.pt` trước khi chạy tiến
trình đánh giá. Khi suy luận, policy vẫn sử dụng metadata riêng của từng tòa nhà
và giữ lịch sử tách biệt cho từng instance. Notebook nộp bài vẫn độc lập, không
import `src/`.