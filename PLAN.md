

| NEURIPS 2026 SMART BUILDINGS CHALLENGE TÀI LIỆU ĐẶC TẢ KỸ THUẬT & KẾ HOẠCH TRIỂN KHAI (ĐỒNG BỘ 100% STARTER KIT & V28) 10 NGÀY CHIA 2 CHU KỲ RESET GPU (NGÀY 1–5 & NGÀY 6–10)  \|  \>= 5 SUBMISSIONS/TUẦN  \|  DUAL-V28 DISTILLATION \+ DAGGER |
| :---- |

| Thông tin | Nội dung |
| :---- | :---- |
| **GitHub Repository** | https\://github.com/NDTThanh-f/smart-buildings-2026-starter-kit (Public Repo fork từ Starter Kit chính thức). Giữ nguyên trạng \`README.md\` gốc và toàn bộ core \`smart\_buildings/\`; hướng dẫn nhóm viết riêng tại \`REPRODUCE.md\` và bản kế hoạch cho Coding AI lưu tại \`PLAN.md\`. |
| **Notebook & Lõi V28 trong Repo** | Mã nguồn tham chiếu lưu sẵn tại \`kaggle\_notebooks/ref\_v28\_grandmaster.ipynb\` và trích xuất lõi vật lý \`ApexZeroRegretV28\` thành \`src/policies/v28\_base.py\` (nguồn gốc: santiagozazo/neurips-smart-buildings-v28-grandmaster, Public LB 0.01002). Chỉ dùng duy nhất notebook này làm nền gốc, không dùng HotStorage340. |
| **Chiến lược mô hình** | Pipeline có cổng kiểm soát (Decision Gates): Multi-Teacher Oracle (Dual-V28 cải tiến dựa trên \`v28\_base.py\`) → Student Supervised BC/Distillation (MLP Baseline gọn → Spatio-Temporal Attention nhỏ, kiểm tra overfit batch nhỏ trước) → DAgger pilot & mở rộng 3–4 rounds → Ensemble thử nghiệm (2–3 candidates, giữ single model làm fallback). |
| **Chu kỳ Compute & Reset GPU** | 10 ngày chia thành 2 chu kỳ reset quota độc lập: Chu kỳ 1 (Ngày 1–5: 26–28h GPU/người) và Chu kỳ 2 (Ngày 6–10: sau khi Kaggle reset quota GPU cuối Ngày 5, có thêm 26–28h GPU/người mới hoàn toàn). Mọi phiên chạy tự động ghi thông số GPU/CPU vào \`manifest.json\`. |
| **Chỉ tiêu Submission (Giảng viên)** | Bắt buộc \>= 5 submissions/tuần. Hai thành viên gộp chung 1 Kaggle Team từ Ngày 1; Thành (TV1) phụ trách chính đóng gói & nộp bài qua \`SmartBuildingsInferenceServer\` (11 mốc nộp: 6 submissions Ngày 1–5 chốt Tuần 1, 5 submissions Ngày 6–10 chốt Tuần 2). Các bản Teacher nộp trên CPU (0h GPU). |
| **Thành viên & Phân công** | Thành (TV1 — Trưởng nhóm): Parser/interface (\`BuildingGraphParser\`, \`HistoryBuffer\`), Student (MLP & Attention), training, \`TransferPolicy\` wrapper, DAgger/Ensemble, offline submission & release.Tấn (TV2 — Owner Multi-Teacher): Trực tiếp thiết kế, cài đặt & giải thích kỹ thuật cặp Multi-Teacher (\`V28-Reactive\` \+ \`V28-Lookahead\`), Data Factory (40–45 tòa nhà cỡ chuẩn \~350k–400k bước), data audit, benchmark qua \`score\_leaderboard.py\` & results. |
| **Phạm vi 10 ngày** | Tập trung 100% vào lập trình, huấn luyện, nộp Leaderboard và lưu trữ đầy đủ bằng chứng thực nghiệm (\`artifacts/manifests/\` \+ \`artifacts/results/\`). Việc viết báo cáo tách sang giai đoạn riêng sau Ngày 10\. |

**1\. Mục tiêu, phạm vi và quy tắc đánh giá (Scoring)**

Xây dựng tác tử điều khiển HVAC có khả năng tổng quát hóa Zero-shot sang các tòa nhà và chuỗi thời tiết chưa từng thấy (unseen buildings & weather strips) trong tập Official Hidden Test. Nhóm tuân thủ nghiêm ngặt quy tắc tính điểm chuẩn của Starter Kit (\`score\_leaderboard.py\`):

* **1\. Độ dài kịch bản chuẩn (Horizon):** Mỗi kịch bản (scenario) kéo dài đúng 8.640 bước (30 ngày × 24 giờ × 12 bước/giờ, mỗi timestep 5 phút), không có giai đoạn warm-up.  
* **2\. Công thức tính điểm (Score):** Tính phần thưởng trung bình mỗi bước của từng kịch bản (mean\_reward\_i \= total\_reward\_i / 8640), sau đó lấy trung bình trị tuyệt đối trên toàn bộ tập kịch bản với trọng số bằng nhau: score \= mean\_i(\|mean\_reward\_i \- 0\|). Vì reward từng bước không dương (tổ hợp 0.6 comfort \+ 0.2 energy \+ 0.2 carbon), score càng gần 0 càng tốt.  
* **3\. Quy tắc so sánh & Smoke Test:** Mọi mô hình (Baseline, V28 gốc, từng Teacher, Student, DAgger, Ensemble) bắt buộc so sánh trên cùng tập validation và cùng horizon 8.640 bước. Chạy 288 bước (1 ngày) chỉ dùng làm smoke test kiểm tra lỗi code và kiểm tra trước khi nộp nháp Teacher, tuyệt đối không dùng làm kết quả xếp hạng.  
* **4\. Tập Validation & Baseline có sẵn:** Khóa cứng 30 kịch bản gốc trong \`smart\_buildings/training\_scenarios/\` (định nghĩa tại \`smart\_buildings/training\_set.yaml\`: 6 tòa nhà \`building\_train\_1,2,4,5,7,8\` × 5 trạm thời tiết \`atlanta, denver, fairbanks, phoenix, singapore\`) làm tập Validation. Không cần chạy lại 4 baseline gốc vì điểm chuẩn 8.640 bước đã có sẵn trong \`baseline\_returns.json\` để \`score\_leaderboard.py\` đối chiếu trực tiếp.  
* **5\. Phân chia Train vs Validation:** Tập sinh dữ liệu huấn luyện tách biệt hoàn toàn theo \`building\_id\` (sử dụng seed \>= 500 qua \`run\_floor\_generator.py\` kết hợp với các weather strips sẵn có, bao gồm cả trạm dự phòng \`minneapolis\`).

**2\. Kiến trúc và Pipeline đề xuất (Decision-Gated Pipeline)**

Toàn bộ luồng phát triển được tổ chức theo kiến trúc tuần tự có các cổng quyết định (Decision Gates) — chỉ mở khóa giai đoạn tiếp theo khi giai đoạn trước đạt chuẩn ổn định và chứng minh được cải thiện định lượng:

Baseline có sẵn (\`baseline\_returns.json\` \+ \`v28\_base.py\` gốc)  
        ↓  
Multi-Teacher Oracle (TV2: \`src/policies/multi\_teacher\_oracle.py\` \-\> V28Reactive & V28Lookahead độc lập)  
        ↓  
Teacher rollout \-\> dataset shards (.npz) \+ manifest.json (kèm log GPU/CPU)  
        ↓  
Student supervised learning (BC / Distillation) — TV1 (\`src/models/policy\_net.py\`)  
        ↓  \[Cổng 1: Chỉ mở khóa khi BC rollout không crash & vượt overfit batch test\]  
DAgger pilot (1 round) \-\> bổ sung state Student gặp \+ Teacher labels (mở rộng tối đa 3–4 rounds nếu cải thiện)  
        ↓  \[Cổng 2: Chỉ mở khóa nếu benchmark 8.640 bước có cải thiện rõ rệt\]  
2–3 model candidates \-\> Ensemble thử nghiệm (bắt đầu từ 2 models; giữ single model làm fallback)  
        ↓  
Validation (30 scenarios × 8.640 steps qua \`evaluate.py\` \+ \`score\_leaderboard.py\`) / chọn best \+ fallback  
        ↓  
Kaggle submission (\`final\_submission\_offline.ipynb\`, Internet OFF — \`SmartBuildingsInferenceServer\`)

**2.1. Multi-Teacher (TV2 — Tấn sở hữu trực tiếp & giải thích kỹ thuật)**

TV2 (Tấn) trực tiếp thiết kế, cài đặt, kiểm thử và nắm vững cơ chế vật lý để giải thích cặp Multi-Teacher trước giảng viên. Cả hai Teacher đặt trong \`src/policies/multi\_teacher\_oracle.py\`, kế thừa trực tiếp từ lớp cha \`src/policies/v28\_base.py\` (\`ApexZeroRegretV28\`). Vì hai Teacher hoạt động độc lập ở tầng quyết định, TV2 cài đặt và nộp thử cả hai ngay trong Ngày 2\. Tuyệt đối không đóng gói hay nộp \`v28\_base.py\` nguyên trạng nếu không có thuật toán cải tiến bọc ngoài.

* **Phần kế thừa từ V28 gốc (v28\_base.py):** Bản V28 công khai gốc (\`ApexZeroRegretV28\`) đã có sẵn: bounded RLS với hệ số quên cố định \`0.997\`, lưới SAT mịn 0.25K, tái tuần hoàn 0.65 economizer, nới lỏng biên tiện nghi theo độ tin cậy (\`model\_error \<= 0.03\`), ngắt lò hơi khi trống người (332K/338K) và tối ưu giảm áp suất bơm \`differential\_pressure\_setpoint\` theo độ mở van.  
* **Phần thuật toán nhóm tự implement (Đóng góp cốt lõi):** Để tránh trùng lặp với V28 gốc và vá đúng 3 điểm yếu thật sự trong code V28, nhóm cài đặt 3 nâng cấp mới: (1) Thay \`forgetting=0.997\` cố định bằng hệ số quên động λ\_t ∈ \[0.985, 0.999\] điều chỉnh theo sai số dự báo nhân quả; (2) Rút ngắn đuôi giữ nhiệt bồn nước nóng 72 giờ (\`72 \* 12\` bước) trong \`\_water\_target()\`, ngắt xả bồn ở ngưỡng mở van 88% và ép \`differential\_pressure\_setpoint \= 0.0\` khi trống người; (3) Mở rộng dự phóng \`\_free\_drift\` 12 bước (1 giờ tới) cho mọi khung giờ có người để chủ động Pre-Cooling trước tải đỉnh.  
* **Nguyên tắc vận hành Oracle/Selector:** Không mặc định Oracle/selector luôn tốt hơn Teacher đơn (cần đo điểm đối chứng giữa V28 gốc, V28-Reactive, V28-Lookahead và Multi-Teacher trên cả Validation lẫn Public LB). Selector tuyệt đối không được dùng reward tương lai để quyết định action.

| Teacher | Cơ chế cốt lõi | Chi tiết thuật toán tự viết thêm (TV2 cài đặt) |
| :---- | :---- | :---- |
| **Teacher 1:V28-Reactive(Phản xạ 1 bước tối ưu năng lượng)** | Kế thừa \`v28\_base.py\`, tối ưu hóa điểm vận hành AHU và van nước nóng cho bước tiếp theo (t+1) với nhận dạng vật lý thích nghi. | • Causal Forecast-Error Feedback & Variable Forgetting λ\_t: Thay \`forgetting=0.997\` cứng của V28 gốc bằng λ\_t động theo sai số dự báo \`ref\_error\`/\`arx\_error\` để bám nhanh khi thời tiết đổi đột ngột.• Rút ngắn giữ nhiệt & Ngắt xả 88%: Khắc phục lỗi giữ nhiệt lò hơi suốt 72h (\`72\*12\`) của V28 gốc; ngắt xả bồn khi độ mở van vượt 88%.• Ngắt bơm tuần hoàn khi trống người: Ép chênh áp bơm dP \= 0 khi \`is\_confirmed\_empty \= True\`. |
| **Teacher 2:V28-Lookahead(Hoạch định quỹ đạo 1 giờ tới)** | Kế thừa hàm dự báo vật lý \`\_free\_drift\` từ \`v28\_base.py\` để chạy vòng lặp dự phóng trạng thái nhiệt tòa nhà 12 bước tiếp theo (1 giờ tới) giả định không bật điều hòa. | • Vòng lặp 12 bước thuần NumPy/Python: Chạy \`for step in range(12):\` gọn nhẹ, không dùng thư viện tối ưu nặng nề (loại bỏ hoàn toàn Optuna).• Pre-Cooling & Early Charging chủ động: Mở rộng dự báo sang cả khung giờ có người (không chỉ lúc \`comfort\_mode\_soon\` như V28 gốc) để dịch chuyển trước dải nhiệt (low, high) và hút gió mát ngoài trời trước đỉnh nắng.• Cơ chế an toàn: Chỉ kích hoạt Lookahead khi sai số dự báo \_free\_drift nằm dưới ngưỡng tin cậy; nếu vượt ngưỡng tự động lùi về V28-Reactive. |

**2.2. Student Policy Network (TV1 — Thành)**

* **Lộ trình kiến trúc:** Bắt đầu từ kiến trúc gọn nhẹ (MLP Baseline \+ History Window) trước khi nâng cấp lên Spatio-Temporal Self-Attention nhỏ để kiểm chứng định lượng mức cải thiện.  
* **Biểu diễn đặc trưng & Khóa bẫy Action Space:** Kế thừa trực tiếp bộ trích xuất vật lý từ V28 (\`\_geometry\_priors\` từ \`zone\_map\`, \`ahu\_zone\_assignments\` ánh xạ \`room\_N\` \-\> \`VAV\_N\`, khử chuẩn hóa cảm biến Kelvin thô 150–450K và Z-score). Đọc chính xác các bảng chỉ số hành động đan xen (\`temp\_indices\`, \`pressure\_indices\`, \`recirculation\_indices\`, \`water\_indices\`, \`zone\_action\_indices\`) và gán tường minh giá trị nghỉ thay vì \`0.0\` (vốn tương ứng mở 50%).  
* **Đầu ra & Hàm mất mát:** Continuous head dự đoán action đã chuẩn hóa trong khoảng \[-1, 1\] (huấn luyện với SmoothL1 / MSE loss); discrete head dự đoán logits (huấn luyện với BCEWithLogitsLoss).  
* **Cổng kiểm tra bắt buộc (Sanity Gate):** Bắt buộc chạy kiểm tra overfit một batch nhỏ (loss giảm về gần 0\) để xác nhận luồng gradient và tensor shape trước khi chạy huấn luyện quy mô lớn trên \~350k–400k bước.

**2.3. DAgger và Ensemble (Mở khóa có điều kiện)**

* **Quy tắc triển khai DAgger:** DAgger chỉ được mở khóa khi Student BC rollout chạy hết 8.640 bước không crash, gọi được Multi-Teacher Oracle và pilot có thể đo benchmark. Bắt đầu từ 1 round pilot (beta \= 0.7); chỉ tiếp tục mở rộng lên tối đa 3–4 rounds (beta giảm dần 0.4 → 0.15 → 0.0) nếu điểm validation thực sự cải thiện và quỹ GPU Chu kỳ 2 cho phép.  
* **Quy tắc triển khai Ensemble:** Ensemble bắt đầu từ 2 checkpoint khác seed/cấu hình. Chỉ huấn luyện và thêm model thứ 3 khi tổ hợp mang lại lợi ích rõ rệt cả về score, runtime CPU và kích thước file. Candidate đơn tốt nhất (Single Best Student) luôn được giữ lại làm phương án dự phòng (fallback) an toàn.

**3\. Quy tắc dữ liệu, tính tái lập, bằng chứng báo cáo & Hỗ trợ TV2**

Trong 10 ngày này nhóm không soạn thảo văn bản báo cáo, nhưng mọi lần chạy và mọi lần nộp bài đều tự động xuất đầy đủ bằng chứng định lượng vào thư mục \`artifacts/\` để sẵn sàng tổng hợp báo cáo sau Ngày 10\.

**3.1. Quy tắc tái lập, ghi log GPU vào Manifest & 6 nhóm bằng chứng**

* **Auto-Manifest truy vết & GPU Telemetry:** Mỗi lần thu thập dữ liệu, huấn luyện hoặc đánh giá đều sinh \`run\_id\` duy nhất và tự động ghi file \`artifacts/manifests/\<run\_id\>.json\` chứa đủ: \`run\_id\`, \`git\_commit\_hash\`, \`seed\`, \`split\`, \`building\_ids\`, \`scenario\_ids\`, \`total\_episodes\`, \`total\_steps\`, \`feature\_schema\_version\`, \`teacher\_version\`, và khối \`compute\` (\`quota\_cycle\`, \`accelerator\`, \`gpu\_name\`, \`gpu\_count\`, \`wall\_time\_minutes\`, \`estimated\_gpu\_hours\`) đo tự động qua \`torch.cuda\`.  
* **Chống rò rỉ dữ liệu & Tối ưu kích thước tòa nhà Train:** Tách biệt Train/Validation theo \`building\_id\` (Validation khóa cứng 6 tòa nhà \`building\_train\_1,2,4,5,7,8\`; Train sinh mới từ seed \>= 500 với kích thước \`width=(320, 420), height=(180, 260)\` tương đương tòa nhà chuẩn để tối ưu tốc độ mô phỏng); đặt lệnh \`assert set(train\_building\_ids).isdisjoint(val\_building\_ids)\` ngay đầu pipeline để đảm bảo Audit Overlap \= 0\.  
* **Lưu trữ Checkpoint an toàn:** Lưu đồng thời \`best.pt\` và \`last.pt\` (kèm model, optimizer, scheduler, epoch/step và RNG state) để phục hồi tức thì khi Kaggle ngắt phiên.

| Nhóm bằng chứng | Định dạng & Nơi lưu | Nội dung chi tiết phục vụ phân tích trong báo cáo sau Ngày 10 |
| :---- | :---- | :---- |
| **1\. Bảng điểm 30 kịch bản (8.640 bước)** | artifacts/results/\<run\_id\>\_scores.csv | Overall score (xuất qua \`score\_leaderboard.py\` đối chiếu \`baseline\_returns.json\`), mean/median/worst và phân rã từng kịch bản/weather cho: V28 gốc, V28-Reactive, V28-Lookahead, Multi-Teacher, Student MLP, Student Attention, DAgger r1..r4 và Ensemble. |
| **2\. Nhật ký nộp bài Leaderboard** | artifacts/results/leaderboard\_submissions.csv | Ghi lại toàn bộ 11 lần nộp (sub\_id, date, cycle, run\_id khớp manifest.json, bundle\_version, model\_name, accelerator, val\_score\_30, public\_lb\_score) để đối chiếu Validation vs Public LB và chứng minh đạt \>= 5 submissions/tuần. |
| **3\. Nhật ký kiểm toán dữ liệu (Data Audit)** | artifacts/manifests/data\_audit\_\<ver\>.json | Phân phối nhiệt độ ngoài trời, số phòng/AHU của 40–45 tòa nhà huấn luyện (\~350k–400k bước), tỷ lệ chọn nhãn V28-Reactive vs V28-Lookahead, xác nhận 0 NaN và Audit Overlap \= 0\. |
| **4\. Đường cong huấn luyện & DAgger** | artifacts/results/\<run\_id\>\_history.csv | Loss theo epoch (continuous SmoothL1 \+ discrete BCE), sai số dự báo \_free\_drift của RLS và mức giảm lỗi qua từng vòng DAgger. |
| **5\. Chuỗi thời gian vận hành mẫu** | artifacts/results/trace\_\<scenario\>.npz | Dữ liệu 48 giờ (576 bước) của 2 kịch bản điển hình (1 nóng, 1 lạnh) ghi lại nhiệt độ phòng, nhiệt độ ngoài trời, độ mở van, tín hiệu comfort\_mode\_soon để vẽ biểu đồ minh họa Pre-Cooling & ngắt xả 88%. |
| **6\. Thông số hệ thống, GPU & Runtime** | artifacts/manifests/runtime\_profile.json & \<run\_id\>.json | Số lượng tham số mô hình, dung lượng file .pt, giờ GPU đã tiêu thụ theo từng chu kỳ, thời gian suy luận (ms/step) và peak RAM trên CPU Kaggle ở chế độ Offline. |

**3.2. Ba cơ chế "Đường ray tự động" hỗ trợ TV2 (Giảm thiểu thao tác thủ công)**

| CƠ CHẾ TỰ ĐỘNG HÓA QUY TRÌNH CHO TV2 (TẤN) 1\. Tự động xuất bằng chứng báo cáo, log GPU & Manifest: Hàm \`save\_manifest()\` (tự động đo giờ GPU/CPU) và bộ xuất CSV được nhúng sẵn ở cuối \`collect\_multiteacher\_data.py\` và \`run\_benchmark.py\` (gọi trực tiếp \`evaluate.py\` và \`score\_leaderboard.py\` có sẵn). TV2 chỉ cần chạy script, toàn bộ file JSON/CSV tự động lưu đúng chuẩn vào \`artifacts/\`. 2\. Nhánh Git riêng \`dev-tv2\` \+ 3 lệnh cố định: File \`.gitignore\` trên nhánh \`main\` giữ nguyên quy tắc chặn \`results/\`, \`smart\_buildings/results/\`, \`smart\_buildings/test\_\*\` của Starter Kit và bổ sung chặn \`data/\`, \`checkpoints/\`, \`\*.npz\`, \`\*.pt\`. TV2 làm việc trên nhánh \`dev-tv2\` và chỉ cần chạy đúng 3 lệnh sau khi hoàn thành task để TV1 review & merge PR: 3\. Tự động đẩy Kaggle Private Dataset bằng CLI: Cell cuối cùng trong \`kaggle\_notebooks/tv2\_data\_factory\_eval.ipynb\` đã viết sẵn lệnh \`kaggle datasets version \-p /kaggle/working/output\_data \-m "update data" \--dir-mode zip\` để tự động đóng gói và cập nhật thẳng lên Private Dataset chung của nhóm mà không cần tải về máy. git add artifacts/ src/ scripts/ smart\_buildings/baselines/transfer\_policy.pygit commit \-m "tv2: update teacher and benchmark results"git push origin dev-tv2 |
| :---- |

**4\. Cấu trúc Repository & Phân quyền sở hữu**

Sử dụng trực tiếp Public Repository đã fork: https\://github.com/NDTThanh-f/smart-buildings-2026-starter-kit. Giữ nguyên 100% thư mục \`smart\_buildings/\` của ban tổ chức (chỉ chỉnh sửa duy nhất \`smart\_buildings/baselines/transfer\_policy.py\` làm cổng wrapper mỏng gọi sang \`src/\` để không phá vỡ \`POLICY\_MAP\` trong \`evaluate.py\` và tránh xung đột namespace khi nộp Offline trên Kaggle). Đồng thời, đặt file \`PLAN.md\` (bản kế hoạch dạng Markdown) ngay tại thư mục gốc làm tài liệu ngữ cảnh chuẩn (Single Source of Truth) để các công cụ Coding AI bám sát cây thư mục, chữ ký hàm (Interface Contract) và các quy tắc khóa bẫy kỹ thuật khi sinh mã nguồn.

smart-buildings-2026-starter-kit/               \[Public Repo: github.com/NDTThanh-f/smart-buildings-2026-starter-kit\]  
├── README.md                                  \[Starter Kit – giữ nguyên trạng tài liệu ban tổ chức\]  
├── REPRODUCE.md                               \[C: hướng dẫn nhóm; TV1 kiến trúc, TV2 pipeline/data\]  
├── PLAN.md                                    \[Kế hoạch triển khai dạng Markdown cho Coding AI\]  
├── baseline\_returns.json                      \[Starter Kit – điểm chuẩn 8.640 bước của 4 baselines\]  
├── score\_leaderboard.py                       \[Starter Kit – công cụ tính điểm chuẩn của cuộc thi\]  
├── configs/  
│   ├── train\_config.yaml                      \[TV1: training, loss, seed, DAgger settings\]  
│   └── ensemble\_members.yaml                  \[TV1: configs model candidate nếu ensemble được giữ\]  
├── smart\_buildings/                           \[Starter Kit – GIỮ NGUYÊN 100%, chỉ sửa transfer\_policy.py\]  
│   ├── baselines/  
│   │   └── transfer\_policy.py                 \[TV1: cổng wrapper mỏng khớp POLICY\_MAP, nạp model từ src/\]  
│   ├── evaluate.py                            \[Starter Kit – giữ nguyên\]  
│   ├── run\_floor\_generator.py                 \[Starter Kit – giữ nguyên, TV2 gọi hàm sinh tòa nhà\]  
│   └── run\_scenario\_generator.py              \[Starter Kit – giữ nguyên, TV2 gọi hàm ghép kịch bản\]  
├── src/  
│   ├── policies/  
│   │   ├── v28\_base.py                        \[C: lõi ApexZeroRegretV28 trích xuất từ Kaggle làm lớp cha\]  
│   │   └── multi\_teacher\_oracle.py            \[TV2: Oracle/selector \+ V28Reactive & V28Lookahead độc lập\]  
│   ├── features/  
│   │   ├── graph\_parser.py                    \[TV1: metadata, zone\_map priors, normalization, action map\]  
│   │   └── history\_buffer.py                  \[TV1: lịch sử observation/action\]  
│   ├── models/  
│   │   ├── attention\_blocks.py                \[TV1: nếu attention cần thiết\]  
│   │   ├── policy\_net.py                      \[TV1: Student \+ continuous/discrete heads\]  
│   │   └── ensemble\_wrapper.py                \[TV1: chỉ triển khai nếu có ích\]  
│   ├── training/  
│   │   ├── collect\_multiteacher\_data.py       \[TV2: rollout/collect \+ shard \+ auto-manifest\]  
│   │   ├── train\_distill.py                   \[TV1: supervised BC/Distillation\]  
│   │   └── train\_dagger.py                    \[TV1: DAgger, nếu mở khóa\]  
│   └── utils/  
│       ├── generate\_synthetic\_envs.py         \[TV2: bọc run\_floor/scenario\_generator, audit split\]  
│       └── manifest.py                        \[TV1: hàm dùng chung ghi manifest.json, commit hash & GPU stats\]  
├── scripts/  
│   ├── run\_benchmark.py                       \[TV2: gọi evaluate.py & score\_leaderboard.py, xuất CSV\]  
│   └── plot\_results.py                        \[TV2: charts từ metrics đã lưu (dùng sau Ngày 10)\]  
├── kaggle\_notebooks/  
│   ├── ref-v28-grandmaster.ipynb               \[C: notebook V28 gốc lưu sẵn trong repo để đối chiếu\]  
│   ├── tv2\_data\_factory\_eval.ipynb            \[TV2: data/Teacher/benchmark \+ auto-push Kaggle Dataset\]  
│   ├── tv1\_training.ipynb                     \[TV1: training, checkpoint/resume\]  
│   └── final\_submission\_offline.ipynb         \[TV1 \+ cùng review: Internet OFF, SmartBuildingsInferenceServer\]  
├── artifacts/                                 \[Tracked JSON/CSV bằng chứng; không commit .npz/.pt\]  
│   ├── manifests/                             \[JSON: chứa run\_id, commit hash, GPU stats\]  
│   └── results/                               \[CSV metrics \+ leaderboard\_submissions.csv\]  
├── checkpoints/                               \[gitignored; Kaggle Dataset\]  
└── data/                                      \[gitignored; NPZ/dữ liệu lớn\]

**4.1. Phân công trách nhiệm chi tiết giữa hai thành viên**

| Ký hiệu | Owner | Phạm vi |
| :---- | :---- | :---- |
| **TV1 — Thành(26–28h GPU × 2 chu kỳ)** | Trưởng nhóm; phụ trách chính Submission | Parser/interface, Student (MLP & Attention), training, \`TransferPolicy\` wrapper, DAgger/Ensemble, đóng gói bundle kèm \`manifest.json\` và nộp bài offline (\>= 5 submissions/tuần), release. |
| **TV2 — Tấn(26–28h GPU/CPU × 2 chu kỳ)** | Owner Multi-Teacher | Trực tiếp thiết kế, cài đặt và nắm vững giải thích kỹ thuật Teacher implementations/Oracle (\`V28-Reactive\` & \`V28-Lookahead\`), data factory, data audit, benchmark qua \`score\_leaderboard.py\`, stress test, results. |
| **Cùng** | Hai người (Chung Kaggle Team) | Gộp Kaggle Team từ Ngày 1, contract, review PR (\`dev-tv2\` → \`main\`), smoke test, decision gates, submission cross-check. |

**5\. Giao diện kết nối tối thiểu (Interface Contract)**

| Module / Class | Chữ ký hàm (Signature) bắt buộc | Quy ước đầu vào / đầu ra & Chủ sở hữu |
| :---- | :---- | :---- |
| **BuildingGraphParser** | parse\_metadata(meta) \-\> GraphMetaencode\_step(obs, prev\_act) \-\> StepTensors | \[Thành \- TV1\] Khử chuẩn hóa cảm biến Kelvin thô (150–450K) và Z-score; trích xuất \`zone\_area\`, \`zone\_ua\` từ \`zone\_map\`, ánh xạ \`room\_N\` \-\> \`VAV\_N\`, đọc đúng index đan xen (\`temp\_indices\`, \`pressure\_indices\`, \`recirculation\_indices\`, \`water\_indices\`, \`zone\_action\_indices\`). |
| **StudentPolicyNet** | forward(x\_zone, x\_ahu, x\_plant, mask) \-\> (cont\_pred, disc\_logits) | \[Thành \- TV1\] Giao diện thống nhất cho cả bản MLP Baseline và Attention; trả về \`cont\_pred\` trong \`\[-1, 1\]\` và \`disc\_logits\`. |
| **MultiTeacherOracle** | \_\_init\_\_(building\_meta\_data, action\_spec)get\_action(obs) \-\> dict\[str, ndarray\] | \[Tấn \- TV2\] Đặt tại \`src/policies/multi\_teacher\_oracle.py\`, kế thừa \`v28\_base.py\` qua 2 adapter độc lập \`V28Reactive\` & \`V28Lookahead\`; không dùng reward tương lai; tự lùi về Reactive nếu sai số dự phóng 12 bước vượt ngưỡng. |
| **save\_manifest** | save\_manifest(run\_id, config, stats, out\_dir) | \[Thành \- TV1\] Tự động lấy git commit hash, đo giờ GPU/CPU (\`compute\`), kiểm tra \`assert\` không trùng validation building IDs và xuất JSON vào \`artifacts/manifests/\`. |
| **TransferPolicy** | \_\_init\_\_(building\_meta\_data, action\_spec)get\_action(obs) \-\> dict\[str, ndarray\] | \[Thành \- TV1\] Giữ nguyên tên class tại \`smart\_buildings/baselines/transfer\_policy.py\` để khớp \`POLICY\_MAP\`; cache trọng số ở cấp class để không load lại đĩa qua từng kịch bản ẩn trên \`SmartBuildingsInferenceServer\`; nạp & in xác nhận \`manifest.json\`. |

**6\. Kế hoạch thực hiện chi tiết: 10 Ngày (Chia 2 Chu Kỳ Reset GPU & Lịch Nộp Bài)**

Lịch trình 10 ngày được chia thành 2 chu kỳ cân xứng theo mốc reset quota GPU của Kaggle (sau Ngày 5), tích hợp trực tiếp lịch nộp \>= 5 submissions/chu kỳ vào từng ngày để vừa đạt chỉ tiêu giảng viên vừa thu thập số liệu Public Leaderboard.

| CHU KỲ 1 (NGÀY 1 – NGÀY 5\)  \|  QUỸ GPU TUẦN 1 (26–28H/NGƯỜI)  \|  MỤC TIÊU: 6 SUBMISSIONS (\>= 5 BÀI TUẦN 1\) Đặc điểm: Quota GPU sẽ reset mới vào cuối Ngày 5 nên TV1 có thể dùng trọn quỹ GPU Tuần 1 cho Distillation (Ngày 3–5). Các bản Teacher (Sub \#1–\#4) nộp bằng CPU để bảo toàn 100% giờ GPU. |
| :---- |

**CHẶNG 1 (NGÀY 1 – NGÀY 2\)  \|  Nền tảng Repo, Tích hợp V28 Base & Cài đặt Cả 2 Teacher Độc Lập**

| Người (Compute) | Task cụ thể / Mã GitHub Issue & Lịch Submit | Đầu ra kiểm chứng | Phụ thuộc / Bàn giao |
| :---- | :---- | :---- | :---- |
| **Thành (TV1)\[\~2h GPU \+ CPU\]** | D1-1 Gộp Kaggle Team; cấu hình repo NDTThanh-f/smart-buildings-2026-starter-kit (giữ nguyên \`README.md\` & \`smart\_buildings/\`, tạo \`REPRODUCE.md\` và \`PLAN.md\` đưa sẵn \`ref\_v28\_grandmaster.ipynb\` và \`src/policies/v28\_base.py\` vào repo, tạo nhánh \`dev-tv2\`, cập nhật \`.gitignore\`, viết \`src/utils/manifest.py\` tích hợp log GPU và khung notebook \`tv2\_data\_factory\_eval.ipynb\` \+ \`final\_submission\_offline.ipynb\`); D1-2 Viết \`BuildingGraphParser\` (khóa bẫy Kelvin/Z-score & action interleaved); D1-3 Viết \`HistoryBuffer\`.• \[Sub \#1 — Ngày 1 — CPU\]: Nộp thử \`pid\_water\` qua \`final\_submission\_offline.ipynb\` (Internet OFF) để thông luồng nộp bài. | Unit test chạy qua trên 6 tòa nhà mẫu; \`manifest.json\` ghi đúng commit hash & GPU stats; Sub \#1 hợp lệ trên Public LB (1/5 bài Tuần 1). | Bàn giao chuẩn tensor shape, HistoryBuffer, khung tự động hóa và quy trình đóng gói bundle cho Tấn cuối Ngày 1\. |
| **Tấn (TV2)\[\~6h CPU/GPU\]** | D1-4 Viết \`generate\_synthetic\_envs.py\` gọi \`run\_floor\_generator\` & \`run\_scenario\_generator\` sinh 40–45 tòa nhà tổng hợp (seed \>= 500, chỉnh \`width=(320,420), height=(180,260)\` cỡ chuẩn để mô phỏng nhanh, tách biệt hoàn toàn với 6 tòa nhà validation); D2-1 Kế thừa \`src/policies/v28\_base.py\` để cài đặt đồng thời cả 2 Teacher độc lập trong \`src/policies/multi\_teacher\_oracle.py\`: Teacher 1 (\`V28-Reactive\`: λ\_t động, rút ngắn đuôi giữ nhiệt lò hơi 72h & ngắt xả 88%, ngắt bơm dP=0 khi trống) và Teacher 2 (\`V28-Lookahead\`: vòng lặp \_free\_drift 12 bước Pre-Cooling chủ động cả giờ có người); D2-2 Chạy smoke test 288 bước (0 NaN) và bắt đầu thu thập dữ liệu đợt 1\.• \[Sub \#2 & Sub \#3 — Ngày 2 — CPU\]: Đóng gói và nộp độc lập \`V28-Reactive\` (Sub \#2) và \`V28-Lookahead\` (Sub \#3) lên Leaderboard (0h GPU). | Có 40–45 tòa nhà train sạch (Audit Overlap \= 0); cả 2 Teacher chạy ổn định, 0 NaN; đạt tổng 3/5 submissions Tuần 1 trên Public LB; push PR lên \`dev-tv2\`. | Bàn giao 2 class Teacher hoàn chỉnh trên nhánh \`dev-tv2\` tối Ngày 2\. |

| MỐC NGHIỆM THU CHẶNG 1 (Cuối Ngày 2\)  •  Hoàn thiện cả 2 Teacher độc lập; đạt 3/5 submissions Tuần 1 trên Public LB (pid\_water, V28-Reactive, V28-Lookahead) mà chưa tốn quota GPU nộp bài. |
| :---- |

**CHẶNG 2 (NGÀY 3 – NGÀY 5\)  \|  Hoàn tất \~400k bước, Benchmark 8.640 bước & Distillation (MLP vs Attention)**

| Người (Compute) | Task cụ thể / Mã GitHub Issue & Lịch Submit | Đầu ra kiểm chứng | Phụ thuộc / Bàn giao |
| :---- | :---- | :---- | :---- |
| **Thành (TV1)\[\~22h GPU Tuần 1\]** | D3-1 Cài đặt Student Baseline (MLP gọn) và SpatioTemporalPolicyNet (Attention nhỏ) \+ cập nhật \`TransferPolicy\` wrapper (cache trọng số cấp class); D4-1 Viết \`train\_distill.py\` (SmoothL1 \+ BCEWithLogits, AMP FP16, lưu best/last.pt \+ GPU manifest) và vượt cổng kiểm tra overfit 1 batch nhỏ; D5-1 Dùng trọn quỹ GPU Tuần 1 (trước khi reset cuối Ngày 5\) để huấn luyện đối chứng kỹ lưỡng MLP Baseline vs Spatio-Temporal Attention trên \~350k–400k bước qua \`tv1\_training.ipynb\`.• \[Sub \#5 & Sub \#6 — Ngày 5\]: Đóng gói bundle kèm \`manifest.json\` và nộp lần lượt \`Student MLP\` (Sub \#5) và \`Student Attention\` (Sub \#6) lên Leaderboard. | Pass cổng overfit batch nhỏ; cả 2 kiến trúc hội tụ ổn định; hoàn thành 6 submissions trong Ngày 1–5 (vượt chỉ tiêu \>= 5 bài Tuần 1). | Đẩy checkpoint \`student\_mlp\_best.pt\`, \`student\_attn\_best.pt\` và \`manifest.json\` lên Kaggle Dataset chiều Ngày 5\. |
| **Tấn (TV2)\[\~18h CPU/GPU\]** | D3-2 Hoàn tất thu thập đủ \~350k–400k bước mẫu từ cặp Multi-Teacher qua \`collect\_multiteacher\_data.py\` và auto-push lên Kaggle Private Dataset \`sb2026-multiteacher-v1\`; D4-2 Chạy \`run\_benchmark.py\` (gọi \`evaluate.py\` \+ \`score\_leaderboard.py\` đối chiếu \`baseline\_returns.json\`) đủ 8.640 bước × 30 kịch bản validation cho V28 gốc, \`V28-Reactive\`, \`V28-Lookahead\` và \`MultiTeacherOracle\`; D5-2 Chấm điểm 30 kịch bản (8.640 bước) cho 2 bản Student của Thành.• \[Sub \#4 — Ngày 3 — CPU\]: Nộp \`MultiTeacherOracle\` lên Leaderboard (4/5 bài Tuần 1). | Dataset đầy đủ \~350k–400k bước; bảng CSV chuẩn 8.640 bước chứng minh đóng góp thuật toán của Dual-V28 so với V28 gốc (LB 0.01002). | Bàn giao dataset cho Thành ngày 3 và bảng điểm so sánh MLP vs Attention tối Ngày 5 để mở khóa Cổng 1 (DAgger). |

| MỐC NGHIỆM THU CHU KỲ 1 (Cuối Ngày 5 — TRƯỚC RESET GPU)  •  Đạt 6/5 submissions Tuần 1; có trọn bộ số liệu đối chứng 8.640 bước & Public LB cho V28 gốc, Multi-Teacher và Student BC (MLP vs Attention). |
| :---- |

| CHU KỲ 2 (NGÀY 6 – NGÀY 10\)  \|  QUỸ GPU TUẦN 2 MỚI RESET (26–28H/NGƯỜI)  \|  MỤC TIÊU: 5 SUBMISSIONS TUẦN 2 Đặc điểm: Sáng Ngày 6 quota GPU được cấp mới hoàn toàn 26–28h/người để dồn lực chạy 3–4 vòng DAgger, thử nghiệm Ensemble và tối ưu bản nộp cuối cùng. |
| :---- |

**CHẶNG 3 (NGÀY 6 – NGÀY 8\)  \|  DAgger Pilot → Mở rộng 3–4 Rounds & Ensemble Có Điều Kiện**

| Người (Compute) | Task cụ thể / Mã GitHub Issue & Lịch Submit | Đầu ra kiểm chứng | Phụ thuộc / Bàn giao |
| :---- | :---- | :---- | :---- |
| **Thành (TV1)\[\~20h GPU Tuần 2\]** | D6-1 Mở khóa Cổng 1 (khi BC rollout không crash): chạy DAgger pilot (round 1, beta=0.7), sau đó mở rộng tiếp tối đa 3–4 rounds (beta giảm 0.4 → 0.15 → 0.0) bằng quỹ GPU Tuần 2 mới reset; D7-1 & D8-1 Mở khóa Cổng 2: train 2 model candidates khác seed/cấu hình sau DAgger để thử nghiệm Ensemble (chỉ thêm model thứ 3 nếu có lợi về score/runtime/size).• \[Sub \#7 (Ngày 6), Sub \#8 (Ngày 7), Sub \#9 (Ngày 8)\]: Nộp lần lượt DAgger Pilot r1, DAgger r2/r3 và Single Best Student sau DAgger r4 (mốc fallback chính thức). | Xuất ra \`dagger\_r1..r4.pt\` kèm \`manifest.json\`; luôn giữ lại Single Best Student làm fallback; đạt 3/5 submissions Tuần 2\. | Cập nhật checkpoint & manifest sau mỗi vòng lên Kaggle Dataset để Tấn chấm điểm song song. |
| **Tấn (TV2)\[\~14h GPU/CPU\]** | D6-2 & D7-2 Chạy \`run\_benchmark.py\` (8.640 bước × 30 kịch bản) cho DAgger pilot và từng vòng mở rộng; D8-2 Chạy đối chứng Single Best Student vs Ensemble (2–3 models) trên 30 kịch bản và lưu rollout traces mẫu (48h \= 576 bước) của các kịch bản nóng/lạnh tiêu biểu. | Bảng CSV điểm từng vòng DAgger, so sánh Single vs Ensemble (mean/median/worst) và file trace mẫu. | Hỗ trợ chạy train 1 candidate Ensemble trên tài khoản Kaggle của Tấn (dùng quỹ GPU Tuần 2 của TV2). |

| MỐC NGHIỆM THU CHẶNG 3 (Cuối Ngày 8\)  •  Hoàn tất DAgger và thử nghiệm Ensemble; chốt candidate nộp bài tốt nhất kèm Single Best Model làm fallback (đạt 9 submissions tích lũy). |
| :---- |

**CHẶNG 4 (NGÀY 9 – NGÀY 10\)  \|  Đóng gói Kaggle Offline Gắn Manifest, Nộp Chốt & Khóa Sổ Artifacts**

| Người (Compute) | Task cụ thể / Mã GitHub Issue & Lịch Submit | Đầu ra kiểm chứng | Phụ thuộc / Bàn giao |
| :---- | :---- | :---- | :---- |
| **Thành (TV1)\[\~4h GPU/CPU\]** | D9-1 Tối ưu tốc độ suy luận trong \`TransferPolicy\` (\`torch.inference\_mode\`, vector hóa parser) và đo \`runtime\_profile.json\` trên CPU Kaggle; D9-2 Đóng gói snapshot mã nguồn (\`src/\`, \`configs/\`, \`transfer\_policy.py\`) \+ checkpoint tốt nhất \+ \`manifest.json\` thành Kaggle Private Dataset (không chứa thư mục \`smart\_buildings/\` gây trùng namespace); D10-1 Chạy kiểm thử toàn diện trên \`final\_submission\_offline.ipynb\` (Internet OFF), xác nhận 0 NaN.• \[Sub \#10 (Ngày 9\) & Sub \#11 (Ngày 10)\]: Nộp bản Ensemble (nếu thắng) ở Ngày 9 và bản tối ưu chốt cuối cùng ở Ngày 10 (hoàn thành 5/5 submissions Tuần 2 — tổng 11 submissions). | Submission hợp lệ trên Kaggle Leaderboard; 0 NaN; thời gian chạy nằm gọn trong giới hạn server; hoàn thành 100% chỉ tiêu 5 submissions/tuần. | Cập nhật đầy đủ \`leaderboard\_submissions.csv\` và thông số runtime vào \`artifacts/\`. |
| **Tấn (TV2)\[\~2h CPU\]** | D9-3 Tổng hợp toàn bộ file CSV kết quả các thí nghiệm từ Ngày 1 đến Ngày 9 vào \`artifacts/results/\`, đối chiếu khớp 100% \`run\_id\` giữa \`leaderboard\_submissions.csv\` và \`artifacts/manifests/\`; D10-2 Cập nhật \`REPRODUCE.md\` trên GitHub (giữ nguyên \`README.md\` gốc của ban tổ chức) với hướng dẫn tái lập từng thí nghiệm và cùng Thành kiểm tra chéo trước khi kết thúc sprint. | Thư mục \`artifacts/\` đầy đủ 100% số liệu, manifests, GPU logs, traces và bảng đối chứng sẵn sàng cho giai đoạn viết báo cáo. | Hoàn tất sprint 10 ngày; chuyển sang giai đoạn viết báo cáo riêng. |

| MỐC NGHIỆM THU CUỐI CÙNG (Cuối Ngày 10\)  •  Hoàn thành 11 submissions (\>= 5 bài/tuần cho cả 2 chu kỳ); khóa sổ trọn vẹn bộ artifacts/manifests & results có thể tái lập 100%. |
| :---- |

**7\. Quy trình Kaggle Notebook, Private Dataset & Cách Nộp Bài Offline**

Tuân thủ nghiêm ngặt quy trình vận hành chuẩn dưới đây trên môi trường Kaggle để bảo toàn tiến độ huấn luyện, theo dõi sát quota GPU theo từng chu kỳ 5 ngày và truy vết chính xác mọi bản nộp bài qua \`manifest.json\`.

**7.1. Chuẩn bị Notebook & Quản lý Quota GPU 2 Chu Kỳ**

* Mở Kaggle, đăng nhập, gộp chung 2 tài khoản thành một Kaggle Team ngay Ngày 1 để mọi lần nộp của Thành hay Tấn đều tính chung vào chỉ tiêu 5 submissions/tuần.  
* Chọn Accelerator đúng mục đích: Chỉ bật GPU khi huấn luyện Student (\`tv1\_training.ipynb\`) hoặc thu thập dữ liệu quy mô lớn nếu cần; khi chạy \`final\_submission\_offline.ipynb\` để nộp các bản Teacher (\`Sub \#1\` đến \`Sub \#4\`), bắt buộc để Accelerator \= None (CPU) để tốn 0 giờ GPU.  
* Clone mã nguồn từ Public Repo: Vì \`https\://github.com/NDTThanh-f/smart-buildings-2026-starter-kit\` là Public Repo (đã chứa sẵn \`src/policies/v28\_base.py\` và \`ref\_v28\_grandmaster.ipynb\`), ở các phiên có mạng (Internet ON) hai bạn chạy trực tiếp \`git clone https\://github.com/NDTThanh-f/smart-buildings-2026-starter-kit.git\` mà không cần cấu hình PAT/Secrets. Tuyệt đối không ghi file \`kaggle.json\` hay token cá nhân vào code, notebook output hoặc đẩy lên GitHub.  
* Chạy kiểm tra nhanh trước khi chạy dài: Luôn chạy một cell kiểm tra imports (\`import smart\_buildings\` và \`torch\` có sẵn trong Docker cuộc thi theo \`pyproject.toml\`, không \`pip install\` đè), kiểm tra GPU/CPU và chạy smoke test (288 bước) trước khi chạy job dài hoặc bấm Submit.

**7.2. Quy trình Đóng gói & Nộp Bài Offline Gắn Với \`manifest.json\` (Internet OFF)**

Vì notebook nộp bài chính thức trên Kaggle bắt buộc tắt Internet (\`Internet OFF\`), lệnh \`git clone\` sẽ bị chặn. Mỗi lần nộp bài (từ \`Sub \#1\` đến \`Sub \#11\`), người nộp thực hiện đúng 4 bước chuẩn hóa sau (tránh tạo thư mục \`smart\_buildings/\` trong bundle để không xung đột namespace với package hệ thống):

* **Bước 1 — Gom Bundle Sạch & Căn cước \`manifest.json\`:** Tạo thư mục đóng gói sạch \`/kaggle/working/submission\_bundle/\` gồm: thư mục \`src/\`, \`configs/\`, file \`transfer\_policy.py\` (nằm ở gốc bundle, không bọc trong \`smart\_buildings/\`), file trọng số tốt nhất (\`best.pt\`, nếu nộp Student), và \*\*bắt buộc copy kèm file \`artifacts/manifests/\<run\_id\>.json\`\*\* của đúng lần chạy tạo ra model/policy đó.  
* **Bước 2 — Publish Private Dataset Version:** Đẩy thư mục trên lên Kaggle Private Dataset dùng chung của nhóm (ví dụ \`sb2026-submission-bundle\`) với version tag rõ ràng khớp \`run\_id\` (ví dụ: \`v2-teacher-reactive\`, \`v5-student-attn\`).  
* **Bước 3 — Chạy \`final\_submission\_offline.ipynb\` (Internet OFF) & Xác minh Manifest:** Mở \`kaggle\_notebooks/final\_submission\_offline.ipynb\`, gắn Private Dataset vừa tạo vào \`/kaggle/input/\`, bật chế độ \*\*Internet OFF\*\*, thêm đường dẫn bundle bằng \`sys.path.insert(0, ...)\`. Kế thừa \`class SubmissionPolicy(TransferPolicy, smart\_buildings\_inference\_server.Policy): pass\` và gọi \`SmartBuildingsInferenceServer(SubmissionPolicy).run(competition\_data\_folder=str(DATA\_ROOT))\`. Khi khởi tạo, \`TransferPolicy\` đọc và in ra \`run\_id\`, \`git\_commit\_hash\` và \`teacher\_version\` từ \`manifest.json\` để xác nhận nạp đúng phiên bản.  
* **Bước 4 — Ghi sổ \`leaderboard\_submissions.csv\`:** Sau khi Kaggle chấm xong điểm Public Leaderboard, cập nhật ngay 1 dòng vào \`artifacts/results/leaderboard\_submissions.csv\` (\`sub\_id, date, cycle, run\_id, bundle\_version, model\_name, accelerator, val\_score\_30, public\_lb\_score\`) và commit lên GitHub.

**7.3. Chạy Job dài và Cơ chế Resume**

* Mọi script huấn luyện/thu thập dữ liệu nhận tham số cấu hình rõ ràng qua CLI hoặc file YAML (\`run\_id\`, \`seed\`, \`epochs/steps\`, \`dataset\_path\`, \`output\_dir\`, \`resume\_from\`).  
* Tự động lưu checkpoint định kỳ (sau mỗi 2 epoch hoặc sau mỗi vòng DAgger) gồm đầy đủ: \`model\_state\_dict\`, \`optimizer\_state\_dict\`, \`scheduler\_state\_dict\`, \`epoch/step\`, \`RNG state\`, \`config\` và metrics hiện tại. Luôn duy trì song song \`best.pt\` và \`last.pt\` (copy từ \`/kaggle/input/\` sang \`/kaggle/working/\` trước khi resume).  
* Xác minh sau Resume: Sau khi load \`last.pt\`, chạy thử 1 batch và 1 bước validation ngắn để đảm bảo loss/metrics khớp với trạng thái trước khi ngắt, đồng thời ghi rõ \`resume\_from\` vào \`manifest.json\` của phiên mới.

**7.4. Checklist bắt buộc cho mỗi Run & Submission**

| CHECKLIST KIỂM SOÁT CHẤT LƯỢNG MỖI RUN & SUBMISSION \[  \] run\_id / task / owner (Thành hoặc Tấn) / git commit hash \[  \] Chu kỳ GPU (Chu kỳ 1: Ngày 1–5 hay Chu kỳ 2: Ngày 6–10) \+ accelerator \+ giờ GPU đã ghi vào manifest.json \[  \] Dataset IDs và versions đầu vào / train split seeds \>= 500 (xác nhận Audit Overlap \= 0\) \[  \] Config/model version / Teacher version (V28-Reactive / V28-Lookahead / Multi-Teacher) \[  \] Checkpoint best.pt \+ last.pt \+ kiểm tra tính toàn vẹn / load test thành công \[  \] Training loss / validation metrics / file score CSV (đủ 8.640 bước qua score\_leaderboard.py) lưu trong artifacts/results/ \[  \] Runtime (ms/step), warnings, số lượng NaN (= 0), chi tiết kịch bản lỗi (nếu có) \[  \] Nếu có nộp bài: Đã kèm manifest.json trong bundle (không trùng namespace smart\_buildings/), Internet OFF, cập nhật leaderboard\_submissions.csv |
| :---- |

