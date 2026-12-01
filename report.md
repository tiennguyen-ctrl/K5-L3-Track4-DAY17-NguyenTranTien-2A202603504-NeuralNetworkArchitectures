# Báo cáo Day 17 · Viết và kiểm thử MLP, CNN

Mọi số liệu lấy từ `results.csv` (55.000 ảnh train, 2 epoch, CPU). Accuracy tính theo %.

## 1. MLP và CNN: tham số, val_acc, vai trò của kernel dùng chung

| Model | Params | val_acc (3 seed) | test_acc |
|---|---|---|---|
| MLP thô (`raw_mlp`) | 50.890 | 95,23 ± 0,41 | 95,83 |
| CNN gốc (`w8-flatten`) | 9.098 | 98,09 ± 0,12 | 98,47 |

CNN có ít tham số hơn khoảng 5,6 lần nhưng chính xác hơn khoảng 2,9 điểm. MLP duỗi ảnh thành 784 số và mỗi pixel có trọng số riêng, nên cùng một nét (cạnh, góc) ở hai vị trí khác nhau phải được học hai lần. CNN dùng **cùng một kernel 3×3** cho mọi ô của ảnh (weight sharing): một bộ lọc học một lần rồi áp dụng ở khắp nơi. Nhờ vậy CNN cần ít tham số hơn và học đặc trưng cục bộ hiệu quả hơn.

## 2. Xáo pixel (seed 0, một hoán vị cố định cho train/val/test)

| Model | val_acc ảnh gốc | val_acc ảnh xáo | Thay đổi |
|---|---|---|---|
| MLP | 94,82 | 95,28 | +0,46 |
| CNN | 98,18 | 94,56 | −3,62 |

MLP gần như không đổi, vì nó coi 784 pixel là các đầu vào độc lập và không dùng quan hệ láng giềng. Mức +0,46 nằm trong độ lệch chuẩn giữa các seed (0,41), nên chỉ kết luận là MLP không bị ảnh hưởng. CNN giảm rõ vì nó dựa trên giả định các pixel kề nhau cùng tạo nên một đặc trưng. Xáo pixel phá vỡ cấu trúc đó, nên kernel 3×3 mất lợi thế. Vị trí tương đối giữa các pixel là nguồn thông tin mà CNN khai thác còn MLP thì không. (Chỉ có một seed cho phần này.)

## 3. Các thay đổi ở seed 0 (so với CNN gốc cùng seed)

Ngưỡng chọn: `val_acc` ≥ 98,18 − 0,5 = **97,68**.

| Cấu hình | val_acc | val_shift4 | params | p95_ms | train_s | Đạt ngưỡng |
|---|---|---|---|---|---|---|
| CNN gốc | 98,18 | 61,40 | 9.098 | 2,109 | 77,3 | mốc |
| CNN `--augment 2` | 97,88 | **91,52** | 9.098 | 1,630 | 34,7 | có |
| CNN `--bn` | 98,16 | 64,16 | 9.146 | 2,937 | 94,6 | có |
| LSTM (kiến trúc khác) | 96,98 | 49,82 | 24.714 | 1,454 | 43,4 | không |

- **augmentation** là thay đổi hiệu quả nhất: `val_shift4` tăng khoảng 30 điểm, `val_acc` chỉ giảm 0,30 điểm.
- **BatchNorm** gần như không cải thiện khả năng chịu dịch (61,4 → 64,2) và làm suy luận chậm hơn.
- **LSTM** đọc từng hàng 28 pixel theo thứ tự. Nó có số tham số gấp khoảng 2,7 lần CNN nhưng kém hơn ở cả `val_acc` (không đạt ngưỡng) lẫn `val_shift4` (49,8). Với ảnh, cấu trúc không gian 2D của CNN phù hợp hơn cách đọc tuần tự theo hàng. Đổi lại LSTM không cần viết convolution và có p95 thấp hơn CNN gốc ở lượt này.
- Lưu ý: `train_s` và `p95_ms` dao động mạnh giữa các lượt do tải máy (CNN gốc có `train_s` 77,3 / 89,5 / 20,9 ở ba seed), nên chỉ dùng làm tham khảo. `params` là số đo ổn định.

## 4. Cấu hình chọn, số đo qua ba seed và rủi ro

**Chọn: CNN `w8-flatten` với `--augment 2`** (`w8-flatten-aug2`, 9.098 tham số). Lý do: trong các cấu hình đạt ngưỡng `val_acc` ở seed 0, nó có `val_shift4` cao nhất (91,52 so với 64,16 của BN). Việc chọn chỉ dùng số đo val, không dùng `test_acc`.

| Ba seed (0, 1, 2) | CNN gốc | CNN + augment 2 |
|---|---|---|
| val_acc | 98,09 ± 0,12 | 97,91 ± 0,10 |
| val_shift4 | 60,33 ± 1,40 | 90,40 ± 1,21 |
| test_acc | 98,47 | 98,45 |
| shift4_acc (test) | 62,82 | 91,45 |

Chênh lệch `val_shift4` (khoảng 30 điểm) lớn hơn nhiều độ lệch chuẩn (khoảng 1,3), nên là cải thiện thật. Đánh đổi: `val_acc` giảm 0,18 điểm, nằm trong mức cho phép, còn `test_acc` gần như giữ nguyên (98,47 → 98,45). Số tham số và chi phí suy luận không đổi, chỉ thêm chi phí khi train.

**Rủi ro còn lại:** augmentation chỉ dạy model chịu dịch trong khoảng ±2 pixel, còn `val_shift4` chỉ đo dịch phải 4 pixel. Dữ liệu thực tế có thể bị xoay, đổi tỉ lệ, đổi nét hoặc dịch lớn hơn mà model chưa từng thấy, và khi đó độ chính xác có thể giảm mạnh. Ngoài ra mọi kết quả chỉ ở 2 epoch, MNIST, và 3 seed, nên cần kiểm tra thêm trước khi dùng thực tế.

## Bonus · Diffusion (Bước 4)

Đã hoàn thành TODO-A (`attention`), D1 (`q_sample`), D2 (`diffusion_loss`); `tests/test_extra.py` qua 3 test attention và 2 test diffusion (2 test Mamba chưa làm). Huấn luyện U-Net tí hon (349.633 tham số, T=200, 3 epoch, CPU, 55.000 ảnh) mất 622,4 giây; loss giảm từ 0,132 xuống 0,036. Sinh 64 ảnh bằng DDIM (eta=1), số đo trong `diffusion.csv`, ảnh trong `samples_200.png`, `samples_20.png`, `samples_5.png`:

| Số lần gọi mạng | Thời gian sinh 64 ảnh (s) | ms mỗi lần gọi |
|---|---|---|
| 200 | 12,66 | 63,3 |
| 20 | 1,17 | 58,7 |
| 5 | 0,44 | 87,8 |

Thời gian sinh tỉ lệ với số lần gọi mạng: 20 bước nhanh hơn 200 bước khoảng 11 lần, 5 bước nhanh hơn khoảng 29 lần (chi phí mỗi lần gọi gần như không đổi; con số 87,8 ms ở 5 bước nhiều khả năng do nhiễu đo vì tổng thời gian rất ngắn). Về chất lượng, ảnh ở 200 và 20 bước có nét liền mạch và gần giống nhau, còn ở 5 bước nét bị nhòe, đứt và nhiều nhiễu hạt. Với mô hình này, 20 bước là điểm cân bằng tốt giữa tốc độ và chất lượng. Mô hình chỉ train 3 epoch nên nhiều ảnh vẫn chưa thành chữ số rõ ràng, và đánh giá chất lượng ở đây chỉ bằng quan sát bằng mắt trên một lần chạy (seed 0).
