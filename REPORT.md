# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202604045  
Link fork GitHub: https://github.com/ngxuanviet/K5-L2-DAY18-NguyenXuanViet-2A202604045-DomainGapAugmentation  
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU T4

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 107 | 35 | 130 | 7 | 5 | 6 |
| real_train (30 ảnh) | 139 | 16 | 142 | 4 | 9 | 31 |

Lỗi thường gặp nhất của nhãn gán sẵn là coi phần nắp capo của chính xe gắn camera, ở mép dưới ảnh, là `car`. Ví dụ ở `r019`, `r030` và `r045` tôi xóa một box như vậy, ở `r047` và `r064` xóa hai box. Lỗi thứ hai là bỏ sót vật nhỏ ở xa: `r058` được thêm các box `person` bên đường, `r034` và `r059` mỗi ảnh được thêm một box `car`. Ngoài ra, ở `r024` tôi kéo hai box `person` lên cho bao đủ phần đầu đã được làm mờ.

Trường hợp khó quyết định là nhóm người ở xa bên phải `r058`: mỗi người chỉ rộng khoảng 10–15 pixel và đứng chồng lên nhau, nên khó tách từng box và khó đặt mép box sát phần nhìn thấy.

Ở lượt train đầu, nhãn vẫn còn sót box nắp capo (2 ở tập test, 9 ở tập train). Sau khi phát hiện, tôi xóa hết rồi train lại toàn bộ 7 lượt. Mọi số liệu trong báo cáo là của bộ nhãn đã sửa.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 57.7 | 59.1 | 56.2 | 92.2 |
| synth_only | 30.1 | 38.8 | 21.4 | 95.5 |

`synth_only` đạt AP50 95.5 trên ảnh mô phỏng nhưng chỉ 30.1 trên ảnh thật: model học tốt miền mô phỏng mà chuyển kém sang ảnh thật. Ở ngưỡng tin cậy 0.25, recall trên ảnh thật chỉ 23.9 trong khi precision là 81.0, nên lỗi chủ yếu là bỏ sót.

Ảnh `r028` (bãi đỗ xe, trời tối, xem `results/synth_only_misses.jpg`) bị bỏ sót cả 17/17 vật, gồm 13 `car` và 4 `person`, kể cả chiếc bán tải trắng rất lớn bên phải. `r020` bị bỏ sót 10/13 vật, đều là `car`. Với vật thấp hơn 30 pixel, `synth_only` chỉ tìm được 15/89, so với 37/89 của `real_only`.

Một khác biệt giữa hai miền là mật độ vật thể. Ảnh mô phỏng trung bình chỉ có khoảng 0.6 `car` và 1.0 `person`, trong `thu3_batch.jpg` các vật thường đứng riêng giữa đường trống. Ảnh thật như `r028` có hàng xe đỗ sát nhau, nhỏ và che nhau. Đây là giả thuyết giải thích gap, chưa được kiểm chứng riêng.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt dùng 400 bước, imgsz 480, freeze 10, seed 0. Ảnh mô phỏng được lấy theo seed, không lọc theo ngày/đêm, mưa, sương và không loại ảnh nào.

**thu1: thêm 200 ảnh mô phỏng**

- Giả thuyết: thêm ảnh mô phỏng vào 30 ảnh thật sẽ làm AP50 trên ảnh thật tăng.
- Thay đổi so với `real_only`: `synth.count` từ 0 lên 200.
- Kết quả: AP50 thật từ 57.7 lên 62.0 (+4.3); `car` từ 59.1 lên 68.2, `person` từ 56.2 xuống 55.7. Recall `person` giảm từ 48.6 xuống 31.4, precision `person` tăng từ 70.8 lên 100.
- Quyết định: thử giảm còn 100 ảnh, và dùng `thu1` làm nền cho các lượt augmentation.

**thu2: giảm còn 100 ảnh mô phỏng**

- Giả thuyết: ít ảnh mô phỏng hơn thì ảnh thật chiếm tỉ trọng lớn hơn, có thể giúp `person`.
- Thay đổi so với `thu1`: `synth.count` từ 200 xuống 100.
- Kết quả: AP50 63.1 (+1.1 so với `thu1`); `person` 60.8 (+5.1), recall `person` 42.9; `car` 65.5 (-2.7).
- Quyết định: chênh lệch chung nhỏ, chưa kết luận được 100 hay 200 tốt hơn. Giữ nền 200 để các lượt sau cùng so với `thu1`.

**thu3: augmentation đơn giản, lật ngang**

- Giả thuyết: lật ngang làm đa dạng hướng xe và người.
- Thay đổi so với `thu1`: `augment.fliplr` = 0.5.
- Kết quả: AP50 61.0 (-1.0); `car` 67.7, `person` 54.3; precision chung giảm từ 86.7 xuống 77.2.
- Soát `thu3_batch.jpg`: ảnh được lật (chữ CARLA trên xe buýt ở `train-s-04-0006` bị ngược), box lật theo đúng vị trí vật.
- Quyết định: không thấy lợi ích, không giữ lật ngang.

**thu4: augmentation nâng cao, mosaic**

- Giả thuyết: ghép ảnh cho model gặp nhiều vật và bối cảnh hơn trong một lần nhìn.
- Thay đổi so với `thu1`: `augment.mosaic` = 1.0.
- Kết quả: AP50 65.4 (+3.4); `car` 68.6, `person` 62.2 (+6.5), cao nhất trong các lượt.
- Soát `thu4_batch.jpg`: vật ở giữa ô vẫn rõ và box khớp, nhưng có box chỉ còn một mẩu ở mép ghép (ví dụ phía dưới ô `train-s-01-0030`), gần như không nhận ra được vật.
- Quyết định: giữ mosaic làm ứng viên.

**thu5: dán thêm người vào bản sao ảnh thật**

- Giả thuyết: có thêm mẫu `person` sẽ kéo lại recall `person`.
- Thay đổi so với `thu1`: `offline.copies` = 1, `apply_to` = real, `paste_person` = 2 (thêm 30 ảnh).
- Kết quả: AP50 63.3 (+1.3); recall `person` từ 31.4 lên 54.3; AP50 `person` 59.6; recall chung 58.5, cao nhất.
- Soát `thu5_augmented.jpg`: người được dán còn nhận ra rõ nhưng màu và ánh sáng khác nền, trông như dán vào. Số người dán là ngẫu nhiên nên có ảnh không được thêm ai.
- Giới hạn: lượt này đổi hai thứ cùng lúc (thêm một bản sao 30 ảnh thật và dán người), nên không tách được phần cải thiện do đâu.
- Quyết định: đáng thử tiếp nếu ưu tiên recall `person`; lượt tiếp theo nên có bản sao không dán người để đối chứng.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 57.7 | 59.1 | 56.2 | 52.8 | 71.4 | 92.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.1 | 38.8 | 21.4 | 23.9 | 81.0 | 95.5 |
| thu4 | 30+200+0 | 400 | 480 | 10 | 65.4 | 68.6 | 62.2 | 50.0 | 84.5 | 98.1 |
| thu5 | 30+200+30 | 400 | 480 | 10 | 63.3 | 67.1 | 59.6 | 58.5 | 85.6 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 63.1 | 65.5 | 60.8 | 52.8 | 84.3 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 62.0 | 68.2 | 55.7 | 50.7 | 86.7 | 99.7 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 61.0 | 67.7 | 54.3 | 50.0 | 77.2 | 99.8 |

**Cấu hình chọn: `thu4`** (30 ảnh thật, 200 ảnh mô phỏng, mosaic 1.0), vì có AP50 cao nhất trên 24 ảnh thật: 65.4, hơn `real_only` 7.7 điểm. `car` tăng 9.5 điểm, `person` tăng 6.0 điểm.

Điểm yếu của lựa chọn này: ở ngưỡng 0.25, recall chung của `thu4` (50.0) thấp hơn `real_only` (52.8), riêng `person` giảm từ 48.6 xuống 37.1. Precision tăng từ 71.4 lên 84.5. Nếu bài toán cần ít bỏ sót người thì `thu5` phù hợp hơn dù AP50 thấp hơn 2.1 điểm. `r028` vẫn khó: `thu4` bỏ sót 15/17 vật, chủ yếu là vật nhỏ, tối và che nhau (xem `thu4_misses.jpg`).

Giới hạn của bằng chứng: cấu hình được chọn trên chính 24 ảnh dùng để đo, nên 65.4 có thể cao hơn kết quả trên ảnh mới. Tập này chỉ có 35 `person`, mỗi người đổi recall khoảng 2.9 điểm. Năm lượt trộn chỉ chênh nhau từ 61.0 đến 65.4 và mỗi lượt chỉ chạy một seed, nên thứ hạng giữa chúng chưa chắc chắn. Việc cần làm tiếp là chạy thêm seed cho `real_only`, `thu4`, `thu5` và đo trên một tập ảnh thật riêng.
