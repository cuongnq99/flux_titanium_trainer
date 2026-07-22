# Despoints FLUX.1-dev Product LoRA Trainer

Bộ script dùng chung cho nhiều mã gọng titanium. Mỗi SKU chỉ cần sao chép `configs/product.example.env` thành một file riêng, ví dụ `configs/dp60.env`, rồi đổi PRODUCT_CODE, TRIGGER và đường dẫn dataset/output.

## 1. Cài trên RunPod
```bash
cd /workspace
unzip despoints_flux_titanium_trainer.zip
cd despoints_flux_titanium_trainer
./setup_runpod.sh
source /workspace/.venv-despoints-flux/bin/activate
hf auth login
```

### Giữ lịch sử chat Codex khi pod reset
RunPod thường mất dữ liệu trong `/root` khi tạo lại pod. Để giữ chat, attachment và trạng thái Codex, chuyển `/root/.codex` sang ổ persistent `/workspace` rồi symlink lại:

```bash
mkdir -p /workspace/codex_home
rsync -a /root/.codex/ /workspace/codex_home/

mv /root/.codex /root/.codex.local.backup
ln -s /workspace/codex_home /root/.codex
```

Ở lần mở pod sau, chạy trước khi mở Codex:

```bash
if [ -d /root/.codex ] && [ ! -L /root/.codex ]; then
  mv /root/.codex /root/.codex.boot.backup.$(date +%s)
fi

ln -s /workspace/codex_home /root/.codex
```

Các file chat nằm chủ yếu trong `/root/.codex/sessions`, còn file paste/log nằm trong `/root/.codex/attachments`. Nếu ổ mạng dùng chung, không nên lưu toàn bộ `/root/.codex` vì có thể chứa `auth.json`.

## 2. Tạo config cho SKU
```bash
cp configs/product.example.env configs/dp60.env
nano configs/dp60.env
```
Trigger đề xuất: `despoints_dp60`, `despoints_dp61`, ...; luôn dùng chữ thường, không khoảng trắng.

### Các đường dẫn quan trọng
Trong mỗi file config, ba biến này quyết định toàn bộ luồng dữ liệu:

```bash
DATASET_SOURCE="/workspace/datasets/DP60_V2"
PREPARED_DATASET="/workspace/prepared/despoints_dp60"
OUTPUT_DIR="/workspace/output/despoints_dp60_flux_lora_rtx5090"
```

- `DATASET_SOURCE`: thư mục ảnh gốc của sản phẩm. Đây là dữ liệu thô do mình upload/copy vào pod hoặc ổ mạng.
- `PREPARED_DATASET`: thư mục dataset đã được chuẩn hóa để trainer đọc được. Script prepare sẽ tạo `metadata.jsonl`, `dataset_report.json` và ảnh đã qua kiểm tra/copy.
- `OUTPUT_DIR`: thư mục lưu checkpoint, log TensorBoard và file LoRA sau khi train.

Luồng xử lý:

```text
DATASET_SOURCE
  -> prepare_from_config.sh
PREPARED_DATASET
  -> train_flux_product_lora.sh
OUTPUT_DIR
```

Nên đặt cả `DATASET_SOURCE`, `PREPARED_DATASET`, `OUTPUT_DIR`, `/workspace/models`, `/workspace/cache` và `/workspace/.venv-despoints-flux` trên ổ persistent/network volume. Nếu pod bị xóa mà các thư mục này nằm trên disk tạm, lần sau sẽ phải copy model, tạo venv và prepare dataset lại từ đầu.

## 3. Chuẩn bị dataset
```bash
./prepare_from_config.sh configs/dp60.env
```
Script tự bỏ `reject`, kiểm tra caption, ảnh hỏng, file trùng, tỷ lệ synthetic và số ảnh từng góc.

## 4. Train
```bash
./train_flux_product_lora.sh configs/dp60.env
```

Khuyến nghị chạy qua `tmux` để không bị ngắt nếu đóng terminal:

```bash
./train_flux_tmux.sh configs/dp60.env dp60
```

Xem tiến trình:

```bash
tmux attach -t dp60
```

Thoát khỏi màn hình tmux nhưng vẫn giữ train chạy:

```text
Ctrl+B, rồi D
```

Resume:
```bash
RESUME_FROM_CHECKPOINT=latest ./train_flux_product_lora.sh configs/dp60.env
```
Theo dõi:
```bash
tensorboard --logdir /workspace/output --bind_all
```

## 5. Test
```bash
python test_product_lora.py \
  --lora /workspace/output/despoints_dp60_flux_lora \
  --trigger despoints_dp60 \
  --output /workspace/output/despoints_dp60_tests
```

Test và so sánh nhiều checkpoint:

```bash
./test_lora_checkpoints.py --config configs/dp60.env
```

Mặc định script sẽ test `checkpoint-500`, `checkpoint-600`, `checkpoint-700`, `checkpoint-800` và LoRA final. Kết quả nằm trong:

```text
/workspace/despoints_flux_titanium_trainer/reviews/dp60_checkpoint_review
```

Trong đó mỗi checkpoint có ảnh riêng, đồng thời có các file `compare_*.jpg` để xem cùng một prompt qua nhiều checkpoint.

Nếu ảnh `wearing` hoặc `identity_stress` ra sai form kính, kiểm tra lại `PRODUCT_IDENTITY` và caption train trước khi kết luận checkpoint hỏng. Các prompt có người đeo/ngữ cảnh đời thường dễ làm FLUX quay về kính chung nếu caption chỉ mô tả `titanium eyeglasses` quá ngắn.

Test tất cả checkpoint:

```bash
./test_lora_checkpoints.py --config configs/dp60.env --checkpoints all
```

Test một nhóm checkpoint cụ thể:

```bash
./test_lora_checkpoints.py --config configs/dp60.env --checkpoints checkpoint-600 checkpoint-700 final
```

## Profile RTX PRO 4500 32 GB
- 1024 px, bf16
- rank 32
- batch 1, gradient accumulation 4
- transformer LoRA only; không train text encoder
- 8-bit AdamW, cache latents, gradient checkpointing, TF32
- số optimizer step tự tính theo image exposures, mặc định 650–1100

Đối với dataset khoảng 85–90 ảnh, cấu hình mặc định thường ra khoảng 765–810 optimizer steps, tương đương khoảng 36 lượt nhìn/ảnh khi effective batch = 4. So sánh checkpoint 500, 600, 700, 800; không mặc định checkpoint cuối là tốt nhất.

## Profile RTX 5090 32 GB
Script hiện dùng QLoRA NF4 4-bit cho FLUX transformer để vừa VRAM 32 GB:

```bash
configs/flux_qlora_nf4.json
```

Cấu hình DP60 hiện tại:

- 1024 px
- rank 32
- batch 1, gradient accumulation 4
- effective batch = 4
- 850 optimizer steps
- bf16, TF32, cache latents, gradient checkpointing
- checkpoint mỗi 100 steps

Khi train đúng, GPU RTX 5090 thường dùng khoảng 20–24 GB VRAM nhưng utilization có thể lên 95–99%. VRAM còn trống không có nghĩa là GPU đang nhàn; với FLUX, tốc độ thường bị giới hạn bởi compute và attention, không chỉ bởi dung lượng VRAM.

Muốn tận dụng thêm VRAM để tăng chất lượng, ưu tiên thử `RESOLUTION=1152` trước khi tăng rank. Với dataset 85–90 ảnh, `RANK=32` thường vẫn hợp lý hơn `RANK=64` vì rank quá cao dễ học thuộc ảnh sản phẩm.

Muốn tăng tốc mà giữ effective batch = 4, có thể thử:

```bash
TRAIN_BATCH_SIZE="2"
GRAD_ACCUM="2"
```

Nếu bị OOM thì quay lại:

```bash
TRAIN_BATCH_SIZE="1"
GRAD_ACCUM="4"
```

## Dùng cho nhiều màu
- Một LoRA theo model: caption từng ảnh phải ghi màu (`black`, `silver`, `gold`) để điều khiển màu.
- Một LoRA theo SKU màu: đổi trigger, ví dụ `despoints_dp60_black`; nên có ít nhất 30–40 ảnh/colorway.

## Nguyên tắc dataset titanium
Ưu tiên ảnh side, hinge, nose pad, temple và wearing side profile. Ảnh synthetic nên dưới khoảng 10–15% và luôn giữ tiền tố SYN để truy vết.
