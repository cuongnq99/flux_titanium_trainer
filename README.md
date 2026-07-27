# Despoints FLUX.1-dev Product LoRA Trainer

Bộ script production-oriented để chuẩn bị dataset, train FLUX LoRA/QLoRA cho gọng kính Despoints và review checkpoint theo cách có thể tái lập. Mục tiêu: train/retrain nhiều sản phẩm mà luôn biết rõ dataset, config, code patch, môi trường và checkpoint nào tạo ra kết quả.

## 1. Cài đặt RunPod

```bash
cd /workspace/despoints_flux_titanium_trainer
./setup_runpod.sh
source /workspace/.venv-despoints-flux/bin/activate
hf auth login
```

Production setup không clone/pull Diffusers latest ngầm khi chưa có `/workspace/diffusers`. Chọn một trong hai cách:

```bash
DIFFUSERS_REF="<tested-commit-or-tag>" ./setup_runpod.sh
ALLOW_LATEST_DIFFUSERS=1 ./setup_runpod.sh
```

Kiểm tra môi trường sau setup hoặc khi mở pod GPU:

```bash
./verify_environment.py --diffusers-dir /workspace/diffusers
./verify_environment.py --require-gpu
```

Report được lưu ở `environment_reports/<timestamp>.json`.

## 2. Luồng dữ liệu

Ba biến này quyết định toàn bộ run:

```env
DATASET_SOURCE="/workspace/datasets/DP60_black_v4"
PREPARED_DATASET="/workspace/prepared/despoints_dp60_black_v4_clean"
OUTPUT_DIR="/workspace/despoints_flux_titanium_trainer/output/despoints_dp60_black_v4_r500_side3_flux_lora_rtx5090"
```

Luồng xử lý:

```text
DATASET_SOURCE
  -> audit_dataset.py
  -> prepare_from_config.sh
PREPARED_DATASET
  -> train_flux_product_lora.sh
OUTPUT_DIR
  -> test_lora_checkpoints.py
reviews/
```

`OUTPUT_DIR` không được dùng chung cho các lần retrain khác cấu hình. Train script sẽ tự dừng nếu thư mục đã có `checkpoint-*`, final LoRA hoặc `train_runs` mà bạn không set `RESUME_FROM_CHECKPOINT` hoặc `ALLOW_EXISTING_OUTPUT=1`.

## 3. Tạo config sản phẩm mới

Không copy tay từ DP60 nếu có thể. Dùng scaffold:

```bash
./create_product_config.py   --product-code DP61_BLACK   --trigger despoints_dp61_black   --product-class "black titanium eyeglasses"   --identity "wide rectangular black titanium eyeglasses, thin metal rim, clear nose pads, slim straight temples"   --dataset /workspace/datasets/DP61_black_v1   --steps 600
```

Script tạo `configs/<dataset-or-name>.env`, tự gợi ý các bước tiếp theo.

## 4. Audit dataset trước train

```bash
./audit_dataset.py --config configs/dp60_black_v4.env
```

Audit kiểm:

- số ảnh theo category;
- ảnh thiếu caption, ảnh lỗi, ảnh trùng hash;
- near-duplicate đơn giản bằng aHash;
- caption thiếu trigger/product_class/identity;
- manifest có category ngoài `CATEGORIES`;
- contact sheet theo category.

Output nằm ở:

```text
dataset_audits/<config>/<timestamp>/
  report.json
  contact_sheet_<category>.jpg
```

Nếu có `errors`, script exit code 1. Warnings không chặn, nhưng nên xem trước khi train.

## 5. Caption identity: tránh bẫy lặp caption

Với dataset đã caption chi tiết như `DP60_black_v4`, dùng:

```env
IDENTITY_APPEND_MODE="off"
FAIL_ON_IDENTITY_APPENDED="1"
```

Sau prepare, bắt buộc kiểm tra:

```text
identity_appended_count: 0
```

Các mode:

- `off`: không nối `PRODUCT_IDENTITY`;
- `smart`: chỉ nối nếu caption chưa bao phủ đủ identity;
- `always`: nối nếu chưa có nguyên chuỗi identity.

## 6. Chuẩn bị dataset

```bash
./prepare_from_config.sh configs/dp60_black_v4.env
```

Prepare sẽ:

- dùng `DATASET_MANIFEST` nếu có;
- fail nếu manifest có category ngoài `CATEGORIES`, trừ khi `ALLOW_EXTRA_CATEGORIES=1`;
- bỏ ảnh synthetic nếu `EXCLUDE_SYNTHETIC=1`;
- bỏ ảnh thiếu caption, ảnh lỗi, ảnh trùng hash;
- tạo `metadata.jsonl`, `dataset_report.json`, `skipped_report.json`;
- hỗ trợ `CATEGORY_REPEATS`, ví dụ `side:2 wearing:2`.

## 7. Train an toàn bằng tmux

```bash
./train_flux_tmux.sh configs/dp60_black_v4.env
```

Nếu không truyền session, script tự dùng `train_<config>`, ví dụ `train_dp60_black_v4`.

Xem tiến trình:

```bash
tmux attach -t train_dp60_black_v4
```

Theo dõi log:

```bash
tail -f logs/latest_dp60_black_v4.log
tail -f logs/latest.log
```

Train script lưu provenance trong:

```text
$OUTPUT_DIR/train_runs/<config>_<timestamp>/
```

Có `config.env`, `dataset_report.json`, `metadata.sha256`, `patched_trainer.py`, `patched_trainer.sha256`, `package_versions.json`, `nvidia_smi.txt`, `train_command.sh` và git metadata nếu đọc được.

Dry-run trước train:

```bash
TRAIN_DRY_RUN=1 ./train_flux_product_lora.sh configs/dp60_black_v4.env
```

## 8. Review checkpoint

Prompt review mặc định lấy từ:

```env
REVIEW_PROMPT_SUITE="configs/review_prompts/eyewear_product.json"
```

Đếm số ảnh trước khi render:

```bash
./test_lora_checkpoints.py \
  --config configs/dp60_black_v4.env \
  --checkpoints checkpoint-200 checkpoint-300 checkpoint-400 checkpoint-500 \
  --include-control \
  --prompt-suite minimal \
  --dry-run
```

Test gọn:

```bash
./test_lora_checkpoints.py \
  --config configs/dp60_black_v4.env \
  --checkpoints checkpoint-200 checkpoint-300 checkpoint-400 checkpoint-500 \
  --seeds 6061 \
  --scales 0.8 0.9 1.0 \
  --include-control \
  --prompt-suite minimal \
  --batch-size 1
```

Dùng prompt file khác:

```bash
./test_lora_checkpoints.py \
  --config configs/dp60_black_v4.env \
  --prompt-file configs/review_prompts/eyewear_product.json \
  --prompt-suite basic \
  --checkpoints checkpoint-200 checkpoint-300 checkpoint-400 checkpoint-500
```

Kết quả nằm trong `reviews/<config>_checkpoint_review/<timestamp>/`.

## 9. One-command workflow

Kiểm tra an toàn trước khi train:

```bash
./run_product_workflow.sh configs/dp60_black_v4.env --all-safe
```

Tương đương:

```text
audit -> prepare -> train dry-run
```

Train tmux:

```bash
./run_product_workflow.sh configs/dp60_black_v4.env --train-tmux
```

Review dry-run hoặc render minimal:

```bash
./run_product_workflow.sh configs/dp60_black_v4.env --review-dry-run
./run_product_workflow.sh configs/dp60_black_v4.env --review-minimal
```

Có thể override checkpoint/scale/seed:

```bash
CHECKPOINTS="checkpoint-200 checkpoint-300 checkpoint-400 checkpoint-500" \
SCALES="0.8 0.9 1.0" \
SEEDS="6061" \
  ./run_product_workflow.sh configs/dp60_black_v4.env --review-dry-run
```

## 10. Config DP60 black v4 hiện tại

Ghi chú quyết định retrain hiện tại:

- Log cũ `logs/dp60_black_v4_20260725T054529Z.log` train 1000 steps với 39 examples, chưa dùng category repeat; tất cả checkpoint review đều không đạt.
- Config mới giảm còn 500 steps để tránh overfit dataset nhỏ.
- `side:3 wearing:2` tăng trọng số form side/wearing vì raw side chỉ 7 ảnh và đây là phần dễ sai form nhất.
- Output đặt trong project, dưới `output/`, và đã được `.gitignore` bỏ qua.

[configs/dp60_black_v4.env](configs/dp60_black_v4.env) đang đặt baseline retrain sạch:

```env
TRIGGER="despoints_dp60_black"
PREPARED_DATASET="/workspace/prepared/despoints_dp60_black_v4_clean"
OUTPUT_DIR="/workspace/despoints_flux_titanium_trainer/output/despoints_dp60_black_v4_r500_side3_flux_lora_rtx5090"
IDENTITY_APPEND_MODE="off"
FAIL_ON_IDENTITY_APPENDED="1"
DATASET_MANIFEST="/workspace/datasets/DP60_black_v4/manifest_train.csv"
CATEGORY_REPEATS="side:3 wearing:2"
MAX_TRAIN_STEPS="500"
CHECKPOINT_STEPS="100"
ALLOW_EXISTING_OUTPUT="0"
```

Với 39 ảnh gốc và `CATEGORY_REPEATS="side:3 wearing:2"`, metadata train có 59 dòng weighted: front=5, angle_45=13, side=21, macro=8, wearing=12. `MAX_TRAIN_STEPS=500` là baseline retrain mới; review checkpoint 200/300/400/500 và không chọn final chỉ vì nó là cuối.

## 11. Giữ lịch sử Codex trên ổ persistent

Nếu pod reset làm mất `/root`, symlink Codex home sang `/workspace`:

```bash
mkdir -p /workspace/codex_home
rsync -a /root/.codex/ /workspace/codex_home/
mv /root/.codex /root/.codex.local.backup
ln -s /workspace/codex_home /root/.codex
```

Ở pod mới, trước khi mở Codex:

```bash
if [ -d /root/.codex ] && [ ! -L /root/.codex ]; then
  mv /root/.codex /root/.codex.boot.backup.$(date +%s)
fi
ln -s /workspace/codex_home /root/.codex
```

Không chia sẻ toàn bộ `/root/.codex` công khai vì có thể chứa token/auth.
