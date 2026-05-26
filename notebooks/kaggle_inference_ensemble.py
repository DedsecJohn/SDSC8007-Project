"""
=============================================================
Kaggle 推理脚本 — 多 Seed × 5-Fold Ensemble (Plan B)
=============================================================
功能:
  对 small_mlp_head 实验在多个 seed × 多个 fold 的 checkpoint 上做
  简单算术平均, 生成最终 submission.csv。

期望提升 (vs seed=42 单模 LB 0.462):
  - 同 backbone / 同 head 架构, 仅切换 seed 带来的预测多样性 (random init + dataloader shuffle)
  - 经验估计: 3 seed × 5 fold = 15 模型平均, MCRMSE 通常下探 0.003 ~ 0.008
  - 目标: LB ≤ 0.458 (击穿 0.46), 拉近 Top-5 (0.433) 距离

⚠️ 离线提交要求:
  Notebook 关闭 Internet。所有权重 / tokenizer / backbone 都从 Kaggle 挂载目录加载。

文件命名约定:
  - seed=42 (legacy, A-W35-3 产物)  : small_mlp_head_fold{k}_best.pth
  - 新 seed (multiseed 脚本产物)    : small_mlp_head_seed{seed}_fold{k}_best.pth
  本脚本对两种命名都兼容。

需要挂载的 Kaggle 输入:
  1. /kaggle/input/feedback-prize-english-language-learning/   (比赛数据)
  2. /kaggle/input/models/mtnash/deberta-v3-small/...          (预训练 backbone)
  3. /kaggle/input/feedback-baseline-weights/                  (你的 fold checkpoints)
=============================================================
"""

# %%  ==================== 0. 环境 ====================

import os
import warnings
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoConfig, AutoTokenizer

warnings.filterwarnings("ignore")

print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# %%  ==================== 1. ⭐ Ensemble 配置 ====================
# -------------------------------------------------------------
# 想做哪些 seed 的 ensemble, 改这里:
# -------------------------------------------------------------
EXP_TAG    = "small_mlp_head"
SEEDS      = [42, 2024, 7777]   # 默认: 3 seed × 5 fold = 15 模型
N_FOLDS    = 5

# 各 seed 的权重 (Plan B 默认等权; 若某 seed CV 明显差, 可手动降权)
# 长度必须等于 len(SEEDS); None = 自动等权
SEED_WEIGHTS: List[float] = None
# 例: SEED_WEIGHTS = [0.5, 0.3, 0.2]   # seed=42 权重最大


# 与训练时完全一致的架构参数 (改了任何一个都会 load_state_dict 失败)
BACKBONE   = "small"         # deberta-v3-small
POOLING    = "mean"
HEAD_TYPE  = "mlp"
HEAD_DROP  = 0.1
MAX_LENGTH = 512

TARGET_COLUMNS = ["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"]
BATCH_SIZE = 16


def ckpt_filename(seed: int, fold: int) -> str:
    """seed=42 用 legacy 命名 (无 _seed 后缀); 其它 seed 用 _seed{seed}_ 命名。"""
    if seed == 42:
        return f"{EXP_TAG}_fold{fold}_best.pth"
    return f"{EXP_TAG}_seed{seed}_fold{fold}_best.pth"


print(f"\n🧪 Ensemble 配置:")
print(f"   EXP_TAG  = {EXP_TAG}")
print(f"   SEEDS    = {SEEDS}")
print(f"   N_FOLDS  = {N_FOLDS}")
print(f"   weights  = {SEED_WEIGHTS if SEED_WEIGHTS else '等权'}")
print(f"   总模型数 = {len(SEEDS) * N_FOLDS}")


# %%  ==================== 2. 路径判定 ====================

_KAGGLE_DATA_CANDIDATES = [
    "/kaggle/input/feedback-prize-english-language-learning",
    "/kaggle/input/competitions/feedback-prize-english-language-learning",
]
_KAGGLE_DATA_DIR = next((p for p in _KAGGLE_DATA_CANDIDATES if os.path.exists(p)), None)

_BACKBONE_CANDIDATES = {
    "small": [
        "/kaggle/input/models/mtnash/deberta-v3-small/transformers/default/1",
        "microsoft/deberta-v3-small",
    ],
    "base": [
        "/kaggle/input/models/petrcher/microsoftdeberta-v3-base/transformers/default/1",
        "microsoft/deberta-v3-base",
    ],
}


def pick_model_dir(backbone: str) -> str:
    cands = _BACKBONE_CANDIDATES[backbone]
    for p in cands:
        if os.path.isdir(p):
            return p
    return cands[-1]


if _KAGGLE_DATA_DIR is not None:
    DATA_DIR = _KAGGLE_DATA_DIR
    MODEL_DIR = pick_model_dir(BACKBONE)
    _WEIGHTS_CANDIDATES = [
        "/kaggle/input/feedback-baseline-weights",
        "/kaggle/input/datasets/dexjohn/feedback-baseline-weights",
    ]
    WEIGHTS_DIR = next(
        (p for p in _WEIGHTS_CANDIDATES if os.path.exists(p)),
        _WEIGHTS_CANDIDATES[0],
    )
    OUTPUT_DIR = "/kaggle/working"
elif os.path.exists("./data/test.csv"):
    DATA_DIR = "./data"
    MODEL_DIR = pick_model_dir(BACKBONE)
    WEIGHTS_DIR = "./output"
    OUTPUT_DIR = "./output"
else:
    raise FileNotFoundError("找不到数据目录")

os.makedirs(OUTPUT_DIR, exist_ok=True)

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

print(f"\n📁 Data dir:    {DATA_DIR}")
print(f"📁 Model dir:   {MODEL_DIR}")
print(f"📁 Weights dir: {WEIGHTS_DIR}")
print(f"📁 Output dir:  {OUTPUT_DIR}")


# %%  ==================== 3. 检查 checkpoints ====================

print(f"\n🔍 检查 checkpoint 文件 (seeds={SEEDS}, folds=0..{N_FOLDS-1}):")
ensemble_plan = []   # list of (seed, fold, weight, ckpt_path)

if SEED_WEIGHTS is None:
    seed_w = [1.0 / len(SEEDS)] * len(SEEDS)
else:
    assert len(SEED_WEIGHTS) == len(SEEDS), "SEED_WEIGHTS 长度必须等于 SEEDS"
    s = sum(SEED_WEIGHTS)
    seed_w = [w / s for w in SEED_WEIGHTS]   # 归一化

for seed, w_seed in zip(SEEDS, seed_w):
    print(f"\n  🎲 seed = {seed}  (weight = {w_seed:.3f})")
    found_in_seed = 0
    for fold in range(N_FOLDS):
        fname = ckpt_filename(seed, fold)
        path = os.path.join(WEIGHTS_DIR, fname)
        exists = os.path.exists(path)
        if exists:
            size = f"{os.path.getsize(path)/1024/1024:.1f}MB"
            print(f"     ✅ {fname}  ({size})")
            # 单模型权重 = seed 权重 / fold 数 (假设 fold 内等权)
            ensemble_plan.append((seed, fold, w_seed / N_FOLDS, path))
            found_in_seed += 1
        else:
            print(f"     ❌ {fname}  NOT FOUND")
    if found_in_seed == 0:
        print(f"     ⚠️  seed={seed} 一个 fold 都没找到, 其权重 ({w_seed:.3f}) 将被剩余 seed 自动吸收")

if not ensemble_plan:
    if os.path.isdir(WEIGHTS_DIR):
        actual = sorted(os.listdir(WEIGHTS_DIR))
        print(f"\n  ℹ️  WEIGHTS_DIR ({WEIGHTS_DIR}) 中实际文件:")
        for f in actual:
            print(f"     - {f}")
    raise FileNotFoundError(
        f"❌ ensemble plan 为空! 请确认 {WEIGHTS_DIR} 中有 small_mlp_head 系列权重。"
    )

# 重新归一化 (剔除缺失模型后)
total_w = sum(w for _, _, w, _ in ensemble_plan)
ensemble_plan = [(s, f, w / total_w, p) for (s, f, w, p) in ensemble_plan]

print(f"\n  📊 最终 ensemble: {len(ensemble_plan)} 个模型 (权重已归一化)")
seed_summary = {}
for seed, _, w, _ in ensemble_plan:
    seed_summary[seed] = seed_summary.get(seed, 0.0) + w
for seed, w in seed_summary.items():
    print(f"     seed={seed:<6}  总权重={w:.3f}")


# %%  ==================== 4. 模型架构 (与训练完全一致) ====================

class MeanPooling(nn.Module):
    def forward(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_emb = torch.sum(last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        return sum_emb / sum_mask


def build_head(head_type: str, hidden_size: int, num_targets: int, dropout: float = 0.1):
    head_type = head_type.lower()
    if head_type == "linear":
        return nn.Sequential(
            nn.Dropout(0.0),
            nn.Linear(hidden_size, num_targets),
        )
    elif head_type == "mlp":
        mid = hidden_size // 2
        return nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid, num_targets),
        )
    raise ValueError(f"未知 head_type={head_type}")


class FeedbackModel(nn.Module):
    def __init__(self, model_dir, num_targets=6,
                 head_type="mlp", head_dropout=0.1, hidden_dropout=0.0):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_dir)
        self.backbone = AutoModel.from_pretrained(
            model_dir, config=self.config, torch_dtype=torch.float32
        )
        self.backbone = self.backbone.float()
        self.pooling = MeanPooling()
        self.pre_head_dropout = nn.Dropout(hidden_dropout)
        self.regression_head = build_head(
            head_type, self.config.hidden_size, num_targets, dropout=head_dropout
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        if last_hidden_state.device.type == "mps":
            last_hidden_state = last_hidden_state.float()
        pooled = self.pooling(last_hidden_state, attention_mask)
        pooled = self.pre_head_dropout(pooled)
        return self.regression_head(pooled)


# %%  ==================== 5. 数据集 ====================

class FeedbackDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=512):
        self.texts = df["full_text"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoded = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }


# %%  ==================== 6. 推理 ====================

@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_preds = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        preds = model(input_ids, attention_mask)
        all_preds.append(preds.cpu().numpy())
    return np.concatenate(all_preds, axis=0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🖥 Device: {device}")

    test_path = os.path.join(DATA_DIR, "test.csv")
    test_df = pd.read_csv(test_path)
    print(f"📄 测试数据: {test_df.shape[0]} 条")

    print(f"🔤 加载 tokenizer: {MODEL_DIR}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    except Exception as e:
        print(f"⚠️  fast tokenizer 加载失败 ({type(e).__name__}: {e}), 回退 use_fast=False")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=False)

    test_ds = FeedbackDataset(test_df, tokenizer, MAX_LENGTH)
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True
    )

    # Ensemble: 累加加权预测
    print(f"\n🔮 开始 Ensemble 推理 ({len(ensemble_plan)} 个模型)...")
    weighted_preds = np.zeros((len(test_df), len(TARGET_COLUMNS)), dtype=np.float64)

    for seed, fold, weight, ckpt_path in ensemble_plan:
        print(f"  [seed={seed} fold={fold} w={weight:.4f}] 加载 {os.path.basename(ckpt_path)}")

        model = FeedbackModel(
            MODEL_DIR,
            num_targets=len(TARGET_COLUMNS),
            head_type=HEAD_TYPE,
            head_dropout=HEAD_DROP,
        )
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"     ⚠️  非严格加载: missing={missing}, unexpected={unexpected}")
        model = model.to(device)

        preds = predict(model, test_loader, device)
        weighted_preds += weight * preds

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"     ✅ done")

    # 由于权重已归一化, 这里就是最终预测; 但保险起见再除一次总权重
    total_weight = sum(w for _, _, w, _ in ensemble_plan)
    final_preds = weighted_preds / total_weight

    # 生成 submission
    submission = pd.DataFrame()
    submission["text_id"] = test_df["text_id"]
    for i, col in enumerate(TARGET_COLUMNS):
        submission[col] = final_preds[:, i]

    submission_path = os.path.join(OUTPUT_DIR, "submission.csv")
    submission.to_csv(submission_path, index=False)

    print(f"\n{'='*60}")
    print(f"📄 Submission 已保存: {submission_path}")
    print(f"   EXP_TAG: {EXP_TAG}  |  models: {len(ensemble_plan)}  "
          f"(seeds={list(seed_summary.keys())})")
    print(f"   shape: {submission.shape}")
    print(f"{'='*60}")
    print(f"\n预览:")
    print(submission.to_string(index=False))

    return submission


if __name__ == "__main__":
    submission = main()
