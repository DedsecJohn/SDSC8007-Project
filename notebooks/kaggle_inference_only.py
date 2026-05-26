"""
=============================================================
Kaggle 推理专用脚本 — 通用 {exp_tag}_fold{k}_best.pth 加载器
=============================================================
功能:
  按 EXP_TAG 加载任一实验 5 个 fold 的模型权重 (.pth),
  对 test.csv 做 ensemble 推理, 生成 submission.csv

⚠️ 离线提交要求:
  Kaggle 比赛提交时 Notebook 必须关闭 Internet。
  因此脚本必须从 "挂载的 Kaggle Dataset / Kaggle Model" 加载预训练权重 + tokenizer,
  而不是从 HuggingFace Hub 下载。

支持的实验 (checkpoint 命名规范):
  ┌──────────────────────┬─────────────────┬──────────┬──────────┐
  │ EXP_TAG              │ BACKBONE        │ POOLING  │ HEAD     │
  ├──────────────────────┼─────────────────┼──────────┼──────────┤
  │ "baseline"           │ deberta-v3-base │ mean     │ linear   │ ← 旧版 fold{k}_best.pth
  │ "small"              │ deberta-v3-small│ mean     │ linear   │ ← A-W35-1
  │ "small_mlp_head"     │ deberta-v3-small│ mean     │ mlp      │ ← A-W35-3 ⭐ 当前默认
  │ 其它 small_* pooling │ deberta-v3-small│ cls/attn │ linear   │ ← A-W35-2
  └──────────────────────┴─────────────────┴──────────┴──────────┘

需要挂载的 Kaggle 输入:
  1. 比赛数据:
     /kaggle/input/feedback-prize-english-language-learning/
  2. 预训练 DeBERTa 权重 (Kaggle Model), 根据 EXP_TAG 选择 small / base:
     /kaggle/input/microsoft-deberta-v3-small/...   (A-W35-1/2/3 用)
     /kaggle/input/models/petrcher/microsoftdeberta-v3-base/transformers/default/1/  (baseline 用)
  3. 自己的 fold 权重 (Kaggle Dataset), 按 EXP_TAG 选择:
     /kaggle/input/feedback-baseline-weights/{EXP_TAG}_fold{0..4}_best.pth
=============================================================
"""

# %%  ==================== 0. 环境 ====================

import os
import glob
import warnings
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


# %%  ==================== 1. ⭐ 实验配置 (按需修改) ====================
# -------------------------------------------------------------
# 想推理哪个实验, 就改这里:
#   - EXP_TAG 决定 checkpoint 文件名前缀与 backbone/head 选择
#   - 其余字段根据 EXP_TAG 自动派生 (见 resolve_exp_config)
# -------------------------------------------------------------
EXP_TAG = "small_mlp_head"   # ⭐ A-W35-3 的默认推理实验


def resolve_exp_config(exp_tag: str):
    """
    根据 EXP_TAG 推断 (backbone, pooling, head_type, head_dropout, max_length).
    所有参数必须与训练时完全一致, 否则 load_state_dict 会报 key 不匹配。
    """
    exp_tag = exp_tag.lower()
    if exp_tag == "baseline":
        # 最初 kaggle_baseline.py 产物, 文件名 fold{k}_best.pth (无 exp_tag 前缀)
        return dict(
            backbone="base", pooling="mean",
            head_type="linear", head_dropout=0.0, max_length=512,
            ckpt_pattern="fold{fold}_best.pth",   # 兼容旧命名
        )
    elif exp_tag == "small":
        # A-W35-1 winner
        return dict(
            backbone="small", pooling="mean",
            head_type="linear", head_dropout=0.0, max_length=512,
            ckpt_pattern="small_fold{fold}_best.pth",
        )
    elif exp_tag == "small_mlp_head":
        # A-W35-3 ⭐ 2-layer MLP head
        return dict(
            backbone="small", pooling="mean",
            head_type="mlp", head_dropout=0.1, max_length=512,
            ckpt_pattern="small_mlp_head_fold{fold}_best.pth",
        )
    elif exp_tag.startswith("small_"):
        # A-W35-2 variants: small_cls / small_attention / small_gem / small_max
        pool_map = {
            "small_cls": "cls", "small_attention": "attention",
            "small_gem": "gem", "small_max": "max",
        }
        return dict(
            backbone="small",
            pooling=pool_map.get(exp_tag, "mean"),
            head_type="linear", head_dropout=0.0, max_length=512,
            ckpt_pattern=f"{exp_tag}_fold{{fold}}_best.pth",
        )
    else:
        raise ValueError(f"未知 EXP_TAG={exp_tag!r}, 请在 resolve_exp_config 中新增分支")


EXP_CFG = resolve_exp_config(EXP_TAG)
print(f"\n🧪 推理实验: {EXP_TAG}")
print(f"   backbone  = {EXP_CFG['backbone']}")
print(f"   pooling   = {EXP_CFG['pooling']}")
print(f"   head_type = {EXP_CFG['head_type']}  (dropout={EXP_CFG['head_dropout']})")
print(f"   max_len   = {EXP_CFG['max_length']}")
print(f"   ckpt_pat  = {EXP_CFG['ckpt_pattern']}")


# %%  ==================== 2. 路径判定 ====================

# ---------- 数据集 ----------
_KAGGLE_DATA_CANDIDATES = [
    "/kaggle/input/feedback-prize-english-language-learning",
    "/kaggle/input/competitions/feedback-prize-english-language-learning",
]
_KAGGLE_DATA_DIR = next((p for p in _KAGGLE_DATA_CANDIDATES if os.path.exists(p)), None)


# ---------- 预训练 backbone 路径 ----------
# 根据 EXP_CFG["backbone"] 选择挂载的 Kaggle Model 目录。
# ⚠️ 不同 Kaggle 账户挂载路径可能略有差异, 多写几个候选, 顺序匹配。
_BACKBONE_CANDIDATES = {
    "small": [
        # 本次使用的实际路径
        "/kaggle/input/models/mtnash/deberta-v3-small/transformers/default/1",
        # 本地 / HF Hub 回退
        "microsoft/deberta-v3-small",
    ],
    "base": [
        "/kaggle/input/models/petrcher/microsoftdeberta-v3-base/transformers/default/1",
        "microsoft/deberta-v3-base",
    ],
}


def pick_model_dir(backbone: str) -> str:
    """依序尝试候选路径, 返回第一个存在的本地目录; 否则返回最后一个 (通常是 HF Hub 名)"""
    cands = _BACKBONE_CANDIDATES[backbone]
    for p in cands:
        if os.path.isdir(p):
            return p
    return cands[-1]  # 最后一个通常是 HF Hub 名, 供本地联网调试


if _KAGGLE_DATA_DIR is not None:
    # ====== Kaggle Notebook (离线提交环境) ======
    DATA_DIR = _KAGGLE_DATA_DIR
    MODEL_DIR = pick_model_dir(EXP_CFG["backbone"])
    # 自己训练好的 fold 权重 (挂载的 Kaggle Dataset)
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
    # ====== 本地 (从项目根目录运行) ======
    DATA_DIR = "./data"
    MODEL_DIR = pick_model_dir(EXP_CFG["backbone"])  # 本地会回退到 HF Hub 名
    WEIGHTS_DIR = "./output"
    OUTPUT_DIR = "./output"
else:
    raise FileNotFoundError("找不到数据目录, 请手动设置 DATA_DIR")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 推理超参
MAX_LENGTH = EXP_CFG["max_length"]
BATCH_SIZE = 16
N_FOLDS = 5
TARGET_COLUMNS = ["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"]

print(f"\n📁 Data dir:    {DATA_DIR}")
print(f"📁 Model dir:   {MODEL_DIR}")
print(f"📁 Weights dir: {WEIGHTS_DIR}")
print(f"📁 Output dir:  {OUTPUT_DIR}")

# 禁用 HF 联网 (保险起见)
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"


# %%  ==================== 3. 检查文件 ====================

# --- 3.1 检查预训练骨干 ---
print("\n🔍 检查预训练骨干文件:")
if os.path.isdir(MODEL_DIR):
    for fname in ["config.json", "tokenizer_config.json", "spm.model"]:
        fpath = os.path.join(MODEL_DIR, fname)
        ok = os.path.exists(fpath)
        print(f"  {'✅' if ok else '❌'} {fname}")
    has_bin = os.path.exists(os.path.join(MODEL_DIR, "pytorch_model.bin"))
    has_sft = os.path.exists(os.path.join(MODEL_DIR, "model.safetensors"))
    print(f"  {'✅' if (has_bin or has_sft) else '❌'} pytorch_model.bin / model.safetensors "
          f"(bin={has_bin}, safetensors={has_sft})")
else:
    print(f"  ⚠️  {MODEL_DIR} 不是目录 (可能是 HF Hub 名称, 本地模式下没问题)")

# --- 3.2 检查 fold 权重 ---
print(f"\n🔍 检查 fold 权重文件 (pattern: {EXP_CFG['ckpt_pattern']}):")
available_folds = []
for fold in range(N_FOLDS):
    fname = EXP_CFG["ckpt_pattern"].format(fold=fold)
    path = os.path.join(WEIGHTS_DIR, fname)
    exists = os.path.exists(path)
    size = f"{os.path.getsize(path)/1024/1024:.1f}MB" if exists else "NOT FOUND"
    status = "✅" if exists else "❌"
    print(f"  {status} {fname}  ({size})")
    if exists:
        available_folds.append(fold)

if not available_folds:
    # 兜底: 列出 WEIGHTS_DIR 里实际有什么, 方便用户排查
    if os.path.isdir(WEIGHTS_DIR):
        actual = sorted(os.listdir(WEIGHTS_DIR))
        print(f"\n  ℹ️  WEIGHTS_DIR ({WEIGHTS_DIR}) 中实际存在的文件:")
        for f in actual:
            print(f"     - {f}")
    raise FileNotFoundError(
        f"❌ 在 {WEIGHTS_DIR} 中没有找到 EXP_TAG={EXP_TAG!r} 对应的权重!\n"
        f"   期望文件名模式: {EXP_CFG['ckpt_pattern']}\n"
        f"   请先在 Kaggle 跑 notebooks/kaggle_exp_head.py 生成 .pth, 再挂载为 Dataset。"
    )

print(f"\n可用模型: {len(available_folds)}/{N_FOLDS} folds")


# %%  ==================== 4. Pooling ====================

class MeanPooling(nn.Module):
    def forward(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_emb = torch.sum(last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        return sum_emb / sum_mask


class CLSPooling(nn.Module):
    def forward(self, last_hidden_state, attention_mask):
        return last_hidden_state[:, 0]


class MaxPooling(nn.Module):
    def forward(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        last_hidden_state = last_hidden_state.masked_fill(mask == 0, -1e4)
        return torch.max(last_hidden_state, dim=1).values


class AttentionPooling(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, last_hidden_state, attention_mask):
        weights = self.attention(last_hidden_state)  # (B, T, 1)
        weights = weights.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e4)
        weights = torch.softmax(weights, dim=1)
        return torch.sum(last_hidden_state * weights, dim=1)


class GeMPooling(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        x = last_hidden_state.clamp(min=self.eps).pow(self.p) * mask
        summed = x.sum(dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        return (summed / sum_mask).pow(1.0 / self.p)


def get_pooling(pooling_type: str, hidden_size: int):
    pooling_type = pooling_type.lower()
    if pooling_type == "mean":      return MeanPooling()
    elif pooling_type == "cls":     return CLSPooling()
    elif pooling_type == "max":     return MaxPooling()
    elif pooling_type == "attention": return AttentionPooling(hidden_size)
    elif pooling_type == "gem":     return GeMPooling()
    else:
        raise ValueError(f"未知 pooling_type={pooling_type}")


# %%  ==================== 5. Head 工厂 (与训练脚本保持一致!) ====================

def build_head(head_type: str, hidden_size: int, num_targets: int, dropout: float = 0.1):
    """
    必须与 notebooks/kaggle_exp_head.py · build_head() 逐层完全一致,
    否则 state_dict 的键名 (regression_head.1.weight / regression_head.4.weight) 对不上。
    """
    head_type = head_type.lower()
    if head_type == "linear":
        # 索引: 0=Dropout, 1=Linear  → state_dict 有 regression_head.1.weight/bias
        return nn.Sequential(
            nn.Dropout(0.0),
            nn.Linear(hidden_size, num_targets),
        )
    elif head_type == "mlp":
        # 索引: 0=Dropout, 1=Linear, 2=GELU, 3=Dropout, 4=Linear
        #   → state_dict 有 regression_head.1.* 和 regression_head.4.*
        mid = hidden_size // 2
        return nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid, num_targets),
        )
    else:
        raise ValueError(f"未知 head_type={head_type}")


# %%  ==================== 6. 模型定义 (与训练时一致) ====================

class FeedbackModel(nn.Module):
    def __init__(self, model_dir, num_targets=6,
                 pooling_type="mean",
                 head_type="linear", head_dropout=0.0,
                 hidden_dropout=0.0):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_dir)
        self.backbone = AutoModel.from_pretrained(
            model_dir, config=self.config, torch_dtype=torch.float32
        )
        self.backbone = self.backbone.float()

        self.pooling = get_pooling(pooling_type, self.config.hidden_size)

        # pre-head dropout 占位 (与训练脚本 _W35-3 对齐, 默认 0)
        self.pre_head_dropout = nn.Dropout(hidden_dropout)

        # 与训练脚本完全一致的 head 工厂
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


# ⚠️ 兼容性注意:
# - A-W35-3 训练脚本 FeedbackModel 有 `self.pre_head_dropout = nn.Dropout(hidden_dropout)`, 但 nn.Dropout 没有可学习参数, state_dict 里不会有对应 key, 因此可前向兼容旧 checkpoint。
# - baseline (kaggle_baseline.py) 训练时用的是 `self.dropout = nn.Dropout(0.0)`, 同样无参数, state_dict 无差异 → 只是属性名不同, 不影响加载。


# %%  ==================== 7. 数据集 ====================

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


# %%  ==================== 8. 推理 ====================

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

    # 读取测试数据
    test_path = os.path.join(DATA_DIR, "test.csv")
    test_df = pd.read_csv(test_path)
    print(f"📄 测试数据: {test_df.shape[0]} 条")

    # Tokenizer (离线加载)
    print(f"🔤 加载 tokenizer: {MODEL_DIR}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    except Exception as e:
        print(f"⚠️  fast tokenizer 加载失败 ({type(e).__name__}: {e}), 回退 use_fast=False")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=False)

    # DataLoader
    test_ds = FeedbackDataset(test_df, tokenizer, MAX_LENGTH)
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0, pin_memory=True
    )

    # Ensemble 推理
    print(f"\n🔮 开始 Ensemble 推理 (EXP_TAG={EXP_TAG}, {len(available_folds)} 模型)...")
    all_predictions = np.zeros((len(test_df), len(TARGET_COLUMNS)))

    for fold in available_folds:
        fname = EXP_CFG["ckpt_pattern"].format(fold=fold)
        model_path = os.path.join(WEIGHTS_DIR, fname)
        print(f"  Fold {fold}: 加载 {model_path}")

        model = FeedbackModel(
            MODEL_DIR,
            num_targets=len(TARGET_COLUMNS),
            pooling_type=EXP_CFG["pooling"],
            head_type=EXP_CFG["head_type"],
            head_dropout=EXP_CFG["head_dropout"],
        )
        state = torch.load(model_path, map_location=device, weights_only=True)
        # strict=True 默认, 如果 key 不一致会立即报错 → 方便早发现实验配置不匹配
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"     ⚠️  load_state_dict 非严格加载: missing={missing}, unexpected={unexpected}")
        model = model.to(device)

        preds = predict(model, test_loader, device)
        all_predictions += preds
        print(f"  Fold {fold}: 推理完成 ✅")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_predictions /= len(available_folds)

    # 生成 submission
    submission = pd.DataFrame()
    submission["text_id"] = test_df["text_id"]
    for i, col in enumerate(TARGET_COLUMNS):
        submission[col] = all_predictions[:, i]

    submission_path = os.path.join(OUTPUT_DIR, "submission.csv")
    submission.to_csv(submission_path, index=False)

    print(f"\n{'='*60}")
    print(f"📄 Submission 已保存: {submission_path}")
    print(f"   EXP_TAG: {EXP_TAG}")
    print(f"   shape: {submission.shape}")
    print(f"{'='*60}")
    print(f"\n预览:")
    print(submission.to_string(index=False))

    return submission


# %%  ==================== 运行 ====================

if __name__ == "__main__":
    submission = main()
