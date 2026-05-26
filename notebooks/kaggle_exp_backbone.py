"""
=============================================================
Kaggle 实验脚本: Backbone 规模对比 (A-W35-1)
=============================================================
对应任务: 郝思涵 A-W35-1
  在相同训练配置下, 对比 deberta-v3-small / base / large
  的 5-Fold CV MCRMSE, 用于报告 "Model Improvements" 章节的消融实验。

对比实验设计:
  - Baseline (base) 已在 Stage 2 跑过 (CV 0.5503 / LB 0.510),
    本脚本默认不重跑 base, 只跑 small 和 large。
  - 三组其它条件一致: seed=42, n_folds=5, epochs=4, max_length=512, Mean Pooling
  - LR / batch_size 因显存约束被动调整 (large 需要更小 LR + 梯度累积)
  - 所有 checkpoint 以 "{tag}_fold{k}_best.pth" 命名, 避免覆盖

使用方式:
  1. 上传到 Kaggle Notebook (Internet=ON 可在线下载模型, OFF 则挂载 Kaggle Model)
  2. 选中 T4/P100 GPU
  3. Save Version → "Save & Run All (Commit)" 持久化产物

注意 Kaggle 周配额 30h GPU + 单次 Session 12h 上限:
  - small (5-Fold ~40 min) + large (5-Fold ~275 min) ≈ 5.3h, 单 session 可跑完
  - 若要三个全跑, 建议 large 单独开 Notebook
=============================================================
"""

# %%  ==================== 0. 环境准备 ====================

import os
import random
import time
import logging
import warnings
import csv
from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import GradScaler
from transformers import (
    AutoModel,
    AutoConfig,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")


# %%  ==================== 1. 实验配置池 ====================
# -------------------------------------------------------------
# ⭐ 本次要跑的实验列表 (正式配置)
#    每条 dict 会覆盖 Config 的同名字段; 未写的字段沿用默认值
# -------------------------------------------------------------
EXPERIMENTS = [
    # --- Baseline (已有 Stage 2 结果, 默认注释掉; 需要 sanity check 时取消注释) ---
    # dict(
    #     exp_tag="base",
    #     model_name="microsoft/deberta-v3-base",
    #     lr=2e-5,
    #     batch_size=8,
    #     gradient_accumulation_steps=1,
    # ),

    # --- Small (44M, batch 可开到 16, LR 略提高) ---
    dict(
        exp_tag="small",
        model_name="microsoft/deberta-v3-small",
        lr=3e-5,
        batch_size=16,
        gradient_accumulation_steps=1,
    ),

    # --- Large (304M, batch 只能 4, accum=2 让有效 batch=8 对齐 baseline) ---
    dict(
        exp_tag="large",
        model_name="microsoft/deberta-v3-large",
        lr=7e-6,
        batch_size=4,
        gradient_accumulation_steps=2,
    ),
]

# -------------------------------------------------------------
# 🔬 冒烟测试配置 (SMOKE_OVERRIDES)
#    将下面的 SMOKE_OVERRIDES 设为非空字典 即可把所有实验裁剪成 1 个 fold / 1 个 epoch
#    /128 token, 单机本地 5 分钟内可验证代码逻辑, 不涉及实际精度。
#    ⚠️ 正式跑 Kaggle 前务必把它改回 SMOKE_OVERRIDES = {}
# -------------------------------------------------------------

# 正式跑: 保持空 dict
SMOKE_OVERRIDES = {}

# 冒烟测试: 取消下方注释
# SMOKE_OVERRIDES = dict(
#     epochs=1,
#     n_folds=2,
#     max_length=128,
#     run_inference=False,
#     batch_size=2,
#     gradient_accumulation_steps=1,
# )


# %%  ==================== 2. 配置类 ====================

@dataclass
class Config:
    """实验配置"""

    # 路径
    data_dir: str = "./data"
    output_dir: str = "./output"

    # 模型
    model_name: str = "microsoft/deberta-v3-base"
    pooling: str = "mean"
    hidden_dropout: float = 0.0

    # 数据
    max_length: int = 512
    n_folds: int = 5
    target_columns: List[str] = field(default_factory=lambda: [
        "cohesion", "syntax", "vocabulary",
        "phraseology", "grammar", "conventions"
    ])

    # 训练
    seed: int = 42
    epochs: int = 4
    batch_size: int = 8
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    use_amp: bool = True
    early_stopping_patience: int = 2
    gradient_accumulation_steps: int = 1

    # 实验追踪
    exp_tag: str = "base"

    # 推理
    run_inference: bool = False  # 多实验循环时, 默认不在训练脚本里做推理; 由单独 inference notebook 做

    @property
    def train_csv(self):
        return os.path.join(self.data_dir, "train.csv")

    @property
    def test_csv(self):
        return os.path.join(self.data_dir, "test.csv")

    @property
    def num_targets(self):
        return len(self.target_columns)

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)


# 检测环境并修正默认路径
def detect_paths(cfg: Config):
    if os.path.exists("/kaggle/input/competitions/feedback-prize-english-language-learning"):
        cfg.data_dir = "/kaggle/input/competitions/feedback-prize-english-language-learning"
        cfg.output_dir = "/kaggle/working"
    elif os.path.exists("./data/train.csv"):
        cfg.data_dir = "./data"
        cfg.output_dir = "./output"
    elif os.path.exists("../data/train.csv"):
        cfg.data_dir = "../data"
        cfg.output_dir = "../output"
    os.makedirs(cfg.output_dir, exist_ok=True)
    return cfg


# %%  ==================== 3. 工具函数 ====================

def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_mcrmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple:
    colwise_rmse = np.sqrt(np.mean((y_true - y_pred) ** 2, axis=0))
    mcrmse = np.mean(colwise_rmse)
    return float(mcrmse), colwise_rmse.tolist()


class AverageMeter:
    def __init__(self, name="metric"):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0


def get_logger(name="exp_backbone"):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(ch)
    return logger


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


logger = get_logger("exp_backbone")
device = get_device()
logger.info(f"Device: {device}")


# %%  ==================== 4. 数据集 ====================

class FeedbackDataset(Dataset):
    def __init__(self, df, tokenizer, max_length, target_columns, is_test=False):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.target_columns = target_columns
        self.is_test = is_test
        self.texts = self.df["full_text"].tolist()
        if not is_test:
            self.labels = self.df[self.target_columns].values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = self.texts[idx]
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }
        if not self.is_test:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


def create_folds(df, n_folds, seed, target_columns):
    df = df.copy()
    df["score_mean"] = df[target_columns].mean(axis=1)
    n_bins = min(n_folds * 3, df["score_mean"].nunique())
    df["score_bin"] = pd.cut(df["score_mean"], bins=n_bins, labels=False, duplicates="drop")
    df["score_bin"] = df["score_bin"].fillna(0).astype(int)
    df["fold"] = -1
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold_idx, (_, val_idx) in enumerate(skf.split(df, df["score_bin"])):
        df.loc[val_idx, "fold"] = fold_idx
    df.drop(columns=["score_mean", "score_bin"], inplace=True)
    return df


def create_dataloaders(df, fold, tokenizer, max_length, batch_size, target_columns, num_workers=0):
    train_df = df[df["fold"] != fold].reset_index(drop=True)
    val_df = df[df["fold"] == fold].reset_index(drop=True)
    train_ds = FeedbackDataset(train_df, tokenizer, max_length, target_columns, is_test=False)
    val_ds = FeedbackDataset(val_df, tokenizer, max_length, target_columns, is_test=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False,
                            num_workers=num_workers, pin_memory=True, drop_last=False)
    return train_loader, val_loader


# %%  ==================== 5. 模型 ====================

class MeanPooling(nn.Module):
    def forward(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_emb = torch.sum(last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        return sum_emb / sum_mask


class FeedbackModel(nn.Module):
    """DeBERTa + Mean Pooling + Linear(hidden_size, 6)"""

    def __init__(self, model_name, pooling_type="mean", num_targets=6, hidden_dropout=0.0):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        # 强制 FP32 加载 backbone (AMP 训练要求参数为 FP32)
        self.backbone = AutoModel.from_pretrained(
            model_name, config=self.config, torch_dtype=torch.float32
        )
        self.backbone = self.backbone.float()
        self.hidden_size = self.config.hidden_size
        self.pooling = MeanPooling()
        self.dropout = nn.Dropout(hidden_dropout)
        self.regression_head = nn.Linear(self.hidden_size, num_targets)
        self._init_weights(self.regression_head)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        if last_hidden_state.device.type == "mps":
            last_hidden_state = last_hidden_state.float()
        pooled = self.pooling(last_hidden_state, attention_mask)
        pooled = self.dropout(pooled)
        return self.regression_head(pooled)


# %%  ==================== 6. 训练框架 (含梯度累积) ====================

def get_optimizer(model, lr, weight_decay):
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    params = [
        {"params": [p for n, p in model.named_parameters()
                    if p.requires_grad and not any(nd in n for nd in no_decay)],
         "weight_decay": weight_decay, "lr": lr},
        {"params": [p for n, p in model.named_parameters()
                    if p.requires_grad and any(nd in n for nd in no_decay)],
         "weight_decay": 0.0, "lr": lr},
    ]
    use_foreach = torch.cuda.is_available()
    return AdamW(params, eps=1e-6, foreach=use_foreach)


def get_scheduler(optimizer, num_training_steps, warmup_ratio=0.1):
    num_warmup_steps = int(num_training_steps * warmup_ratio)
    return get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup_steps, num_training_steps=num_training_steps
    )


def train_one_epoch(model, loader, optimizer, scheduler, device,
                    scaler=None, max_grad_norm=1.0, use_amp=True, accum_steps=1):
    model.train()
    loss_meter = AverageMeter("train_loss")
    criterion = nn.MSELoss()

    amp_enabled = use_amp and device.type == "cuda"
    optimizer.zero_grad()
    num_batches = len(loader)

    for step, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        bs = input_ids.size(0)

        is_step_boundary = ((step + 1) % accum_steps == 0) or ((step + 1) == num_batches)

        if amp_enabled and scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                preds = model(input_ids, attention_mask)
                loss = criterion(preds, labels)
            scaler.scale(loss / accum_steps).backward()
            if is_step_boundary:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
        else:
            preds = model(input_ids, attention_mask)
            loss = criterion(preds, labels)
            (loss / accum_steps).backward()
            if is_step_boundary:
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

        loss_meter.update(loss.item(), n=bs)

    return loss_meter.avg


@torch.no_grad()
def validate_one_epoch(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"]
        preds = model(input_ids, attention_mask)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.numpy())
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    mcrmse, per_col = compute_mcrmse(all_labels, all_preds)
    return mcrmse, per_col


def train_one_fold(model, train_loader, val_loader, config, fold=0, device=None, logger=None):
    if device is None:
        device = get_device()
    if logger is None:
        logger = get_logger("train")

    model = model.to(device)
    if device.type == "cuda":
        model = model.float()

    dtype_counts = {}
    for p in model.parameters():
        dt = str(p.dtype)
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
    logger.info(f"  参数 dtype 分布: {dtype_counts}")
    has_fp16 = any(p.dtype == torch.float16 for p in model.parameters())
    if has_fp16 and config.use_amp and device.type == "cuda":
        raise RuntimeError("模型存在 FP16 参数但启用了 AMP, 请检查 from_pretrained(torch_dtype=torch.float32)。")

    accum_steps = max(1, config.gradient_accumulation_steps)
    optimizer = get_optimizer(model, config.lr, config.weight_decay)
    num_steps = (len(train_loader) * config.epochs + accum_steps - 1) // accum_steps
    scheduler = get_scheduler(optimizer, num_steps, config.warmup_ratio)
    scaler = GradScaler() if (config.use_amp and device.type == "cuda") else None

    best_mcrmse = float("inf")
    patience_counter = 0
    best_epoch = -1

    logger.info(f"{'='*60}")
    logger.info(f"📂 [{config.exp_tag}] Fold {fold} | train={len(train_loader.dataset)}, val={len(val_loader.dataset)}")
    logger.info(f"   epochs={config.epochs}, lr={config.lr}, bs={config.batch_size}, "
                f"accum={accum_steps} (effective_bs={config.batch_size*accum_steps}), "
                f"AMP={'ON' if scaler else 'OFF'}")
    logger.info(f"{'='*60}")

    for epoch in range(config.epochs):
        t0 = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, device,
            scaler, config.max_grad_norm, config.use_amp, accum_steps=accum_steps,
        )
        val_mcrmse, per_col = validate_one_epoch(model, val_loader, device)

        elapsed = time.time() - t0
        lr_now = scheduler.get_last_lr()[0]
        logger.info(
            f"  [{config.exp_tag}] Fold {fold} | Epoch {epoch+1}/{config.epochs} | "
            f"loss={train_loss:.4f} | MCRMSE={val_mcrmse:.4f} | "
            f"lr={lr_now:.2e} | {elapsed:.0f}s"
        )

        if val_mcrmse < best_mcrmse:
            best_mcrmse = val_mcrmse
            best_epoch = epoch + 1
            patience_counter = 0
            ckpt_name = f"{config.exp_tag}_fold{fold}_best.pth"
            save_path = os.path.join(config.output_dir, ckpt_name)
            torch.save(model.state_dict(), save_path)
            logger.info(f"  ✅ Best MCRMSE={best_mcrmse:.4f} → saved {ckpt_name}")
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                logger.info(f"  ⏹ Early stop at epoch {epoch+1} (best={best_epoch})")
                break

    logger.info(f"  [{config.exp_tag}] Fold {fold} done | Best MCRMSE={best_mcrmse:.4f} (epoch {best_epoch})")
    return best_mcrmse


# %%  ==================== 7. 单实验执行函数 ====================

def run_single_experiment(exp_cfg: dict, df: pd.DataFrame) -> dict:
    """
    运行单个 backbone 规模的 5-Fold CV 训练。

    Args:
        exp_cfg: 实验配置 dict (覆盖 Config 默认值)
        df: 已完成分层划分 (含 fold 列) 的训练 DataFrame

    Returns:
        dict: {"exp_tag", "model_name", "fold_scores", "mean", "std", "total_time_min"}
    """
    # 1. 合成 Config
    config = Config()
    config = detect_paths(config)
    for k, v in exp_cfg.items():
        setattr(config, k, v)
    for k, v in SMOKE_OVERRIDES.items():
        setattr(config, k, v)

    seed_everything(config.seed)

    logger.info("")
    logger.info("#" * 60)
    logger.info(f"# 🚀 EXPERIMENT: [{config.exp_tag}]  model={config.model_name}")
    logger.info(f"#    lr={config.lr}  batch={config.batch_size}  accum={config.gradient_accumulation_steps}  "
                f"epochs={config.epochs}  folds={config.n_folds}")
    logger.info("#" * 60)

    # 2. 加载 tokenizer (每个实验独立, 因为 tokenizer 随 model_name 变)
    logger.info(f"  Loading tokenizer: {config.model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    except Exception as e:
        logger.warning(f"  Fast tokenizer 加载失败 ({e}), 回退到 slow tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=False)

    # 3. 5-Fold 循环
    fold_scores = []
    t0 = time.time()
    for fold in range(config.n_folds):
        fold_start = time.time()
        train_loader, val_loader = create_dataloaders(
            df, fold, tokenizer, config.max_length, config.batch_size, config.target_columns
        )
        model = FeedbackModel(
            model_name=config.model_name,
            pooling_type=config.pooling,
            num_targets=config.num_targets,
            hidden_dropout=config.hidden_dropout,
        )
        best_mcrmse = train_one_fold(model, train_loader, val_loader, config,
                                      fold=fold, device=device, logger=logger)
        fold_scores.append(best_mcrmse)
        logger.info(f"  [{config.exp_tag}] Fold {fold} elapsed: {(time.time()-fold_start)/60:.1f} min")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_time = time.time() - t0

    # 4. 结果汇总
    mean_score = float(np.mean(fold_scores))
    std_score = float(np.std(fold_scores))
    logger.info(f"\n{'─'*60}")
    logger.info(f"✅ [{config.exp_tag}] CV 完成")
    for i, s in enumerate(fold_scores):
        logger.info(f"     Fold {i}: {s:.4f}")
    logger.info(f"   ⭐ CV MCRMSE = {mean_score:.4f} ± {std_score:.4f}")
    logger.info(f"   总耗时: {total_time/60:.1f} min")
    logger.info(f"{'─'*60}")

    return {
        "exp_tag": config.exp_tag,
        "model_name": config.model_name,
        "lr": config.lr,
        "batch_size": config.batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "epochs": config.epochs,
        "n_folds": config.n_folds,
        "max_length": config.max_length,
        "fold_scores": fold_scores,
        "mean": mean_score,
        "std": std_score,
        "total_time_min": total_time / 60.0,
    }


# %%  ==================== 8. 主入口 ====================

def main():
    # 共享数据: 只做一次 tokenizer 无关的 fold 划分, 各实验都用同一套 fold
    base_cfg = Config()
    base_cfg = detect_paths(base_cfg)
    logger.info(f"📁 Data dir: {base_cfg.data_dir}")
    logger.info(f"📁 Output dir: {base_cfg.output_dir}")

    seed_everything(base_cfg.seed)
    df = pd.read_csv(base_cfg.train_csv)
    logger.info(f"训练数据: {df.shape[0]} 条")

    # 冒烟测试可能改了 n_folds, 以第一个实验的配置为准
    effective_folds = SMOKE_OVERRIDES.get("n_folds", base_cfg.n_folds)
    df = create_folds(df, effective_folds, base_cfg.seed, base_cfg.target_columns)
    logger.info(f"✅ {effective_folds}-Fold 分层划分完成")

    # 冒烟测试模式提示
    if SMOKE_OVERRIDES:
        logger.warning(f"🔬 SMOKE TEST MODE 启用, 覆盖配置: {SMOKE_OVERRIDES}")

    # 跑每个实验
    all_results = []
    grand_start = time.time()
    for exp_cfg in EXPERIMENTS:
        result = run_single_experiment(exp_cfg, df)
        all_results.append(result)

    grand_elapsed = time.time() - grand_start

    # 汇总结果到 CSV
    csv_path = os.path.join(base_cfg.output_dir, "exp_backbone_scale_results.csv")
    fieldnames = ["exp_tag", "model_name", "lr", "batch_size",
                  "gradient_accumulation_steps", "epochs", "n_folds", "max_length",
                  "cv_mean", "cv_std", "fold_scores", "total_time_min"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                "exp_tag": r["exp_tag"],
                "model_name": r["model_name"],
                "lr": r["lr"],
                "batch_size": r["batch_size"],
                "gradient_accumulation_steps": r["gradient_accumulation_steps"],
                "epochs": r["epochs"],
                "n_folds": r["n_folds"],
                "max_length": r["max_length"],
                "cv_mean": f"{r['mean']:.4f}",
                "cv_std": f"{r['std']:.4f}",
                "fold_scores": ";".join(f"{s:.4f}" for s in r["fold_scores"]),
                "total_time_min": f"{r['total_time_min']:.1f}",
            })

    # 打印最终对比表 (含 Stage 2 baseline 参考)
    logger.info("\n" + "=" * 70)
    logger.info("🏆 Backbone 规模对比实验 · 最终结果")
    logger.info("=" * 70)
    logger.info(f"{'tag':<10} {'model':<35} {'CV MCRMSE':<18} {'time(min)':<10}")
    logger.info("-" * 70)
    # Stage 2 基线参考值 (硬编码)
    logger.info(f"{'base*':<10} {'microsoft/deberta-v3-base':<35} {'0.5503 ± 0.0387':<18} {'~100':<10}")
    for r in all_results:
        logger.info(
            f"{r['exp_tag']:<10} {r['model_name']:<35} "
            f"{r['mean']:.4f} ± {r['std']:.4f}   "
            f"{r['total_time_min']:.1f}"
        )
    logger.info("-" * 70)
    logger.info(f"  * base 沿用 Stage 2 baseline 结果, 本次未重跑")
    logger.info(f"  总耗时 (本次 {len(EXPERIMENTS)} 个实验): {grand_elapsed/60:.1f} min")
    logger.info(f"  结果已保存: {csv_path}")
    logger.info("=" * 70)

    return all_results


if __name__ == "__main__":
    results = main()
