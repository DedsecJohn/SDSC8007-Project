"""
=============================================================
Kaggle 实验脚本: small_mlp_head 多 seed 训练 (Plan B / 收尾阶段)
=============================================================
对应任务: 郝思涵 — 收尾 D1 · Plan B 多 seed ensemble

背景:
  Stage 3 已确定 #A 单模 winner = small_mlp_head
    backbone : deberta-v3-small  (44M)
    pooling  : mean
    head     : 2-layer MLP + Dropout 0.1
    seed=42  : CV 0.5025 ± 0.0234 / LB 0.462

收尾阶段为压缩 ensemble variance (LB 仍距 Top-5 0.433 有 0.029 gap),
按 Plan B 复用同一架构, 仅切换 seed, 训练若干份 5-fold checkpoint,
推理时对 (seed × fold) 简单平均, 期望:
  - 利用初始化 + dataloader shuffle 的随机性获得多样性
  - 不引入新 backbone, 不增加调参负担, 离 ddl 最稳

⚠️ Seed 42 的 5 个 checkpoint 已在 A-W35-3 训练好 (small_mlp_head_fold{k}_best.pth),
   本脚本默认 *不* 重复训练 seed=42, 只补 [2024, 7777] 两个新 seed 共 10 个模型,
   节省约 40 min (单 seed 5-Fold ≈ 40 min on T4)。

  如需从零重训全部三个 seed, 把 SEEDS 改成 [42, 2024, 7777] 即可。

Checkpoint 命名:
  small_mlp_head_seed{seed}_fold{k}_best.pth
  (seed=42 已有产物 small_mlp_head_fold{k}_best.pth, 由推理脚本兼容)

预估耗时 (T4 GPU): 单 seed 5-Fold ≈ 40 min → 2 个 seed ≈ 80 min, 3 个 seed ≈ 120 min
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


# %%  ==================== 1. 多 Seed 配置 ====================
# -------------------------------------------------------------
# ⭐ 多 seed 列表
# -------------------------------------------------------------
# 默认: 只跑 2 个新 seed, 复用已有 seed=42 checkpoint (省 40 min)
SEEDS: List[int] = [2024, 7777]

# 想从零重训全部三个 seed (覆盖 seed=42 不会冲突, 因命名带 _seed42_):
# SEEDS = [42, 2024, 7777]


# %%  ==================== 2. 实验配置 (与 A-W35-3 完全对齐) ====================
EXP_BASE = dict(
    exp_tag="small_mlp_head",
    model_name="microsoft/deberta-v3-small",
    pooling="mean",
    max_length=512,
    batch_size=16,
    gradient_accumulation_steps=1,
    lr=3e-5,
    head_type="mlp",
    head_dropout=0.1,
)

# 冒烟测试: 验证 1 epoch / 2 fold / 1 seed 全流程是否 OK
SMOKE_OVERRIDES = {}
# 取消注释以启用冒烟测试 (≈ 5 min):
# SMOKE_OVERRIDES = dict(
#     epochs=1,
#     n_folds=2,
#     max_length=128,
#     batch_size=4,
# )


# %%  ==================== 3. 配置类 ====================

@dataclass
class Config:
    data_dir: str = "./data"
    output_dir: str = "./output"

    model_name: str = "microsoft/deberta-v3-small"
    pooling: str = "mean"
    hidden_dropout: float = 0.0
    head_type: str = "mlp"
    head_dropout: float = 0.1

    max_length: int = 512
    n_folds: int = 5
    target_columns: List[str] = field(default_factory=lambda: [
        "cohesion", "syntax", "vocabulary",
        "phraseology", "grammar", "conventions"
    ])

    seed: int = 42
    epochs: int = 4
    batch_size: int = 16
    lr: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    use_amp: bool = True
    early_stopping_patience: int = 2
    gradient_accumulation_steps: int = 1

    exp_tag: str = "small_mlp_head"

    @property
    def train_csv(self):
        return os.path.join(self.data_dir, "train.csv")

    @property
    def num_targets(self):
        return len(self.target_columns)

    def __post_init__(self):
        os.makedirs(self.output_dir, exist_ok=True)


def detect_paths(cfg: Config):
    if os.path.exists("/kaggle/input/competitions/feedback-prize-english-language-learning"):
        cfg.data_dir = "/kaggle/input/competitions/feedback-prize-english-language-learning"
        cfg.output_dir = "/kaggle/working"
    elif os.path.exists("/kaggle/input/feedback-prize-english-language-learning"):
        cfg.data_dir = "/kaggle/input/feedback-prize-english-language-learning"
        cfg.output_dir = "/kaggle/working"
    elif os.path.exists("./data/train.csv"):
        cfg.data_dir = "./data"
        cfg.output_dir = "./output"
    elif os.path.exists("../data/train.csv"):
        cfg.data_dir = "../data"
        cfg.output_dir = "../output"
    os.makedirs(cfg.output_dir, exist_ok=True)
    return cfg


# %%  ==================== 4. 工具函数 ====================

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


def compute_mcrmse(y_true: np.ndarray, y_pred: np.ndarray):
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


def get_logger(name="exp_multiseed"):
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


logger = get_logger("exp_multiseed")
device = get_device()
logger.info(f"Device: {device}")


# %%  ==================== 5. 数据集 ====================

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
        encoded = self.tokenizer(
            self.texts[idx],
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
    """
    ⚠️ 关键: 5-Fold 划分使用 *固定* 的分层 seed (默认 42),
    不随 SEEDS 列表的 seed 改变, 否则不同 seed 的 OOF/LB 会因 fold 划分变化而失去可比性。
    """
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


# %%  ==================== 6. 模型 ====================

class MeanPooling(nn.Module):
    def forward(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_emb = torch.sum(last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        return sum_emb / sum_mask


def build_head(head_type: str, hidden_size: int, num_targets: int, dropout: float = 0.1):
    """与 notebooks/kaggle_exp_head.py 完全一致, 保证 state_dict key 互通"""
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
    else:
        raise ValueError(f"未知 head_type: {head_type}")


class FeedbackModel(nn.Module):
    def __init__(self, model_name, pooling_type="mean", num_targets=6,
                 hidden_dropout=0.0, head_type="mlp", head_dropout=0.1):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(
            model_name, config=self.config, torch_dtype=torch.float32
        )
        self.backbone = self.backbone.float()
        self.hidden_size = self.config.hidden_size
        self.pooling_type = pooling_type
        self.pooling = MeanPooling()  # Plan B 锁定 mean

        self.pre_head_dropout = nn.Dropout(hidden_dropout)
        self.head_type = head_type
        self.regression_head = build_head(head_type, self.hidden_size, num_targets, head_dropout)
        self._init_weights(self.regression_head)

    def _init_weights(self, module):
        for m in module.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        if last_hidden_state.device.type == "mps":
            last_hidden_state = last_hidden_state.float()
        pooled = self.pooling(last_hidden_state, attention_mask)
        pooled = self.pre_head_dropout(pooled)
        return self.regression_head(pooled)


# %%  ==================== 7. 训练框架 ====================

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


def train_one_fold(model, train_loader, val_loader, config, seed, fold=0,
                   device=None, logger=None):
    if device is None:
        device = get_device()
    if logger is None:
        logger = get_logger("train")

    model = model.to(device)
    if device.type == "cuda":
        model = model.float()

    accum_steps = max(1, config.gradient_accumulation_steps)
    optimizer = get_optimizer(model, config.lr, config.weight_decay)
    num_steps = (len(train_loader) * config.epochs + accum_steps - 1) // accum_steps
    scheduler = get_scheduler(optimizer, num_steps, config.warmup_ratio)
    scaler = GradScaler() if (config.use_amp and device.type == "cuda") else None

    best_mcrmse = float("inf")
    patience_counter = 0
    best_epoch = -1

    if fold == 0:
        head_params = sum(p.numel() for p in model.regression_head.parameters())
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"  🔧 head_type={config.head_type}, head_dropout={config.head_dropout}")
        logger.info(f"  🔧 regression_head 参数量: {head_params:,} ({head_params/total_params*100:.3f}%) "
                    f"| 总参数: {total_params:,}")

    logger.info(f"{'='*60}")
    logger.info(f"📂 [{config.exp_tag} seed={seed}] Fold {fold} | head={config.head_type}")
    logger.info(f"   train={len(train_loader.dataset)}, val={len(val_loader.dataset)}")
    logger.info(f"   epochs={config.epochs}, lr={config.lr}, bs={config.batch_size}, "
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
            f"  [seed={seed}] Fold {fold} | Epoch {epoch+1}/{config.epochs} | "
            f"loss={train_loss:.4f} | MCRMSE={val_mcrmse:.4f} | lr={lr_now:.2e} | {elapsed:.0f}s"
        )

        if not np.isfinite(val_mcrmse):
            logger.warning(f"  ⚠️ NaN at epoch {epoch+1}, skip")
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                logger.info(f"  ⏹ Early stop due to NaN (best={best_epoch})")
                break
            continue

        if val_mcrmse < best_mcrmse:
            best_mcrmse = val_mcrmse
            best_epoch = epoch + 1
            patience_counter = 0
            ckpt_name = f"{config.exp_tag}_seed{seed}_fold{fold}_best.pth"
            save_path = os.path.join(config.output_dir, ckpt_name)
            torch.save(model.state_dict(), save_path)
            logger.info(f"  ✅ Best MCRMSE={best_mcrmse:.4f} → saved {ckpt_name}")
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                logger.info(f"  ⏹ Early stop at epoch {epoch+1} (best={best_epoch})")
                break

    logger.info(f"  [seed={seed}] Fold {fold} done | Best MCRMSE={best_mcrmse:.4f} (epoch {best_epoch})")
    return best_mcrmse


# %%  ==================== 8. 单 seed 执行 ====================

def run_one_seed(seed: int, df_with_folds: pd.DataFrame, base_cfg_overrides: dict) -> dict:
    config = Config()
    config = detect_paths(config)
    for k, v in base_cfg_overrides.items():
        setattr(config, k, v)
    for k, v in SMOKE_OVERRIDES.items():
        setattr(config, k, v)
    config.seed = seed

    seed_everything(seed)

    eff_bs = config.batch_size * max(1, config.gradient_accumulation_steps)
    logger.info("")
    logger.info("#" * 60)
    logger.info(f"# 🎲 SEED = {seed}  ({config.exp_tag})")
    logger.info(f"#    model={config.model_name}  pooling={config.pooling}  head={config.head_type}")
    logger.info(f"#    batch={config.batch_size}  epochs={config.epochs}  folds={config.n_folds}")
    logger.info("#" * 60)

    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    except Exception as e:
        logger.warning(f"  Fast tokenizer 加载失败 ({e}), 回退 slow")
        tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=False)

    fold_scores = []
    t0 = time.time()
    for fold in range(config.n_folds):
        fold_start = time.time()
        train_loader, val_loader = create_dataloaders(
            df_with_folds, fold, tokenizer, config.max_length,
            config.batch_size, config.target_columns
        )
        model = FeedbackModel(
            model_name=config.model_name,
            pooling_type=config.pooling,
            num_targets=config.num_targets,
            hidden_dropout=config.hidden_dropout,
            head_type=config.head_type,
            head_dropout=config.head_dropout,
        )
        best_mcrmse = train_one_fold(model, train_loader, val_loader, config,
                                      seed=seed, fold=fold, device=device, logger=logger)
        fold_scores.append(best_mcrmse)
        logger.info(f"  [seed={seed}] Fold {fold} elapsed: {(time.time()-fold_start)/60:.1f} min")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_time = time.time() - t0
    mean_score = float(np.mean(fold_scores))
    std_score = float(np.std(fold_scores))

    logger.info(f"\n{'─'*60}")
    logger.info(f"✅ seed={seed} CV 完成")
    for i, s in enumerate(fold_scores):
        logger.info(f"     Fold {i}: {s:.4f}")
    logger.info(f"   ⭐ CV MCRMSE = {mean_score:.4f} ± {std_score:.4f}")
    logger.info(f"   总耗时: {total_time/60:.1f} min")
    logger.info(f"{'─'*60}")

    return {
        "seed": seed,
        "fold_scores": fold_scores,
        "mean": mean_score,
        "std": std_score,
        "total_time_min": total_time / 60.0,
    }


# %%  ==================== 9. 主入口 ====================

def main():
    base_cfg = Config()
    base_cfg = detect_paths(base_cfg)
    logger.info(f"📁 Data dir:   {base_cfg.data_dir}")
    logger.info(f"📁 Output dir: {base_cfg.output_dir}")

    # ⚠️ Fold 划分使用固定 seed=42 保证跨 seed 可比
    seed_everything(42)
    df = pd.read_csv(base_cfg.train_csv)
    logger.info(f"训练数据: {df.shape[0]} 条")

    effective_folds = SMOKE_OVERRIDES.get("n_folds", base_cfg.n_folds)
    df = create_folds(df, effective_folds, seed=42, target_columns=base_cfg.target_columns)
    logger.info(f"✅ {effective_folds}-Fold 分层划分完成 (固定 fold-split seed=42)")

    if SMOKE_OVERRIDES:
        logger.warning(f"🔬 SMOKE TEST MODE 启用, 覆盖配置: {SMOKE_OVERRIDES}")

    logger.info(f"\n🎯 计划训练 SEEDS={SEEDS}, 共 {len(SEEDS)*effective_folds} 个模型")

    all_results = []
    grand_start = time.time()
    for seed in SEEDS:
        result = run_one_seed(seed, df, EXP_BASE)
        all_results.append(result)

    grand_elapsed = time.time() - grand_start

    # 保存到 CSV
    csv_path = os.path.join(base_cfg.output_dir, "exp_multiseed_results.csv")
    fieldnames = ["seed", "cv_mean", "cv_std", "fold_scores", "total_time_min"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({
                "seed": r["seed"],
                "cv_mean": f"{r['mean']:.4f}",
                "cv_std": f"{r['std']:.4f}",
                "fold_scores": ";".join(f"{s:.4f}" for s in r["fold_scores"]),
                "total_time_min": f"{r['total_time_min']:.1f}",
            })

    logger.info("\n" + "=" * 80)
    logger.info("🏆 多 Seed 训练 · 最终结果 (Plan B)")
    logger.info("=" * 80)
    logger.info(f"{'seed':<8} {'CV MCRMSE':<22} {'time(min)':<10}")
    logger.info("-" * 80)
    # 参考: A-W35-3 seed=42 已知结果
    logger.info(f"{'42 (ref)':<8} {'0.5025 ± 0.0234':<22} {'~40':<10}  (已存在, 未重训)")
    for r in all_results:
        logger.info(
            f"{r['seed']:<8} {r['mean']:.4f} ± {r['std']:.4f}      {r['total_time_min']:.1f}"
        )
    logger.info("-" * 80)
    logger.info(f"  下一步: 把 output 中所有 small_mlp_head*_best.pth 打包为 Kaggle Dataset,")
    logger.info(f"         然后用 notebooks/kaggle_inference_ensemble.py 做多 seed × 5-fold 平均推理。")
    logger.info(f"  总耗时: {grand_elapsed/60:.1f} min")
    logger.info(f"  结果已保存: {csv_path}")
    logger.info("=" * 80)

    return all_results


if __name__ == "__main__":
    results = main()
