"""
통합 트레이너 모듈
─────────────────
어떤 모델이든 동일한 인터페이스로 학습·평가할 수 있는 Trainer 클래스와
Loss, Metric, 시각화 함수를 포함합니다.
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as sched
import matplotlib.pyplot as plt
from tqdm import tqdm


# ══════════════════════════════════════════════════════════════════
# Loss Functions
# ══════════════════════════════════════════════════════════════════

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred   = torch.sigmoid(pred).view(-1)
        target = target.view(-1)
        inter  = (pred * target).sum()
        return 1 - (2 * inter + self.smooth) / (pred.sum() + target.sum() + self.smooth)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        bce   = nn.functional.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt    = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


class FocalDiceLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.focal = FocalLoss(alpha, gamma)
        self.dice  = DiceLoss()

    def forward(self, pred, target):
        return self.focal(pred, target) + self.dice(pred, target)


LOSS_MAP = {
    'bce':        nn.BCEWithLogitsLoss(),
    'dice':       DiceLoss(),
    'focal':      FocalLoss(),
    'focal_dice': FocalDiceLoss(),
}


# ══════════════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════════════

def compute_metrics(pred_logits, target, threshold=0.5):
    """
    Dice, IoU, Precision, Recall 계산.
    pred_logits : raw logits [B,1,H,W]
    target      : binary mask [B,1,H,W]
    """
    pred   = (torch.sigmoid(pred_logits) > threshold).float().view(-1)
    target = target.view(-1)

    tp = (pred * target).sum().item()
    fp = (pred * (1 - target)).sum().item()
    fn = ((1 - pred) * target).sum().item()

    eps = 1e-7
    return {
        'dice':      (2 * tp + eps) / (2 * tp + fp + fn + eps),
        'iou':       (tp + eps)     / (tp + fp + fn + eps),
        'precision': (tp + eps)     / (tp + fp + eps),
        'recall':    (tp + eps)     / (tp + fn + eps),
    }


def _avg_metrics(metrics_list):
    keys = metrics_list[0].keys()
    return {k: np.mean([m[k] for m in metrics_list]) for k in keys}


# ══════════════════════════════════════════════════════════════════
# Trainer
# ══════════════════════════════════════════════════════════════════

class Trainer:
    """
    모델에 무관한 통합 학습기.

    사용 예시:
        trainer = Trainer(model, config, train_loader, val_loader)
        history = trainer.train()
        trainer.plot_history()
    """

    def __init__(self, model, config, train_loader, val_loader):
        self.config       = config
        self.device       = torch.device(
            config['device'] if torch.cuda.is_available() else 'cpu')
        self.model        = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader   = val_loader

        self.criterion    = LOSS_MAP[config['loss']]
        self.optimizer    = self._build_optimizer()
        self.scheduler    = self._build_scheduler()

        os.makedirs(config['save_dir'], exist_ok=True)
        self.best_dice         = 0.0
        self.early_stop_count  = 0
        self.history = {
            'train_loss': [], 'val_loss': [],
            'val_dice':   [], 'val_iou':  [],
        }

    # ── 빌더 ────────────────────────────────────────────────────
    def _build_optimizer(self):
        lr, wd = self.config['learning_rate'], self.config['weight_decay']
        name   = self.config['optimizer'].lower()
        if   name == 'adam':   return optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        elif name == 'adamw':  return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        elif name == 'sgd':    return optim.SGD(self.model.parameters(),   lr=lr,
                                                 momentum=0.9, weight_decay=wd)
        raise ValueError(f"알 수 없는 optimizer: {name}")

    def _build_scheduler(self):
        name = self.config['scheduler'].lower()
        if   name == 'cosine': return sched.CosineAnnealingLR(
                                        self.optimizer, T_max=self.config['epochs'])
        elif name == 'step':   return sched.StepLR(
                                        self.optimizer, step_size=30, gamma=0.1)
        elif name == 'none':   return None
        raise ValueError(f"알 수 없는 scheduler: {name}")

    # ── 체크포인트 ───────────────────────────────────────────────
    def _ckpt_path(self):
        return os.path.join(
            self.config['save_dir'],
            f"best_{self.config['model']}_{self.config['dataset']}.pth"
        )

    def save_checkpoint(self, epoch, metrics):
        torch.save({
            'epoch':            epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state':  self.optimizer.state_dict(),
            'best_dice':        self.best_dice,
            'metrics':          metrics,
            'config':           self.config,
        }, self._ckpt_path())

    def load_best(self):
        ckpt = torch.load(self._ckpt_path(), map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        print(f"Best 모델 로드 완료 (epoch {ckpt['epoch']}, "
              f"dice {ckpt['metrics']['dice']:.4f})")

    # ── 에폭 ────────────────────────────────────────────────────
    def _train_epoch(self):
        self.model.train()
        losses = []
        for images, masks in tqdm(self.train_loader, desc='  Train', leave=False):
            images, masks = images.to(self.device), masks.to(self.device)
            self.optimizer.zero_grad()
            out  = self.model(images)
            loss = self.criterion(out, masks)
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())
        return float(np.mean(losses))

    @torch.no_grad()
    def _val_epoch(self):
        self.model.eval()
        losses, mlist = [], []
        for images, masks in tqdm(self.val_loader, desc='  Val  ', leave=False):
            images, masks = images.to(self.device), masks.to(self.device)
            out  = self.model(images)
            loss = self.criterion(out, masks)
            losses.append(loss.item())
            mlist.append(compute_metrics(out, masks))
        return float(np.mean(losses)), _avg_metrics(mlist)

    # ── 메인 학습 루프 ───────────────────────────────────────────
    def train(self):
        print(f"\n{'═'*60}")
        print(f"  모델     : {self.config['model']}")
        print(f"  데이터셋 : {self.config['dataset']}")
        print(f"  디바이스 : {self.device}")
        print(f"  에폭     : {self.config['epochs']}")
        print(f"  배치     : {self.config['batch_size']}")
        print(f"  LR       : {self.config['learning_rate']}")
        print(f"  손실함수 : {self.config['loss']}")
        print(f"{'═'*60}\n")

        patience = self.config.get('early_stopping', 0)

        for epoch in range(1, self.config['epochs'] + 1):
            t0 = time.time()
            train_loss          = self._train_epoch()
            val_loss, metrics   = self._val_epoch()

            if self.scheduler:
                self.scheduler.step()

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_dice'].append(metrics['dice'])
            self.history['val_iou'].append(metrics['iou'])

            elapsed = time.time() - t0
            print(f"[{epoch:3d}/{self.config['epochs']}] "
                  f"Loss {train_loss:.4f}→{val_loss:.4f} | "
                  f"Dice {metrics['dice']:.4f} | "
                  f"IoU {metrics['iou']:.4f} | "
                  f"{elapsed:.1f}s", end='')

            if metrics['dice'] > self.best_dice:
                self.best_dice        = metrics['dice']
                self.early_stop_count = 0
                self.save_checkpoint(epoch, metrics)
                print('  ✓ saved')
            else:
                self.early_stop_count += 1
                print()
                if patience > 0 and self.early_stop_count >= patience:
                    print(f"\n  Early stopping (epoch {epoch})")
                    break

        print(f"\n학습 완료 — Best Val Dice: {self.best_dice:.4f}")
        return self.history

    # ── 시각화 ──────────────────────────────────────────────────
    def plot_history(self):
        h = self.history
        if not h['train_loss']:
            print("학습 기록이 없습니다.")
            return

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        fig.suptitle(f"{self.config['model']} — {self.config['dataset']}", fontsize=13)

        axes[0].plot(h['train_loss'], label='Train')
        axes[0].plot(h['val_loss'],   label='Val')
        axes[0].set_title('Loss'); axes[0].set_xlabel('Epoch')
        axes[0].legend(); axes[0].grid(True)

        axes[1].plot(h['val_dice'], color='steelblue', label='Val Dice')
        axes[1].set_title('Dice'); axes[1].set_xlabel('Epoch')
        axes[1].legend(); axes[1].grid(True)

        axes[2].plot(h['val_iou'], color='darkorange', label='Val IoU')
        axes[2].set_title('IoU'); axes[2].set_xlabel('Epoch')
        axes[2].legend(); axes[2].grid(True)

        plt.tight_layout()
        plt.show()


# ══════════════════════════════════════════════════════════════════
# 테스트 셋 평가
# ══════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model, test_loader, device, threshold=0.5):
    """
    테스트 DataLoader로 최종 성능 평가.
    Returns: dict with dice, iou, precision, recall
    """
    model.eval()
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model  = model.to(device)
    mlist  = []

    for images, masks in tqdm(test_loader, desc='Evaluating'):
        images, masks = images.to(device), masks.to(device)
        out = model(images)
        mlist.append(compute_metrics(out, masks, threshold))

    results = _avg_metrics(mlist)
    print("\n[ 테스트 결과 ]")
    for k, v in results.items():
        print(f"  {k:10s}: {v:.4f}")
    return results


# ══════════════════════════════════════════════════════════════════
# 예측 시각화
# ══════════════════════════════════════════════════════════════════

@torch.no_grad()
def visualize_predictions(model, test_loader, device, n_samples=4, threshold=0.5):
    """
    테스트 이미지, 정답 마스크, 예측 마스크를 나란히 시각화.
    """
    model.eval()
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model  = model.to(device)

    images_list, masks_list, preds_list = [], [], []
    for images, masks in test_loader:
        out   = torch.sigmoid(model(images.to(device))).cpu()
        preds = (out > threshold).float()
        images_list.append(images)
        masks_list.append(masks)
        preds_list.append(preds)
        if sum(len(x) for x in images_list) >= n_samples:
            break

    images_all = torch.cat(images_list)[:n_samples]
    masks_all  = torch.cat(masks_list)[:n_samples]
    preds_all  = torch.cat(preds_list)[:n_samples]

    # 정규화 역변환 (ImageNet mean/std)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    imgs_denorm = (images_all * std + mean).clamp(0, 1)

    fig, axes = plt.subplots(n_samples, 3, figsize=(9, 3 * n_samples))
    if n_samples == 1:
        axes = [axes]

    cols = ['입력 이미지', '정답 마스크', '예측 마스크']
    for col, title in enumerate(cols):
        axes[0][col].set_title(title, fontsize=11)

    for i in range(n_samples):
        axes[i][0].imshow(imgs_denorm[i].permute(1, 2, 0).numpy())
        axes[i][1].imshow(masks_all[i, 0].numpy(), cmap='gray')
        axes[i][2].imshow(preds_all[i, 0].numpy(), cmap='gray')
        for ax in axes[i]:
            ax.axis('off')

    plt.tight_layout()
    plt.show()
