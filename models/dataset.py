import os
import glob
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    HAS_ALBUMENTATION = True
except ImportError:
    HAS_ALBUMENTATION = False
    import torchvision.transforms as T
    import torchvision.transforms.functional as TF

# ── 데이터셋별 폴더 구조 설정 ──────────────────────────────────────
DATASET_CONFIGS = {
    'Kvasir-SEG': {
        'images':   'Kvasir-SEG/images',
        'masks':    'Kvasir-SEG/masks',
        'img_ext':  '.jpg',
        'mask_ext': '.jpg',
    },
    'CVC-ClinicDB': {
        'images':   'CVC-ClinicDB/Original',
        'masks':    'CVC-ClinicDB/Ground Truth',
        'img_ext':  '.png',
        'mask_ext': '.png',
    },
    'CVC-ColonDB': {
        'images':   'CVC-ColonDB/images',
        'masks':    'CVC-ColonDB/masks',
        'img_ext':  '.png',
        'mask_ext': '.png',
    },
    'ETIS': {
        'images':   'ETIS-LaribPolypDB/Original',
        'masks':    'ETIS-LaribPolypDB/GroundTruth',
        'img_ext':  '.png',
        'mask_ext': '.png',
    },
    'Custom': {
        # 커스텀 데이터셋: config에서 직접 경로 지정
        'images':   'Custom/images',
        'masks':    'Custom/masks',
        'img_ext':  '.png',
        'mask_ext': '.png',
    },
}


def _build_transforms(image_size, augment):
    if HAS_ALBUMENTATION:
        if augment:
            return A.Compose([
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1,
                                   rotate_limit=45, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2,
                                           contrast_limit=0.2, p=0.3),
                A.GaussNoise(p=0.2),
                A.Normalize(mean=(0.485, 0.456, 0.406),
                            std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])
        else:
            return A.Compose([
                A.Resize(image_size, image_size),
                A.Normalize(mean=(0.485, 0.456, 0.406),
                            std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])
    return None   # torchvision fallback은 __getitem__에서 처리


class PolypDataset(Dataset):
    """
    폴립 이진 분할 데이터셋.

    Args:
        image_paths : 이미지 파일 경로 리스트
        mask_paths  : 마스크 파일 경로 리스트
        image_size  : 리사이즈 크기 (정사각형)
        augment     : 데이터 증강 여부
    """

    def __init__(self, image_paths, mask_paths, image_size=352, augment=False):
        assert len(image_paths) == len(mask_paths), "이미지·마스크 수 불일치"
        self.image_paths = image_paths
        self.mask_paths  = mask_paths
        self.image_size  = image_size
        self.augment     = augment
        self.transform   = _build_transforms(image_size, augment)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.image_paths[idx]).convert('RGB'))
        mask  = np.array(Image.open(self.mask_paths[idx]).convert('L'))
        mask  = (mask > 127).astype(np.float32)

        if self.transform is not None:  # albumentations
            out   = self.transform(image=image, mask=mask)
            image = out['image']                          # [3, H, W]
            mask  = out['mask'].unsqueeze(0).float()      # [1, H, W]
        else:                           # torchvision fallback
            image = Image.fromarray(image).resize((self.image_size, self.image_size))
            mask  = Image.fromarray((mask * 255).astype(np.uint8)).resize(
                        (self.image_size, self.image_size))
            image = T.ToTensor()(image)
            image = T.Normalize(mean=(0.485, 0.456, 0.406),
                                 std=(0.229, 0.224, 0.225))(image)
            mask  = torch.from_numpy(
                        np.array(mask, dtype=np.float32) / 255.0).unsqueeze(0)

        return image, mask


# ── DataLoader 생성 헬퍼 ──────────────────────────────────────────
def get_dataloaders(config):
    """
    config 딕셔너리를 받아 train / val / test DataLoader를 반환.

    필수 키: dataset, data_root, image_size, batch_size, num_workers
    선택 키: val_split(0.1), test_split(0.1), seed(42)
    """
    name       = config['dataset']
    data_root  = config['data_root']
    image_size = config['image_size']
    batch_size = config['batch_size']
    workers    = config['num_workers']
    val_split  = config.get('val_split',  0.1)
    test_split = config.get('test_split', 0.1)
    seed       = config.get('seed', 42)

    cfg      = DATASET_CONFIGS[name]
    img_dir  = os.path.join(data_root, cfg['images'])
    mask_dir = os.path.join(data_root, cfg['masks'])

    img_paths  = sorted(glob.glob(os.path.join(img_dir,  f'*{cfg["img_ext"]}')))
    mask_paths = sorted(glob.glob(os.path.join(mask_dir, f'*{cfg["mask_ext"]}')))

    if len(img_paths) == 0:
        raise FileNotFoundError(
            f"이미지를 찾을 수 없습니다: {img_dir}\n"
            f"data/ 폴더 안에 데이터셋을 배치해 주세요.\n"
            f"  예시) data/{cfg['images']}/image001{cfg['img_ext']}"
        )
    if len(img_paths) != len(mask_paths):
        raise ValueError(f"이미지 수({len(img_paths)}) ≠ 마스크 수({len(mask_paths)})")

    # 재현성을 위한 시드 고정 후 셔플
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(img_paths)).tolist()

    n       = len(indices)
    n_test  = max(1, int(n * test_split))
    n_val   = max(1, int(n * val_split))
    n_train = n - n_val - n_test

    train_idx = indices[:n_train]
    val_idx   = indices[n_train:n_train + n_val]
    test_idx  = indices[n_train + n_val:]

    def _pick(idx_list):
        return [img_paths[i] for i in idx_list], [mask_paths[i] for i in idx_list]

    train_imgs, train_masks = _pick(train_idx)
    val_imgs,   val_masks   = _pick(val_idx)
    test_imgs,  test_masks  = _pick(test_idx)

    train_ds = PolypDataset(train_imgs, train_masks, image_size, augment=True)
    val_ds   = PolypDataset(val_imgs,   val_masks,   image_size, augment=False)
    test_ds  = PolypDataset(test_imgs,  test_masks,  image_size, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=1,
                              shuffle=False, num_workers=0)

    print(f"데이터셋 로드 완료 [{name}]")
    print(f"  Train: {len(train_ds):4d}장 | Val: {len(val_ds):4d}장 | Test: {len(test_ds):4d}장")
    return train_loader, val_loader, test_loader
