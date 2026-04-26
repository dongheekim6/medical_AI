"""
모델 레지스트리
───────────────
새 모델을 추가할 때는:
  1. models/<ModelName>/<model_file>.py 에 모델 클래스 작성
  2. 아래 _REGISTRY 딕셔너리에 항목 추가
"""

import importlib.util
import os
import sys


def _load(module_name, rel_path):
    """models/ 기준 상대 경로의 파일을 동적으로 임포트."""
    base = os.path.dirname(__file__)
    path = os.path.join(base, rel_path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ── 모델 파일 로드 ────────────────────────────────────────────────
_unet = _load('unet', os.path.join('U-Net', 'unet.py'))

# ── 레지스트리: 이름 → 클래스 ──────────────────────────────────────
# 새 모델 추가 시 여기에 한 줄만 추가하면 됩니다.
_REGISTRY = {
    'UNet': _unet.UNet,
    # 'DwarfNet': _load('dwarfnet', 'DwarfNet/dwarfnet.py').DwarfNet,
    # 'PraNet':   _load('pranet',   'PraNet/pranet.py').PraNet,
}


def get_model(name: str, **kwargs):
    """
    모델 이름으로 인스턴스 생성.

    Args:
        name   : 모델 이름 (예: 'UNet')
        kwargs : 모델 생성자에 전달할 인수
    Returns:
        nn.Module 인스턴스
    """
    if name not in _REGISTRY:
        raise KeyError(
            f"'{name}' 모델을 찾을 수 없습니다.\n"
            f"사용 가능한 모델: {list_models()}"
        )
    return _REGISTRY[name](**kwargs)


def list_models():
    """등록된 모델 이름 목록 반환."""
    return sorted(_REGISTRY.keys())
