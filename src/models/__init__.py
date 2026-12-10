"""모델 레지스트리.

새 모델 추가 방법:
1. src/models/<이름>.py 에 STFTModel을 상속한 클래스를 만들고 estimate(spec)을 구현합니다.
   (파형 영역 모델이라면 forward가 복소 스펙트럼을 돌려주도록 하거나, enhance/forward를 재정의하세요.)
2. 아래 MODELS에 등록하고, configs/*.yaml의 model.name / model.kwargs로 선택합니다.
"""
from .base import STFTModel
from .crn import CRN
from .mask_cnn import MaskCNN
from .mpsenet import MPSENet
from .mpsenet_official import MPSENetOfficial
from .mossformergan import MossFormerGANSE
from .frcrn import FRCRNSE
from .zipenhancer import ZipEnhancerSE

MODELS = {
    "mask_cnn": MaskCNN,
    "crn": CRN,
    "mpsenet": MPSENet,
    "mpsenet_official": MPSENetOfficial,
    "mossformergan": MossFormerGANSE,
    "frcrn": FRCRNSE,
    "zipenhancer": ZipEnhancerSE,
}


def build_model(name: str, **kwargs) -> STFTModel:
    if name not in MODELS:
        raise KeyError(f"알 수 없는 모델 '{name}'. 사용 가능: {sorted(MODELS)}")
    return MODELS[name](**kwargs)
