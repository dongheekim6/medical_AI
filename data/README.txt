================================================================
데이터 폴더 구조 안내
================================================================

아래 구조에 맞게 데이터셋을 배치하세요.

data/
├── Kvasir-SEG/
│   ├── images/       ← 폴립 이미지 (*.jpg)
│   └── masks/        ← 이진 마스크 (*.jpg)
│
├── CVC-ClinicDB/
│   ├── Original/          ← 폴립 이미지 (*.png)
│   └── Ground Truth/      ← 이진 마스크 (*.png)
│
├── CVC-ColonDB/
│   ├── images/       ← 폴립 이미지 (*.png)
│   └── masks/        ← 이진 마스크 (*.png)
│
├── ETIS-LaribPolypDB/
│   ├── Original/     ← 폴립 이미지 (*.png)
│   └── GroundTruth/  ← 이진 마스크 (*.png)
│
└── Custom/           ← 커스텀 데이터셋 (config에서 'Custom' 선택 시)
    ├── images/       ← 이미지 (*.png)
    └── masks/        ← 마스크 (*.png)

================================================================
데이터셋 다운로드 링크
================================================================
- Kvasir-SEG      : https://datasets.simula.no/kvasir-seg/
- CVC-ClinicDB    : https://polyp.grand-challenge.org/CVCClinicDB/
- CVC-ColonDB     : https://www.dropbox.com/sh/p6end1wfn1mfr8u/AABUzJsX_Gz0K4RaDHQJZ9Nwa
- ETIS-Larib      : https://polyp.grand-challenge.org/EtisLarib/
================================================================
