# UMI3D: Robust 3D Generation on Unconstrained Multi-Image Inputs via Simultaneous Focus Cross-Attention Routing

> **논문 :** Qu et al., City University of Hong Kong, arXiv 2607.24298 (2026.07, preprint)  
> **한 줄 요약 :** training-free. TRELLIS.2의 cross-attention만 바꿔, 서로 일관되지 않은 여러 장의 이미지로 3D asset 생성

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig1.png" alt="논문 Fig. 1 : UMI3D의 task와 응용 (unconstrained multi-image 3D 생성, multi-view 생성 개선, crop 이미지로 local 개선, 3D morphing)" width="800">

## 목적

- 같은 물체의 이미지라도 pose, occlusion, 스타일, 국소 detail, 조명이 서로 다름 (**unconstrained multi-image input**). single-image 3D 모델에 이런 이미지를 여러 장 넣으면 geometry 왜곡, 뭉개진 texture, 뒤섞인 색이 나옴

| 기존 방식 | 예 | 문제 |
| :-- | :-- | :-- |
| multi-view로 학습된 모델 | Hunyuan3D, TripoSG | 일관된 multi-view를 가정. 입력끼리 다르면 구조가 엉킴 |
| single-image 모델의 단순 확장 | TRELLIS, TRELLIS.2, Direct3D-S2 | denoising step마다 조건 이미지를 번갈아 바꿈 → 조건이 흔들려(conditioning oscillation) detail 손실, 시점 간 불일치 |

- **원인** : 모델 용량이 아니라 cross-attention 구조. 부위마다 다른 이미지를 참고해야 하는데, voxel이 어떤 이미지를 믿을지 정하는 장치가 없음
- **해결** : voxel이 각 이미지의 local token에 준 attention 비율(**VRS**)로 voxel마다 가장 잘 설명하는 이미지 하나를 고르고, 한 step 안에서 모든 이미지를 voxel별로 나눠 씀(**SFC-Attn**). 학습, 외부 matching·segmentation 모델 없음

---

## method

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig2.png" alt="논문 Fig. 2 : UMI3D 개요 (a) 전체 pipeline (b) VRS (c) SFC-Attn" width="800">

- frozen TRELLIS.2의 각 DiT block에서 cross-attention만 SFC-Attn으로 교체 (structure, shape, texture stage 모두)

### 1. 배경 : cross-attention 조건 주입

voxel token `Z`가 query, DINOv3 이미지 feature `c`가 key/value (Eq. 10, 11)

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq10.png" alt="논문 Eq. (10)" width="300">

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq11.png" alt="논문 Eq. (11)" width="330">

### 2. VRS (Voxel Reference Score)

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq1.png" alt="논문 Eq. (1)" width="280">

- **global token** = CLS 1개 + register 4개 : 이미지 전체 요약
- **local token** = patch별 token : 국소 외관과 detail

**Insight 1 : global token이 attention 대부분을 가져감**

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig3.png" alt="논문 Fig. 3 : TRELLIS.2와 Direct3D-S2의 cross-attention map과 top-10 token attention score. TRELLIS.2는 R2가 0.418" width="550">

- 5개뿐인 global token이 attention 대부분을 받음. TRELLIS.2는 **R2(두 번째 register) 하나가 0.418**

Table 2 : token 종류별 attention 비율 (괄호 = token 1개당), 이미지 41장 평균

| 모델 (stage) | CLS | Register | Local |
| :-- | :-: | :-: | :-: |
| TRELLIS (Stage-2) | 0.0014 (0.0014) | 0.8105 (0.2026) | 0.1881 (0.0001) |
| Direct3D-S2 (Stage-2) | 0.0022 (0.0022) | 0.1541 (0.0385) | 0.8437 (0.0006) |
| TRELLIS.2 (Stage-2) | 0.0054 (0.0054) | 0.4835 (0.1209) | 0.5111 (0.0001) |
| **TRELLIS.2 (Stage-3, texture)** | 0.0050 (0.0050) | **0.5335 (0.1334)** | 0.4615 (0.0001) |

- CLS는 register보다 적지만 token 1개당으로는 local보다 훨씬 큼 → CLS와 register를 묶어 global token으로 취급

**Insight 2 : 이미지에 안 보이는 voxel은 global token에 기댐**

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig4.png" alt="논문 Fig. 4 : global token을 비우거나 다른 이미지의 global token으로 바꿨을 때 reference 영역(보이는 쪽)과 non-reference 영역(안 보이는 쪽)의 변화" width="550">

- local token은 그대로 두고 global token만 다른 이미지(컴퓨터 사진) 것으로 바꾸면, 보이는 앞면은 거의 그대로이고 안 보이는 뒷면만 크게 바뀜 (3행)
- global token을 비우면 생성이 깨짐 (2행, 본문 설명 없음)

**VRS 정의**

<img src="../../docs/assets/papers/UMI3D/UMI3D_attnmap.png" alt="논문 Sec. 3.2 AttnMap 식" width="230">

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq2.png" alt="논문 Eq. (2)" width="430">

- VRS = local token에 준 attention 합 = 1 − global token에 준 attention 합. 높을수록 그 이미지에 직접 근거가 있는 voxel

### 3. SFC-Attn (Simultaneous Focus Cross-Attention)

**① VRS 계산** : 이미지마다 원래 cross-attention을 따로 돌림 (K개 병렬 pass). 조건 이미지만 다르고 step·block·voxel·가중치가 같으므로 branch 간 VRS 비교 가능

**② 배정** : voxel마다 VRS가 가장 큰 이미지로 group을 나눔 (Eq. 3, 4)

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq3.png" alt="논문 Eq. (3)" width="180">

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq4.png" alt="논문 Eq. (4)" width="280">

**③ 3D KNN 정리** : 최근접 10개 voxel이 고른 이미지의 최빈값으로 재배정 (Eq. 5, 6). 튀는 VRS를 완화하고, 근거가 약한 voxel이 이웃을 따라가 경계 불연속이 줄어듦

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq5.png" alt="논문 Eq. (5)" width="220">

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq6.png" alt="논문 Eq. (6)" width="280">

**④ group별 cross-attention** : 각 group은 배정된 이미지와만 attention하고, 결과를 원래 voxel 위치로 합침 (Eq. 7)

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq7.png" alt="논문 Eq. (7)" width="350">

→ step마다 조건을 바꾸지 않고, 한 step 안에서 모든 이미지를 voxel별로 나눠 사용

---

## 결과

**Benchmark·지표**
- Sketchfab asset 40개를 2~4개 시점으로 렌더링한 뒤, Nano-Banana-Pro로 동작·스타일·가림·조명·색·detail을 편집해 불일치 입력 생성
- CLIP·DINO·LPIPS는 입력 시점에 맞는 렌더링을 수동으로 골라 비교. user study는 29명, 20 case

**정량 비교 (Table 1)**

| 방법 | CLIP ↑ | DINO ↑ | LPIPS ↓ | User Study (%) ↑ |
| :-- | :-: | :-: | :-: | :-: |
| Tripo3D-3.0 (상용) | 85.97 | 71.76 | 0.3361 | 4.98 |
| Hunyuan3D-3.0 (상용) | 85.41 | 69.67 | 0.3408 | 7.75 |
| Step1X-3D | 85.52 | 69.01 | 0.3433 | 5.68 |
| TRELLIS | 85.60 | 70.44 | 0.3429 | 5.16 |
| TRELLIS.2 | 85.95 | 72.99 | 0.3413 | 15.86 |
| **UMI3D** | **86.42** | **74.62** | **0.3356** | **60.52** |

- 같은 물체라 CLIP 차이는 작음. DINO는 TRELLIS.2 대비 +1.63, user study는 2위의 3.8배
- 정성 비교 : multi-view 학습 모델은 입력이 다르면 구조가 엉키고, single-image 확장은 한 이미지에 overfitting되거나 뭉개짐

**Ablation (Fig. 6, 정성 결과만)**

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig6.png" alt="논문 Fig. 6 : ablation (a) baseline TRELLIS.2 (b) geometry routing 제거 (c) texture routing 제거 (d) 3D-KNN 제거 (e) UMI3D 전체" width="800">

| 제거 | 결과 |
| :-- | :-- |
| (b) geometry stage SFC-Attn | 구조 오류 (귤 캐릭터 얼굴). texture 정렬까지 영향 |
| (c) texture stage SFC-Attn | texture 뭉개짐 (개구리 앞면), detail 손실 (백조 눈) |
| (d) 3D-KNN | 국소 불일치 |

**VRS 검증 (Table 3)**

| routing | CLIP ↑ | DINO ↑ | LPIPS ↓ |
| :-- | :-: | :-: | :-: |
| Baseline (TRELLIS.2) | 85.95 | 72.99 | 0.3413 |
| Random (무작위 이미지) | 85.61 | 72.36 | 0.3423 |
| Opposite (VRS 최소 이미지) | 84.42 | 69.63 | 0.3439 |
| **VRS (UMI3D)** | **86.42** | **74.62** | **0.3356** |

- random은 baseline보다 약간 나쁨. opposite는 크게 나쁘고 입력 근거가 뒤바뀜 (달 표면의 거친 면과 매끈한 면, 자동차의 불꽃과 서리 무늬가 반대로 칠해짐) → VRS가 실제 2D–3D 대응을 잡고 있다는 근거
- TRELLIS backbone에도 적용 가능 (Fig. 12)

**응용** : 일관된 multi-view 입력의 품질 개선, 원본 + crop 이미지로 국소 detail 개선, VRS 순서대로 target 조건 voxel을 늘리는 3D morphing

**한계**
- 대칭이 강한 물체(구, 비슷한 면이 반복되는 물체)는 2D–3D 정렬 단서가 약해 routing이 실패 (Fig. 14)
- benchmark 40 case, 입력은 편집으로 만든 이미지, 평가 시점은 수동 선택

---

## 우리 논문에서 참고할 거

### 1. 우리 global token 분석과 겹치는 부분

| | UMI3D | 우리 (12/13~12/15 노트) |
| :-- | :-- | :-- |
| global token 비중 | TRELLIS.2 texture stage에서 약 54% | ③에서 치아 token cross-attention의 약 63% |
| 가장 많이 받는 token | **R2** (0.418) | **세 번째 토큰** = R2 (평균 58%) → 같은 token |
| global token을 없앴을 때 | 비우면 생성이 깨짐 (Fig. 4) | 짝수 block에서 R2만 막으면 깨짐(D), R1도 함께 막거나 5개 다 막으면 정상(F). 30개 block 전부 막은 ③+도 정상(얼룩만 1.53 → 2.10) |
| 역할 해석 | 안 보이는 voxel이 기대는 이미지 전체 의미 | 부위 제한(③)을 걸어도 치아가 잇몸색을 보는 통로 |

- **12/13 노트 Q2 "근거가 된 기존 방법 없음"** → global token 차단의 동기로 인용 가능. 단, block 선택의 근거는 아님 (UMI3D는 모든 block을 교체)
- **깨짐 여부가 다른 이유는 비교 불가** : 논문은 비우는 방식과 적용 stage를 밝히지 않음. 우리는 softmax에서 제외(mask)하고 Material DiT에만 적용

### 2. VRS로 검증할 가설

- VRS는 지금 attention hook으로 바로 계산 가능
- **가설 1** : 침범이 일어나는 치아 token은 VRS가 낮은 token인가? block 16, 28에서 치아 token별 VRS와 침범 영역을 비교. 레퍼런스에 안 보이는 부위(설측, 어금니 뒤)에 침범이 몰리면 Insight 2가 치아에서도 성립
- **가설 2** : VRS가 높은(잘 보이는) token에서만 global token을 막으면, 침범은 줄이면서 짝수 15개 차단에서 생긴 잇몸 albedo 밋밋해짐을 줄일 수 있는가?

### 3. 여러 장 레퍼런스로 확장

- 구강 사진 여러 장(정면, 좌·우 측면, 상·하 교합면)은 조명, 견인기, 거울 반사가 달라 unconstrained input에 해당
- token을 이미지별 group으로 나눔. 기준은 VRS argmax 또는 "부위 라벨 × 그 부위가 가장 잘 보이는 이미지". 경계 token은 3D KNN 최빈값 방식 참고
- training-free라 지금 코드에 붙이기 쉬움. 비용은 이미지 수만큼 cross-attention pass 증가

### 4. 주의할 점

- 치열은 반복·대칭 구조라 VRS routing이 불안정할 수 있음 → vertex 라벨로 먼저 제약
- Table 2는 일반 물체 이미지 41장 평균이고 block 구분 없음 → block 16, 28의 특수성은 알 수 없음
- ablation 수치가 없고 benchmark가 작음 → 효과 크기는 우리 데이터로 다시 재야 함
