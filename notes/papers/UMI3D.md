# UMI3D: Robust 3D Generation on Unconstrained Multi-Image Inputs via Simultaneous Focus Cross-Attention Routing

> **논문 :** Qu et al., City University of Hong Kong, arXiv 2607.24298 (2026.07, preprint)  
> **한 줄 요약 :** 이미지 한 장으로 3D를 만드는 모델(TRELLIS.2)을 재학습 없이 고쳐, 서로 조금씩 다른 여러 장의 이미지로 3D를 만들게 함. 3D의 각 부분이 "자기를 가장 잘 보여주는 이미지 하나"만 참고하도록 attention을 나눠 줌

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig1.png" alt="논문 Fig. 1 : UMI3D의 task와 응용" width="800">

<sub>**Fig. 1** · 왼쪽이 입력, 오른쪽이 생성된 3D. 1행이 논문의 주 task(외관이 서로 다른 여러 장 → 3D 하나), 2~4행은 같은 방법을 응용한 것(일관된 multi-view 입력의 품질 개선, 원본 + 일부를 확대 crop한 이미지로 국소 detail 개선, 두 물체 사이의 3D morphing).</sub>

## 목적

### 풀려는 문제

- 실제로 한 물체에 대해 모을 수 있는 이미지는 서로 일관되지 않음. 예를 들어 캐릭터 컨셉 아트 여러 장은 자세, 가려진 부분, 화풍, 세부 묘사, 조명이 장마다 다름. 논문은 이런 입력을 **unconstrained multi-image input**이라 부름
- 최근 3D 생성 모델(TRELLIS.2, Direct3D-S2 등)은 이미지 **한 장**으로 고품질 3D를 만들지만 한 장 입력용으로 설계됨. 이런 이미지를 여러 장 넣으면 형태가 뒤틀리고, 텍스처가 뭉개지고, 색이 뒤섞임

| 기존 방식 | 예 | 문제 |
| :-- | :-- | :-- |
| 여러 시점 이미지로 학습된 모델 | Hunyuan3D, Tripo3D | 같은 물체를 시점만 바꿔 찍은 일관된 이미지를 가정. 입력끼리 외관이 다르면 구조가 엉킴 |
| 한 장용 모델을 그대로 확장 | TRELLIS, TRELLIS.2, Direct3D-S2 | 노이즈 제거 step마다 조건 이미지를 번갈아 바꿈 → 모델이 step마다 다른 이미지를 따라가다 세부가 사라지고 시점 간 불일치가 생김 |

### 핵심 아이디어

- 3D의 부분마다 참고해야 할 이미지가 다름 (앞면은 정면 그림, 등은 뒷모습 그림). 그런데 기존 모델에는 "이 부분은 어느 이미지를 따를지" 정하는 장치가 없음
- 논문은 그 정보가 모델 내부 attention에 이미 들어 있다고 봄. 3D의 한 지점이 어떤 이미지의 **특정 위치(patch)를 강하게 보면 그 이미지에 직접 보이는 지점**이고, 이미지 전체 요약만 보면 그 이미지에 안 보이는 지점이라는 것
- 이 비율을 점수(**VRS**)로 만들어, 3D의 각 지점을 점수가 가장 높은 이미지 하나에 배정함(**SFC-Attn**). 모델 가중치는 그대로 두고 추론 때의 attention 계산만 바꿈 (training-free)

---

## 사전 지식 : TRELLIS.2가 이미지를 3D에 반영하는 방식

- **3D 표현** : 3D 공간을 격자로 나누고 물체 표면이 지나는 칸(voxel)만 남김. voxel 하나가 transformer의 token 하나
- **생성 과정** : 3단계로 생성. ① 대략적인 형태(어느 칸에 물체가 있는가) → ② 세부 형태 → ③ 텍스처. 단계마다 노이즈에서 시작해 여러 step에 걸쳐 노이즈를 제거하는 diffusion transformer(DiT, block 30개)를 씀
- **이미지 인코딩** : 입력 이미지를 DINOv3(사전학습된 이미지 encoder)로 token열로 바꿈 (Eq. 1)

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq1.png" alt="논문 Eq. (1)" width="280">

| token | 개수 | 담는 정보 |
| :-- | :-: | :-- |
| CLS | 1 | 이미지 전체 요약 |
| register | 4 | 전역 정보를 따로 저장하도록 추가된 token. 이미지 위치와 무관 |
| local (patch) | 수천 | 이미지를 작은 칸(patch)으로 나눈 각 칸의 국소 외관 |

  → 논문은 CLS와 register를 묶어 **global token**, patch token을 **local token**이라 부름

- **이미지 반영** : 모든 DiT block의 cross-attention에서 voxel token이 query, 이미지 token이 key/value가 됨 (Eq. 10, 11). 즉 voxel마다 "이미지의 어느 token을 얼마나 참고할지"를 attention 가중치로 정함

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq10.png" alt="논문 Eq. (10)" width="300">

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq11.png" alt="논문 Eq. (11)" width="330">

---

## method

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig2.png" alt="논문 Fig. 2 : UMI3D 개요" width="800">

<sub>**Fig. 2** · (a) 이미지 2장(C₁, C₂)이 들어올 때, 각 DiT block의 cross-attention을 이미지별로 돌려 점수(VRS₁, VRS₂)를 얻고, 원래 cross-attention 자리를 SFC-Attn으로 대체. (b) VRS : voxel의 attention 중 local token에 간 비율. (c) SFC-Attn : VRS로 voxel을 이미지별 그룹으로 나누고 3D 이웃으로 정리한 뒤, 그룹마다 해당 이미지와만 attention.</sub>

### 1. 두 가지 관찰

**관찰 1 : attention의 대부분이 global token 5개에 몰림**

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig3.png" alt="논문 Fig. 3 : cross-attention map과 top-10 token attention score" width="550">

<sub>**Fig. 3** · 왼쪽은 이미지 위치별 attention(진할수록 큼), 오른쪽은 attention을 가장 많이 받은 token 10개. TRELLIS.2(위)는 두 번째 register(R2) 하나가 0.418을 받고 나머지 token은 모두 0.02 이하.</sub>

Table 2 : token 종류별로 받은 attention 비율 (괄호 = token 1개당). 이미지 41장, 모든 voxel·head·step 평균

| 모델 (단계) | CLS | Register | Local |
| :-- | :-: | :-: | :-: |
| TRELLIS (2단계) | 0.0014 (0.0014) | 0.8105 (0.2026) | 0.1881 (0.0001) |
| Direct3D-S2 (2단계) | 0.0022 (0.0022) | 0.1541 (0.0385) | 0.8437 (0.0006) |
| TRELLIS.2 (2단계 : 세부 형태) | 0.0054 (0.0054) | 0.4835 (0.1209) | 0.5111 (0.0001) |
| **TRELLIS.2 (3단계 : 텍스처)** | 0.0050 (0.0050) | **0.5335 (0.1334)** | 0.4615 (0.0001) |

- token 1개당으로 보면 차이가 더 큼. TRELLIS.2 텍스처 단계에서 register 1개는 local token 1개의 약 1,300배를 받음 → 모델은 전체 구조와 외관을 주로 global token에서 읽음

**관찰 2 : 이미지에 안 보이는 부분은 global token에 기댐**

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig4.png" alt="논문 Fig. 4 : global token만 바꿨을 때 보이는 영역과 안 보이는 영역의 변화" width="550">

<sub>**Fig. 4** · local token은 모두 난쟁이 이미지의 것을 쓰고, global token만 바꿔서 생성. 1행 : 원래 global token(정상), 2행 : global token 없음, 3행 : 전혀 다른 이미지(컴퓨터)의 global token. 오른쪽 확대는 분홍 = 입력 이미지에 보이는 앞면, 빨강 = 안 보이는 뒷면.</sub>

- 3행에서 앞면은 거의 그대로인데 뒷면은 크게 바뀜 → 이미지에 보이는 부분은 local token이, 안 보이는 부분은 global token이 결정함
- 2행처럼 global token을 없애면 생성 자체가 깨짐 (본문에서 따로 설명하지 않음)

### 2. VRS (Voxel Reference Score) : 각 voxel이 각 이미지에 얼마나 직접 보이는가

두 관찰을 합치면, voxel이 이미지의 **local token에 attention을 많이 줄수록 그 이미지에 직접 보이는 voxel**임. 이를 점수로 정의함.

<img src="../../docs/assets/papers/UMI3D/UMI3D_attnmap.png" alt="논문 Sec. 3.2 AttnMap 식" width="230">

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq2.png" alt="논문 Eq. (2)" width="430">

- `AttnMap_{i,k}` : voxel `v_i`가 이미지 `I_k`의 각 token에 준 attention (합 = 1)
- **VRS_{i,k}** = local token에 준 attention의 합 = 1 − global token에 준 attention의 합. 0~1 사이이며, 높을수록 voxel `v_i`가 이미지 `I_k`에 잘 보임
- 외부 모델(이미지–3D 대응 찾기, segmentation) 없이 원래 모델의 attention만으로 계산

### 3. SFC-Attn (Simultaneous Focus Cross-Attention) : voxel마다 이미지 하나만 보게 함

모든 DiT block의 cross-attention을 아래 과정으로 바꿈. 3단계(대략적 형태, 세부 형태, 텍스처) 모두에 적용.

**① 이미지별 VRS 계산** : 이미지 K장 각각으로 원래 cross-attention을 한 번씩 돌려 voxel별 VRS를 얻음. 이미지만 다르고 나머지(step, block, voxel, 가중치)는 같으므로 이미지 간 점수 비교가 가능함  
**② 이미지 배정** : 각 voxel을 VRS가 가장 높은 이미지에 배정해 이미지별 그룹을 만듦  
**③ 3D 이웃으로 정리** : 가까운 voxel 10개가 배정받은 이미지 중 가장 많은 것으로 다시 배정 (Eq. 5, 6). 붙어 있는 voxel은 같은 표면이라 같은 이미지를 따르는 게 자연스러움. 점수가 튀는 voxel을 바로잡고, 어느 이미지에도 잘 안 보이는 voxel은 이웃을 따라가게 해서 그룹 경계의 끊김을 줄임  
**④ 그룹별 cross-attention** : 각 그룹은 배정된 이미지의 token하고만 cross-attention을 하고, 결과를 원래 voxel 자리에 넣음   

---

## 결과

**실험 설정**
- 이미지를 직접 모을 수 없어 benchmark를 만듦 : Sketchfab 3D 모델 40개를 서로 겹침이 적은 2~4개 시점에서 렌더링하고, 이미지 편집 모델(Nano-Banana-Pro)로 자세·화풍·가림·조명·색·세부를 바꿔 "같은 물체지만 외관이 다른" 입력을 만듦
- 비교 대상 : 상용 multi-view 모델(Tripo3D, Hunyuan3D)과 한 장용 모델의 단순 확장(Step1X-3D, TRELLIS, TRELLIS.2)
- 지표 : 생성된 3D를 입력 이미지와 같은 시점에서 렌더링해 입력과 비교. CLIP·DINO는 이미지 feature 유사도(높을수록 좋음, DINO가 세부에 더 민감), LPIPS는 사람이 느끼는 차이(낮을수록 좋음). 입력에 없는 시점은 이 지표로 못 재므로, 29명이 여러 시점 렌더링을 보고 가장 나은 결과를 고르는 user study를 함께 함

**정량 비교 (Table 1)**

| 방법 | CLIP ↑ | DINO ↑ | LPIPS ↓ | User Study (%) ↑ |
| :-- | :-: | :-: | :-: | :-: |
| Tripo3D-3.0 (상용) | 85.97 | 71.76 | 0.3361 | 4.98 |
| Hunyuan3D-3.0 (상용) | 85.41 | 69.67 | 0.3408 | 7.75 |
| Step1X-3D | 85.52 | 69.01 | 0.3433 | 5.68 |
| TRELLIS | 85.60 | 70.44 | 0.3429 | 5.16 |
| TRELLIS.2 | 85.95 | 72.99 | 0.3413 | 15.86 |
| **UMI3D** | **86.42** | **74.62** | **0.3356** | **60.52** |

- 모든 지표에서 최고. 같은 물체라 CLIP 차이는 작고, 세부를 보는 DINO는 TRELLIS.2 대비 +1.63. user study에서는 60.5%가 UMI3D를 골라 2위(TRELLIS.2)의 3.8배

**구성 요소별 효과 (Fig. 6, 정성 결과만)**

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig6.png" alt="논문 Fig. 6 : ablation" width="800">

<sub>**Fig. 6** · 맨 왼쪽 3열이 입력 이미지. (a) TRELLIS.2 그대로, (b) 형태 단계에서 SFC-Attn 제거, (c) 텍스처 단계에서 SFC-Attn 제거, (d) 3D 이웃 정리(③) 제거, (e) 전체.</sub>

- (b) 형태가 틀림 (귤 캐릭터 얼굴). 형태가 틀리면 텍스처도 맞추기 어려워짐
- (c) 텍스처가 뭉개지고 (개구리 앞면 색) 세부가 사라짐 (백조 눈)
- (d) 국소적으로 색·형태가 어긋남

**VRS가 정말 의미 있는가 (Table 3)** : 배정 기준만 바꿔 비교

| voxel → 이미지 배정 기준 | CLIP ↑ | DINO ↑ | LPIPS ↓ |
| :-- | :-: | :-: | :-: |
| 없음 (TRELLIS.2 그대로) | 85.95 | 72.99 | 0.3413 |
| 무작위 | 85.61 | 72.36 | 0.3423 |
| VRS가 가장 **낮은** 이미지 | 84.42 | 69.63 | 0.3439 |
| **VRS가 가장 높은 이미지 (UMI3D)** | **86.42** | **74.62** | **0.3356** |

- 무작위로 나누면 오히려 원래보다 나빠짐 → 나누는 것 자체가 아니라 VRS 기준이 효과의 원인
- VRS가 가장 낮은 이미지를 따르게 하면 입력과 정반대로 칠해짐 (달 표면의 거친 면과 매끈한 면, 자동차의 불꽃 무늬와 서리 무늬가 서로 바뀜) → VRS가 "어느 이미지에 어느 부분이 보이는지"를 실제로 잡고 있다는 근거
- TRELLIS에 적용해도 같은 경향 (Fig. 12)

**한계**
- 구나 비슷한 면이 반복되는 물체처럼 **대칭이 강한 물체**는 어느 이미지가 어느 부분을 보여주는지 구분하기 어려워 VRS 배정이 불안정해지고 생성이 실패함 (Fig. 14)
- benchmark가 40개로 작고, 입력이 실제 사진이 아니라 편집 모델로 만든 이미지임. 비교할 렌더링 시점도 수동으로 고름

---
