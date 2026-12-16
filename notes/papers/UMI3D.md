# UMI3D: Robust 3D Generation on Unconstrained Multi-Image Inputs via Simultaneous Focus Cross-Attention Routing

> **논문 :** Qu et al., City University of Hong Kong, arXiv 2607.24298 (2026.07, preprint)  
> **한 줄 요약 :** 학습 없이(training-free) single-image 3D 생성 모델(TRELLIS.2)의 cross-attention만 바꿔서, 서로 일관되지 않은 여러 장의 이미지로 3D asset 생성. 각 voxel이 "가장 잘 설명해 주는 이미지 하나"만 보도록 routing하며, 어떤 이미지를 볼지는 cross-attention이 **global token(CLS + register)에 준 attention 비율**로 판단함

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig1.png" alt="논문 Fig. 1 : UMI3D의 task와 응용 (unconstrained multi-image 3D 생성, multi-view 생성 개선, crop 이미지로 local 개선, 3D morphing)" width="800">

## 목적

**문제 상황**
- 같은 물체를 찍은 여러 장의 이미지라도 실제로는 pose, occlusion, 스타일, 국소 detail, 조명이 서로 다름 → 논문은 이를 **unconstrained multi-image input**이라 부름 (예 : 여러 장의 컨셉 아트로 캐릭터 3D 만들기)
- 최근 3D foundation model(TRELLIS, TRELLIS.2, Direct3D-S2 등)은 single image에서는 품질이 좋지만, 이런 입력을 여러 장 넣으면 geometry 왜곡, 뭉개진 texture, 뒤섞인 색이 나옴

**기존 방법의 한계**

| 방식 | 예 | 문제 |
| :-- | :-- | :-- |
| multi-view로 학습된 모델 | Hunyuan3D, TripoSG | 시점·외관이 엄격하게 일관된 multi-view를 가정. 입력끼리 다르면 구조가 엉킴 |
| single-image 모델의 단순 확장 | TRELLIS, TRELLIS.2, Direct3D-S2의 multi-image 모드 | denoising step마다 조건 이미지를 번갈아 바꿈 → 조건이 step마다 흔들려(conditioning oscillation) detail 손실, 시점 간 불일치 |

**핵심 주장**
- 실패 원인은 모델 용량이 아니라, **single-image cross-attention 구조와 multi-image 상황의 불일치**
- multi-image 생성에서는 3D asset의 부위마다 다른 이미지에서 정보를 가져와야 하는데, 지금 구조에는 "각 voxel이 어떤 이미지를 믿어야 하는가"를 정하는 장치가 없음
- 그런데 cross-attention 안에 이미 그 신호가 있음 : voxel이 이미지의 local token을 얼마나 보는지가 "그 이미지가 이 voxel을 설명하는 정도"를 나타냄 → 외부 모델 없이 읽어낼 수 있음

**contribution**
1. **UMI3D** : backbone을 수정·재학습하지 않고 single-image 3D foundation model을 unconstrained multi-image 입력에 쓰게 하는 training-free framework
2. **VRS (Voxel Reference Score)** : 원래 cross-attention의 동작만으로 voxel–image 관련도를 추정하는 지표 (외부 matching, segmentation, correspondence 모델 불필요)
3. **SFC-Attn (Simultaneous Focus Cross-Attention)** : 한 denoising step 안에서 모든 이미지를 동시에 쓰되, voxel마다 VRS가 가장 높은 이미지 하나만 보게 하는 cross-attention
4. 시점·외관 불일치를 일부러 넣은 unconstrained multi-image 3D 생성 benchmark (40 case)

---

## method

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig2.png" alt="논문 Fig. 2 : UMI3D 개요 (a) 전체 pipeline (b) VRS (c) SFC-Attn" width="800">

**전체 흐름 (Fig. 2a)**
- frozen TRELLIS.2의 각 DiT block에서 cross-attention 자리만 SFC-Attn으로 교체. 학습 parameter 추가 없음
- 입력 이미지 `{I_k}`를 각각 DINOv3로 인코딩해 조건 token `{C_k}` 획득
- 각 block에서 ① 이미지마다 원래 cross-attention을 따로 돌려 voxel별 VRS 계산 → ② VRS로 voxel을 이미지별 group으로 나눔 → ③ group마다 해당 이미지와만 cross-attention → ④ 결과를 원래 voxel 위치로 되돌려 다음 layer(feed forward)로 전달

### 1. 배경 : TRELLIS 계열의 cross-attention 조건 주입 (Appendix A.2)

- voxel 기반 3D 생성은 2~3 stage (sparse structure → 세부 geometry → texture), 모두 rectified flow DiT
- 이미지 정보는 매 block의 cross-attention으로 들어감 : voxel token `Z`가 query, DINO 이미지 feature `c`가 key/value

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq10.png" alt="논문 Eq. (10)" width="300">

<sub>**Eq. 10** · voxel token `Z`에서 query, 이미지 feature `c`에서 key와 value를 만듦. `W_Q`, `W_K`, `W_V`는 학습된 projection.</sub>

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq11.png" alt="논문 Eq. (11)" width="330">

<sub>**Eq. 11** · voxel query와 이미지 token 사이의 표준 cross-attention. 이 출력으로 3D latent에 2D 이미지 정보가 들어감.</sub>

### 2. VRS (Voxel Reference Score)

**DINO token 구성**

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq1.png" alt="논문 Eq. (1)" width="280">

<sub>**Eq. 1** · 이미지 `I_k`의 DINO token sequence. CLS 1개, register `N_r`개, patch별 local token `N_l`개로 구성.</sub>

- `t_cls` (1개) + `t_reg` (register, DINOv3는 4개) = **global token** : 이미지 전체 정보를 요약
- `t_loc` : 이미지 patch에 공간적으로 대응하는 **local token**. 국소 외관과 미세 detail 담당

**Insight 1 : global token이 attention 대부분을 가져감**

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig3.png" alt="논문 Fig. 3 : TRELLIS.2와 Direct3D-S2의 cross-attention map과 top-10 token attention score. TRELLIS.2는 R2가 0.418" width="550">

- global token은 조건 sequence 중 극히 일부(5개 vs local 1,000개 이상)지만, voxel query는 attention 대부분을 global token에 줌
- TRELLIS.2에서는 **R2(두 번째 register) 하나가 0.418**로 압도적. Direct3D-S2는 R1이 0.140으로 1위
- 해석 : backbone은 물체 전체 구조와 외관을 판단할 때 주로 global token을 참고함

Table 2 : token 종류별 attention 비율 (괄호 = token 1개당 비율). 공식 TRELLIS repo 이미지 41장, voxel·head 평균 후 전체 denoising step에 걸쳐 누적

| 모델 (stage) | CLS | Register | Local |
| :-- | :-: | :-: | :-: |
| TRELLIS (Stage-2) | 0.0014 (0.0014) | 0.8105 (0.2026) | 0.1881 (0.0001) |
| Direct3D-S2 (Stage-2) | 0.0022 (0.0022) | 0.1541 (0.0385) | 0.8437 (0.0006) |
| TRELLIS.2 (Stage-2) | 0.0054 (0.0054) | 0.4835 (0.1209) | 0.5111 (0.0001) |
| **TRELLIS.2 (Stage-3, texture)** | 0.0050 (0.0050) | **0.5335 (0.1334)** | 0.4615 (0.0001) |

- TRELLIS는 register 4개가 전체 attention의 81%, local 1,369개가 19%
- CLS는 register보다는 적지만 token 1개당으로는 local보다 훨씬 큼 → CLS와 register를 묶어 global token으로 취급

**Insight 2 : 이미지에 직접 보이지 않는 voxel은 global token으로 후퇴(fall back)함**

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig4.png" alt="논문 Fig. 4 : global token을 비우거나 다른 이미지의 global token으로 바꿨을 때 reference 영역(보이는 쪽)과 non-reference 영역(안 보이는 쪽)의 변화" width="550">

- 직관 : 이미지 I_k에 잘 보이는 voxel은 위치가 맞는 local token에서 근거를 찾고, 안 보이는 voxel은 찾을 근거가 없으니 이미지 전체 의미를 담은 global token에 기댐
- 실험 (Fig. 4) : local token은 그대로 두고 global token만 다른 이미지(컴퓨터 사진)의 것으로 바꾸면
  - 보이는 영역(Reference Region, 앞면)은 거의 그대로
  - 안 보이는 영역(Non-Reference Region, 뒷면)은 크게 바뀜 (3행)
- 가운데 행(global token 없이 local token만)은 생성이 깨진 노이즈로 나옴. 본문에서는 이 행을 따로 설명하지 않음
- 결론 : global token이 "각 이미지가 3D 공간의 어느 부분을 얼마나 설명하는가"를 암묵적으로 담고 있음

**VRS 정의**

- voxel `v_i`가 이미지 `I_k`의 token에 준 attention (`AttnMap_{i,k}`는 길이 `L_k`, 이미지 `I_k`의 token 수)

<img src="../../docs/assets/papers/UMI3D/UMI3D_attnmap.png" alt="논문 Sec. 3.2 AttnMap 식" width="230">
- VRS = local token에 준 attention의 합 = 1 − global token에 준 attention의 합

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq2.png" alt="논문 Eq. (2)" width="430">

<sub>**Eq. 2** · VRS는 voxel `v_i`가 이미지 `I_k`의 local token에 준 attention의 합이며, 1에서 global token(CLS + register)에 준 attention을 뺀 값과 같음.</sub>

- 높으면 voxel이 이미지 I_k의 국소 근거에 잘 붙어 있음, 낮으면 전역 의미로 후퇴한 상태
- 같은 voxel에 대해 이미지별 VRS를 비교해 가장 신뢰할 만한 이미지를 고름

### 3. SFC-Attn (Simultaneous Focus Cross-Attention)

**① VRS 추정 branch**
- 이미지마다 원래 cross-attention을 그대로 한 번씩 돌림 (K개 병렬 pass). VRS 계산용이고 parameter는 건드리지 않음
- branch마다 조건 이미지만 다르고 denoising step, DiT block, voxel 위치, 가중치는 같으므로 branch 간 VRS 비교가 가능하다고 주장

**② VRS로 voxel 그룹 나누기 (hard assignment)**

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq3.png" alt="논문 Eq. (3)" width="180">

<sub>**Eq. 3** · voxel `v_i`의 대표 이미지 `κ(i)`는 VRS가 가장 큰 이미지.</sub>

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq4.png" alt="논문 Eq. (4)" width="280">

<sub>**Eq. 4** · 대표 이미지가 `k`인 voxel을 모아 group `G_k`를 만듦. K개 group은 서로 겹치지 않음.</sub>

**③ 3D KNN으로 정리**
- 3D에서 이웃한 voxel은 같은 표면이라 같은 이미지가 설명할 가능성이 높음
- voxel 좌표 기준 최근접 `K_nn`(= 10)개 이웃의 κ 중 최빈값으로 다시 배정

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq5.png" alt="논문 Eq. (5)" width="220">

<sub>**Eq. 5** · 3D 최근접 이웃 `N_K(i)`의 대표 이미지 중 최빈값으로 `κ(i)`를 다시 정함.</sub>

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq6.png" alt="논문 Eq. (6)" width="280">

<sub>**Eq. 6** · 다시 정한 `κ̃(i)`로 group `G̃_k`를 갱신.</sub>

- 효과 : (i) 개별 voxel의 noisy한 VRS 완화, (ii) 근거가 약한 애매한 voxel이 주변의 확실한 voxel을 따라가서 경계의 feature 불연속 감소

**④ VRS-guided attention**
- group `G̃_k`의 query만 모아 이미지 `I_k`의 key/value와 cross-attention

<img src="../../docs/assets/papers/UMI3D/UMI3D_eq7.png" alt="논문 Eq. (7)" width="350">

<sub>**Eq. 7** · group `G̃_k`의 query `Q_k`는 이미지 `I_k`의 key `K_k`, value `V_k`하고만 cross-attention함. `Z_k`는 group `G̃_k` voxel들의 갱신된 feature.</sub>

- group들은 서로 겹치지 않으므로 결과 `Z_k`를 원래 voxel 위치로 흩뿌려(scatter) 합치면 끝
- 결과적으로 **한 step 안에서 모든 이미지가 동시에 쓰이고**, 각 voxel은 자기를 가장 잘 설명하는 이미지 하나에만 집중 → step마다 조건을 바꾸는 방식의 흔들림 제거

### 4. 구현 세부 (Appendix A.3)

| 항목 | 설정 |
| :-- | :-- |
| backbone | TRELLIS.2-4B 공개 가중치, 1024³ |
| sparse structure stage | anchor 이미지(무작위 1장)만 조건으로 앞 75% step, 나머지 25% step에서 모든 cross-attention을 SFC-Attn으로 교체 (대략적인 형태는 안정적으로 유지하고 국소 geometry만 다듬기 위함) |
| shape, texture stage | 모든 cross-attention을 SFC-Attn으로 교체 |
| CFG | stage별 7.5 / 7.5 / 4.5 |
| step | stage당 12 step |
| 3D KNN | `K_nn` = 10 |
| GPU | RTX 4090 1장 |

- VRS를 attention head별로 계산하는지 평균하는지, 추가 branch로 인한 시간·메모리 증가는 본문에 없음

---

## 결과

**Benchmark (Appendix A.3.2)**
- Sketchfab 3D asset 40개(캐릭터, 동물, 일상 물체)를 겹침이 적은 2~4개 시점으로 렌더링
- Gemini Nano-Banana-Pro로 6개 축(동작, 스타일, 가림, 조명, 색, 국소 detail) 중 하나 이상을 편집해 의미는 같지만 외관이 다른 이미지로 만듦
- 2장 12 case, 3장 20 case, 4장 8 case. 원래 물체와 의미가 크게 달라진 이미지는 수동으로 제외

**지표 (Appendix A.4)**
- CLIP, DINO, LPIPS : 생성 asset에서 입력 이미지 시점과 가장 가까운 렌더링을 **수동으로** 골라 입력 이미지와 비교
- User study : 29명이 무작위 20 case에서 더 많은 시점의 렌더링을 보고 가장 좋은 결과 선택 (보이는 시점만 재는 이미지 지표의 한계 보완)

**정량 비교 (Table 1, 40 case)**

| 방법 | CLIP ↑ | DINO ↑ | LPIPS ↓ | User Study (%) ↑ |
| :-- | :-: | :-: | :-: | :-: |
| Tripo3D-3.0 (상용) | 85.97 | 71.76 | 0.3361 | 4.98 |
| Hunyuan3D-3.0 (상용) | 85.41 | 69.67 | 0.3408 | 7.75 |
| Step1X-3D | 85.52 | 69.01 | 0.3433 | 5.68 |
| TRELLIS | 85.60 | 70.44 | 0.3429 | 5.16 |
| TRELLIS.2 | 85.95 | 72.99 | 0.3413 | 15.86 |
| **UMI3D** | **86.42** | **74.62** | **0.3356** | **60.52** |

- 모든 입력이 같은 물체라 CLIP 차이는 작음 (2위 Tripo3D 대비 +0.45)
- DINO는 국소 detail에 민감 : TRELLIS.2 대비 +1.63
- User study에서 차이가 가장 큼 : 60.52%로 2위(TRELLIS.2)의 3.8배
- 정성 비교 (Fig. 5, 15) : multi-view 학습 모델(Tripo3D, Hunyuan3D)은 가림·pose 차이·의미 차이가 큰 입력에서 구조가 엉키고, single-image 모델의 단순 확장은 한 조건에 overfitting되거나 geometry·texture가 빠지거나 뭉개짐

**Ablation (Fig. 6)**

<img src="../../docs/assets/papers/UMI3D/UMI3D_fig6.png" alt="논문 Fig. 6 : ablation (a) baseline TRELLIS.2 (b) geometry routing 제거 (c) texture routing 제거 (d) 3D-KNN 제거 (e) UMI3D 전체" width="800">

| 조건 | 결과 |
| :-- | :-- |
| (b) geometry stage의 SFC-Attn 제거 | 구조 오류 (귤 캐릭터 얼굴). 구조가 틀리면 texture 정렬도 어려워져 뒤 stage까지 영향 |
| (c) texture stage의 SFC-Attn 제거 | texture가 뭉개짐 (개구리 앞면 색 불일치), detail 손실 (백조 눈) |
| (d) 3D-KNN 제거 | 국소적인 불일치. KNN이 routing 정확도를 높임 |

- ablation은 정성 결과만 있고 수치 없음

**VRS 검증 (Table 3, Fig. 7)**

| routing 방식 | CLIP ↑ | DINO ↑ | LPIPS ↓ |
| :-- | :-: | :-: | :-: |
| Baseline (TRELLIS.2) | 85.95 | 72.99 | 0.3413 |
| Random routing (voxel을 무작위 이미지에 배정) | 85.61 | 72.36 | 0.3423 |
| Opposite VRS routing (VRS가 가장 낮은 이미지에 배정) | 84.42 | 69.63 | 0.3439 |
| **VRS routing (UMI3D)** | **86.42** | **74.62** | **0.3356** |

- random routing은 baseline보다 약간 나쁨 : voxel–이미지 대응을 무시하면 오히려 손해
- opposite routing은 크게 나빠지고, 정성적으로는 입력 근거가 **뒤바뀜** (달 표면의 거친 면과 매끈한 면이 서로 바뀌고, 자동차의 불꽃 무늬와 서리 무늬가 반대로 칠해짐) → VRS가 실제 2D–3D 대응을 잡고 있다는 근거
- TRELLIS backbone에도 stage-2 cross-attention만 SFC-Attn으로 바꿔 적용 가능 (Appendix A.5, Fig. 12). random/opposite routing 경향도 같음

**응용 (Sec. 5, Appendix A.6)**
- Multi-view 생성 개선 : 일관된 multi-view 입력에서도 TRELLIS.2보다 geometry와 texture가 정확함 (Fig. 8)
- Single-view local 개선 : 원본 이미지 + 일부를 crop한 이미지를 함께 넣으면 crop 부위의 detail이 좋아짐 (Fig. 13)
- 3D morphing : argmax 대신 target 이미지 branch의 VRS 순서대로 target 조건을 받는 voxel 수를 늘림. sparse structure stage는 VRS 낮은 순(국소 부위부터), 이후 stage는 높은 순 (Fig. 9)

**한계**
- 구, 비슷한 면이 여러 개인 물체처럼 **대칭성이 강한 물체**에서 실패 (Fig. 14). 사전학습 모델의 암묵적인 2D–3D 정렬에 기대는데, 대칭 물체는 이 정렬 단서가 약해서 VRS routing이 불안정해짐
- benchmark가 40 case로 작고, 입력 이미지도 렌더링을 생성 모델로 편집해 만든 것 (실제 사진 모음이 아님)
- CLIP, DINO, LPIPS 계산용 시점을 수동으로 고름

---

## 우리 논문에서 참고할 거

### 1. 우리 global token 분석과 직접 겹치는 부분

같은 TRELLIS.2, 같은 DINOv3 token 구성(CLS 1 + register 4)에서 cross-attention의 global token 비중을 본 논문이라, 12/11~12/15 실험과 바로 비교됨.

| | UMI3D | 우리 (12/13~12/15 노트) |
| :-- | :-- | :-- |
| global token 비중 | TRELLIS.2 Stage-3(texture)에서 CLS 0.005 + register 0.534 ≈ 54% | ③에서 치아 token cross-attention의 약 63%가 전역 token 5개로 감 |
| 가장 많이 받는 token | **R2** (0.418, Fig. 3) | **세 번째 토큰** (= CLS 다음 두 번째 register = R2, 평균 58%) → 같은 token |
| global token을 없앴을 때 | Fig. 4 가운데 행 : global 없이 local만 쓰면 생성이 깨짐 | 짝수 block에서 R2만 막으면 깨짐(D), R1까지 함께 막거나 5개 다 막으면 정상(F). 30개 block 전부 막은 ③+도 깨지지는 않음(얼룩만 1.53 → 2.10) |
| global token의 역할 해석 | 보이지 않는 voxel이 기대는 "이미지 전체 의미". 보이는 영역은 local token이 결정 | 전체 이미지를 요약하므로, 부위 제한(③)을 걸어도 치아가 잇몸색을 보는 통로가 됨 |

- **12/13 노트 Q2의 "근거가 된 기존 방법 없음"에 대한 보충 근거** : UMI3D가 "TRELLIS.2 cross-attention에서 global token은 attention을 대부분 받고, 이미지 전체 의미를 전달한다"는 것을 보였으므로, 전역 token 차단의 동기를 설명할 때 인용 가능. 단, **block 단위로 고르는 근거는 여전히 아님** (UMI3D는 block을 구분하지 않고 모든 block의 cross-attention을 교체)
- Fig. 4 가운데 행과 우리 ③+ 결과가 다름 (논문은 깨짐, 우리는 정상). 논문은 비우는 방법(0 벡터인지 softmax에서 제외인지)과 적용 stage를 밝히지 않아 직접 비교 불가. 우리는 softmax에서 제외(mask)해 attention이 나머지 token으로 재분배되게 하고(12/14 노트), texture를 만드는 Material DiT에만 적용

### 2. VRS를 분석 도구로 쓰기

- VRS = 1 − (global token attention 합)은 우리 attention hook으로 바로 계산 가능. 학습·외부 모델 불필요
- **검증할 가설 1** : 침범이 일어나는 치아 token은 VRS가 낮은(= global token에 기대는) token인가?
  - 치아 token별 VRS를 block 16, 28에서 계산 → 침범 영역(색이 잇몸에 가까운 치아 표면)과 겹치는지 확인
  - 레퍼런스에 안 보이는 부위(설측, 어금니 뒤쪽)가 VRS가 낮고 침범도 많다면, Insight 2("안 보이는 voxel은 global token으로 후퇴")가 치아 mesh에서도 성립하는 것
- **검증할 가설 2** : 전역 token을 "모든 token에서 일괄 차단" 대신 **VRS가 높은 token(레퍼런스에 잘 보이는 부위)에서만 차단**하면, 침범은 줄이면서 짝수 15개 차단 때 나온 잇몸 albedo 밋밋해짐을 줄일 수 있는가? (안 보이는 부위는 global token으로 메우게 둠)

### 3. SFC-Attn 구조를 multi-reference로 확장

- 지금은 레퍼런스 1장 + 부위 라벨로 "치아는 치아 patch, 잇몸은 잇몸 patch"를 보게 함(③). UMI3D는 같은 구조를 "voxel group ↔ 이미지" 단위로 함
- **적용 아이디어** : 레퍼런스를 여러 장(예 : 구강 사진의 정면, 좌·우 측면, 상·하 교합면) 쓰는 경우, token을 이미지별 group으로 나눠 각 group이 한 이미지만 보게 함
  - group 나누는 기준 : UMI3D처럼 VRS argmax를 쓰거나, 우리는 vertex 라벨이 있으므로 "부위 라벨 × 해당 부위가 가장 잘 보이는 이미지"로 정할 수 있음
  - 구강 사진은 조명, 견인기, 거울 반사가 장마다 달라 논문이 말하는 unconstrained input에 해당
  - 경계 token 처리에는 3D KNN 최빈값 정리를 그대로 참고 가능 (경계에서 색이 튀는 문제 완화)
- training-free이고 TRELLIS.2 가중치를 그대로 쓰므로 지금 실험 코드에 붙이기 쉬움. 비용은 이미지 수만큼 cross-attention pass가 늘어남

### 4. 주의할 점

- **대칭·반복 구조에서 실패한다는 한계** : 치열은 비슷한 모양의 치아가 반복되고 좌우 대칭이라, VRS routing이 불안정할 수 있음. VRS로 group을 나눌 때는 vertex 라벨로 먼저 제약을 거는 쪽이 안전
- UMI3D의 attention 비율(Table 2)은 일반 물체 이미지 41장 평균이고 block 구분이 없음. 우리처럼 block 16, 28이 특별한지는 논문으로 알 수 없음
- ablation에 수치가 없고 benchmark가 작아서, VRS routing 효과의 크기는 우리 데이터에서 다시 재야 함
