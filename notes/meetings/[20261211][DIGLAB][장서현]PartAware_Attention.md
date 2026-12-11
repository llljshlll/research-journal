# 치아·잇몸 부위별 attention 제한

## 요약

**치아 mesh의 vertex 라벨과 레퍼런스 이미지의 라벨을 이용해, 치아는 치아를, 잇몸은 잇몸을 참고하며 텍스처를 생성하게 함.**

| 바꾸는 것 | 그대로 두는 것 |
| :-- | :-- |
| Material DiT의 self-attention과 cross-attention에서 "볼 수 있는 대상" | 모델 가중치, 입력 mesh와 레퍼런스 이미지 |

CaliTex의 파트별로 self, cross attention 연결을 제한하는 방식만 가져오고, CaliTex의 학습은 적용하지 않음.

### 결론

**치아에 잇몸색이 칠해지는 문제를, 재학습 없이 크게 줄임.**

- **방법** : cross-attention에서 치아는 레퍼런스의 치아만, 잇몸은 잇몸만 참고하게 함. 또 짝수 번째 block(15개)에서는 이미지 전체를 요약한 토큰(CLS)도 참고하지 못하게 함

| | 지금의 TRELLIS.2 | **③+ 짝수** |
| :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/55fb5262-bf32-421c-a705-0fd6c9f8a373" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/4a85bbb8-8aad-480b-b60a-32f536dc9530" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대(albedo) | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_c0_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_even15_zoom.png" width="230"> |
| 관찰(albedo) | 치아에 붉은 기가 돌아 잇몸과 색 구분이 약함 | 치아가 상아색으로 나와 잇몸과 뚜렷이 갈림 |

- 생성을 7번 반복해도 ③+ 짝수는 모두 치아와 잇몸이 갈림 (색조는 매번 조금씩 다름)
- 한계 : albedo에서는 잇몸의 색 변화가 밋밋해짐 (PBR에서는 티가 덜 남), mesh 1개(AKHIE0CJ) 기준  

**CLS** : DINOv3는 이미지를 16×16 픽셀 패치로 잘라 패치마다 토큰을 만들고, 앞에 패치와 무관한 CLS 토큰을 붙임. CLS는 모든 패치를 참고해 이미지 전체를 요약한 대표값. Cross-attention에서 3D 토큰은 패치와 함께 CLS도 참고함.

```
1024×1024 레퍼런스 → [CLS]       [패치 1] … [패치 4096]
                     └ 위치 없음 ┘ └─ 위치 있음 (64×64) ─┘
```

---

## 1. 왜 필요한가

- 지금도 TRELLIS.2는 레퍼런스 이미지를 따라 텍스처 있는 mesh를 만들지만, 일부 mesh에서 치아-잇몸 경계가 잘 지켜지지 않음(잇몸-치아 경계를 명시적으로 구분하지 못하고 치아도 붉게 생성)
- 현재 vertex 별 치아-잇몸 label 존재, 해당 label 쓰며 경계를 유지하는 방안 필요함


## 2. 가진 데이터

| 치아 mesh | vertex 라벨 | 레퍼런스 이미지 | 레퍼런스의 라벨 이미지 |
| :-: | :-: | :-: | :-: |
| ![치아 mesh](../../docs/assets/meetings/20261211/input_mesh.png) | ![vertex 라벨 mesh](../../docs/assets/meetings/20261211/input_mesh_label.png) | ![레퍼런스](../../docs/assets/meetings/20261211/input_reference.png) | ![라벨](../../docs/assets/meetings/20261211/input_seg.png) |
| 텍스처를 입힐 형상 | 3D 토큰의 치아(노랑)/잇몸(빨강) 구분 | 색과 질감 | 이미지의 치아(노랑)/잇몸(빨강) 구분 |

아래 결과는 모두 AKHIE0CJ mesh(약 72 × 50 × 19mm) 기준. 3D 토큰 한 칸은 약 1.1mm.


## 3. 연결 규칙

**Material DiT 구조** : 같은 구조의 block 30개(0–29번)를 차례로 통과.

```
Material DiT block 하나
  ① self-attention    3D 토큰 → 3D 토큰  
  ② cross-attention   3D 토큰 → 이미지 토큰 
  ③ MLP
```

**Self-attention 제한 : 3D 토큰끼리 attention할 때 영역 제한**

| 보는 토큰 | 볼 수 있는 토큰 |
| :-- | :-- |
| 치아 | 치아 + 경계 |
| 잇몸 | 잇몸 + 경계 |
| 경계 | 전부 |

**Cross-attention 제한 : 3D 토큰에서 보는 레퍼런스 이미지 제한**

| 보는 토큰 | 볼 수 있는 이미지 영역 |
| :-- | :-- |
| 치아 | 이미지의 치아 + 경계 |
| 잇몸 | 이미지의 잇몸 + 경계 |
| 경계 | 치아 + 잇몸 + 경계 |

- 경계 : 치아와 잇몸이 함께 들어 있는 칸
- 배경 영역은 아무도 보지 않음
- CLS토큰은 reference image에서 나와 cross-attention 전체에 영향 줌
- 어디가 치아인지는 mesh 라벨이, 어떤 색인지는 이미지가 정함

## 4. 실험

1024³, 12 step. 같은 mesh·레퍼런스·seed로 attention 설정만 바꿔 비교.

| 조건 | Self 제한 | Cross 제한 | CLS 차단 |
| :-- | :-: | :-: | :-: |
| ① 적용 안 함 (지금의 TRELLIS.2) | – | – | – |
| ② Self만 | ✓ | – | – |
| ③ Cross만 | – | ✓ | – |
| ④ 둘 다 | ✓ | ✓ | – |
| ①+ | – | – | 30개 block 전부 |
| ②+ | ✓ | – | 30개 block 전부 |
| ③+ | – | ✓ | 30개 block 전부 |
| ④+ | ✓ | ✓ | 30개 block 전부 |
| **③+ 짝수** | – | ✓ | 짝수 번째 15개 block |

## 5. 결과

**흐름** : 부위 제한만 (경계가 안 지켜짐) → CLS 차단 (경계는 갈리나 얼룩) → CLS를 짝수 block에만 (얼룩 없이 침범 감소)

모두 AKHIE0CJ mesh (5-4만 레퍼런스를 바꿔 비교). 5-1 ~ 5-5는 생성 결과(정성), 5-6은 수치(정량).

### 5-1. 부위 제한만 (①~④) → 경계가 제대로 안 지켜짐

|  | ① 적용 안 함 | ② Self만 | ③ Cross만 | ④ 둘 다 |
| :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/55fb5262-bf32-421c-a705-0fd6c9f8a373" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/3a34f7c0-bf04-4859-a025-ce7382d1aed0" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/e08825a9-e760-4b51-b54d-5e38432ba9bf" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/80e77a6f-a564-477e-9c41-feaa3b54e60e" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261211/off_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/self_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/cross_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/both_zoom.png" width="230"> |

- 네 조건 모두 치아에 잇몸색이 남아 있음
- ③에서 치아 토큰 cross-attention의 63%가 CLS(register 4개 포함)로 감 → **CLS를 막아봄**

### 5-2. CLS 차단 (①+~④+) → ③+, ④+는 경계가 뚜렷, 얼룩은 남음

|  | ①+ | ②+ | ③+ | ④+ |
| :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/699ccbe6-82d7-42c3-b0d8-fe0fb8623bef" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/279a56a0-e743-46e8-af29-2568d4e22be2" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/b4304059-aa11-49a2-8acd-c87b09fbfe30" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/1d90f69c-2a49-44a0-b583-8195984dab36" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261211/off_nocls_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/self_nocls_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/cross_nocls_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/both_nocls_zoom.png" width="230"> |

- ①+, ②+ : 치아가 여전히 잇몸색 → cross 제한 없이 CLS만 막아서는 안 됨
- ③+, ④+ : 치아가 밝아져 잇몸과 뚜렷이 갈림 하지만, 치아와 잇몸에 얼룩이 생김

### 5-3. CLS를 짝수 번째 block에만 (③+ 짝수) → 얼룩 없이 침범 감소

|  | ① 적용 안 함 | ③+ | **③+ 짝수** |
| :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/55fb5262-bf32-421c-a705-0fd6c9f8a373" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/b4304059-aa11-49a2-8acd-c87b09fbfe30" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/4a85bbb8-8aad-480b-b60a-32f536dc9530" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_c0_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_all_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_even15_zoom.png" width="230"> |

**어디가 침범인지** : 왼쪽부터 ①, ③, ③+, ③+ 짝수. 위 : 생성 결과 / 아래 : 파랑 = 침범

![AKHIE0CJ](../../docs/assets/meetings/20261211/invasion_AKHIE0CJ.png)

- ③은 치아 아래 끝이 잇몸처럼 붉어짐, ③+ 짝수는 끝까지 치아색 유지. 파랑은 "빨간 곳"이 아니라 치아 끝색보다 잇몸색에 더 가까운 곳 기준으로 측정
- ③+의 얼룩이 사라지고, 침범(파랑)이 가장 적음
- 어느 block에 거느냐가 중요 : 홀수 번째 block에 하면 실패 (이유 불명확)

### 5-4. AKHIE0CJ mesh에 다른 레퍼런스 적용

- **확인한 것** : 레퍼런스를 바꿔도 ③+ 짝수가 똑같이 동작하는지
- mesh와 attention 설정은 그대로, 레퍼런스(이미지 + 라벨)만 `CX7JD1LO`로 교체

| AKHIE0CJ 레퍼런스 (기존) | CX7JD1LO 레퍼런스 |
| :-: | :-: |
| <img src="../../docs/assets/meetings/20261211/input_reference.png" width="200"> | <img src="../../docs/assets/meetings/20261211/input_reference_CX7JD1LO.png" width="200"> |

|  | AKHIE0CJ 레퍼런스<br>① | AKHIE0CJ 레퍼런스<br>③+ 짝수 | CX7JD1LO 레퍼런스<br>① | CX7JD1LO 레퍼런스<br>③+ 짝수 |
| :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/55fb5262-bf32-421c-a705-0fd6c9f8a373" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/4a85bbb8-8aad-480b-b60a-32f536dc9530" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/725cc7e9-31c5-4f2a-8e2d-02aa8028fe17" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/40bc5a52-f157-45f6-bf53-c645b42a3d0f" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_c0_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_even15_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_c0_cxref_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_even15_cxref_zoom.png" width="230"> |

- ① : CX7JD1LO를 줘도 치아가 붉게 나옴
- ③+ 짝수 : 치아가 밝아지고 잇몸과 뚜렷이 갈림. 잇몸은 레퍼런스보다 진한 붉은색

### 5-5. seed에 따른 차이 → ③+ 짝수는 모두 치아-잇몸이 나뉘어서 나옴

| | seed 42 | seed 0 | seed 1 | seed 2 |
| :-: | :-: | :-: | :-: | :-: |
| ① 적용 안 함 | <video src="https://github.com/user-attachments/assets/55fb5262-bf32-421c-a705-0fd6c9f8a373" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/cc0c196a-ec59-4209-b996-6258420e49e3" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/d289aac1-2f06-40b3-98e4-ff5de6c725f9" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/943a87c0-d22c-453b-a350-2c76d68b6a41" width="230" controls loop muted preload="metadata"></video> |
| **③+ 짝수** | <video src="https://github.com/user-attachments/assets/4a85bbb8-8aad-480b-b60a-32f536dc9530" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/a352ee53-72dc-4fb4-8d07-bba693d4e0e1" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/213e71f8-85b6-41de-92f6-e4e7b08b7229" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/edcb3775-bdbe-4f0a-9b92-0860686d53f8" width="230" controls loop muted preload="metadata"></video> |

| | seed 3 | seed 4 | seed 5 |
| :-: | :-: | :-: | :-: |
| ① 적용 안 함 | <video src="https://github.com/user-attachments/assets/dc948c88-686e-4f55-b2f9-24630b4ec9e5" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/001f66d0-c1a4-4436-b86e-6a9ebe651537" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/fe0b7435-29ca-4654-90a7-77c4cf733519" width="230" controls loop muted preload="metadata"></video> |
| **③+ 짝수** | <video src="https://github.com/user-attachments/assets/fa81f376-ba28-4e8f-a4c3-93b1805bf52d" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/d87fa315-28dc-4957-935b-6a4ad15e37ff" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/a7ad2c4c-31d4-45af-a7b4-2a26907fdfea" width="230" controls loop muted preload="metadata"></video> |

- ① : seed에 따라 치아가 붉게도, 하얗게도 나옴
- ③+ 짝수 : 색조는 seed마다 다르지만 7개 모두 치아와 잇몸이 갈림

### 5-6. 수치 정리

**지표**

| 지표 | 뜻 | 좋은 방향 |
| :-- | :-- | :-: |
| 색 오차 (ΔE00) | 치아/잇몸 **평균** 색과 레퍼런스 같은 부위 색의 차이. 잇몸색이 치아로 올라와도 커짐 | 낮게 |
| **침범 면적** | 치아 표면 중, 색이 치아 끝부분보다 잇몸 쪽에 더 가까운 비율 | 낮게 |
| 얼룩 | 같은 부위 안에서 0.3mm 떨어진 두 점의 밝기 차이 | 낮게 |
| 경계 전환 폭 | 라벨 경계를 가로지를 때 잇몸색이 치아색으로 바뀌는 구간의 길이 (색 변화의 10% → 90%). 좁을수록 경계가 또렷함 | 좁게 |

**조건별** (AKHIE0CJ, seed 7개 평균)

| 조건 | 침범 면적 | 치아 색 오차 | 잇몸 색 오차 | 치아 얼룩 | 경계 전환 폭 |
| :-- | :-: | :-: | :-: | :-: | :-: |
| ① 적용 안 함 | 26.8% | 17.7 | 8.6 | 1.56 | 2.60mm |
| ② Self만 | 40.5% | 23.8 | 5.8 | 1.87 | 2.89mm |
| ③ Cross만 | 14.3% | 19.0 | 11.9 | 1.53 | 1.73mm |
| ④ 둘 다 | 27.3% | 23.5 | 11.5 | 1.58 | 2.13mm |
| ①+ | 35.8% | 16.6 | 8.0 | 1.50 | 2.01mm |
| ②+ | 7.1% \* | 17.7 | 9.4 | 1.51 | 1.97mm |
| ③+ | 18.4% | **7.9** | **5.0** | 2.10 | 1.76mm |
| ④+ | 20.4% | 9.6 | 5.8 | 1.93 | 1.97mm |
| **③+ 짝수** | **7.1%** | 11.6 | 7.7 | **0.99** | **1.17mm** |

\* ②+는 치아 전체가 잇몸색이 되는 경우를 침범 면적이 못 잡아 낮게 나옴 (치아 색 오차는 ①과 같음)

**seed별** (AKHIE0CJ)

| | seed 42 | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| ① 침범 면적 | 48.9% | 10.8% | 23.3% | 32.2% | 25.9% | 15.2% | 31.0% |
| ③+ 짝수 침범 면적 | 8.0% | 5.1% | 6.7% | 8.1% | 7.9% | 5.5% | 8.0% |
| ① 치아 색 오차 | 25.7 | 7.0 | 17.8 | 22.4 | 19.1 | 13.2 | 18.9 |
| ③+ 짝수 치아 색 오차 | 18.6 | 2.1 | 15.0 | 14.3 | 11.5 | 4.6 | 15.1 |

**다른 레퍼런스** (AKHIE0CJ mesh, seed 7개 평균, 색 오차는 같은 레퍼런스끼리만 비교)

| 레퍼런스 / 조건 | 침범 면적 | 치아 색 오차 | 잇몸 색 오차 | 치아 얼룩 | 경계 전환 폭 | 치아-잇몸 색 차이<br>(클수록 구분됨) |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| AKHIE0CJ, ① | 26.8% | 17.7 | 8.6 | 1.56 | 2.60mm | 18.7 |
| AKHIE0CJ, ③+ 짝수 | 7.1% | 11.6 | 7.7 | 0.99 | 1.17mm | 19.3 |
| CX7JD1LO, ① | 29.8% | 23.5 | 16.0 | 1.34 | 2.41mm | 18.9 |
| CX7JD1LO, ③+ 짝수 | 10.6% | 11.1 | 16.9 | 1.74 | 1.38mm | 31.9 |

**요점**

- ③+ 짝수 : ①보다 침범 26.8 → 7.1%, 전환 폭 2.60 → 1.17mm, 치아 색 오차 17.7 → 11.6. seed 7개 모두 개선
- 색 오차만 보면 ③+가 가장 낮지만, 얼룩이 크고 침범은 ③(14.3%)보다 큼(18.4%)
- 다른 레퍼런스(CX7JD1LO) : ③+ 짝수가 ①보다 침범 29.8 → 10.6%, 치아 색 오차 23.5 → 11.1 (7번 모두 개선). 잇몸 색 오차는 그대로이고 얼룩은 늘어남

## 6. 알아둘 점
- self attention 제한이 안좋게 나오는 이유는 제한을 두고 학습한 적이 없어서일 확률 높음
- 레퍼런스로 쓴 CaliTex 효과는 학습과 함께 확인된 것, 해당 실험에서는 학습 없이 attention만 수정하여 진행
- 경계부근은 치아와 잇몸 전체를 보므로, 경계 위치를 100퍼센트 세밀히는 제어하지 못함. ③+ 짝수에서 색이 바뀌는 위치는 라벨 경계에서 치아 쪽으로 평균 0.24mm (①은 0.55mm)
- 침범 면적은 치아 끝 색을 기준으로 해서, 치아 전체가 붉은 경우는 못 잡음 → 색 오차와 함께 봐야 함
- 잇몸의 음영이 밋밋해졌는데, 이를 해결하기 위해 CLS를 치아토큰만 제한하는 방식 검토중

**지표 정한 방법**

3D mesh 표면에 점 100만 개를 고르게 뿌리고, 각 점의 색(조명 없는 albedo)을 읽어서 잼. 어느 점이 치아이고 잇몸인지는 vertex 라벨로 알 수 있음. 네 지표 모두 **낮을수록 좋음**.

**① 침범 면적 : 치아 표면 중 얼마나가 잇몸색이 되었나**

1. 생성 결과에서 **기준 치아색**을 뽑음 : 잇몸에서 가장 먼 치아 부분(상위 25%)의 평균색
2. **기준 잇몸색**을 뽑음 : 치아에서 2mm 넘게 떨어진 잇몸의 평균색
3. 치아 위의 점을 하나씩, 두 기준색 중 어느 쪽에 가까운지 판정

```
기준 잇몸색 ●────────────┼────────────● 기준 치아색
            └ 잇몸색 쪽 ┘ └ 치아색 쪽 ┘
               = 침범         = 정상
```

4. 침범 면적 = 치아 점 중 잇몸색 쪽으로 판정된 비율

- 예 : 26.8%면 치아 표면의 약 1/4이 잇몸색에 더 가까움 (5-3 그림의 파란 부분)

**② 색 오차 : 레퍼런스와 색이 얼마나 다른가**

- 치아 전체의 평균색과 레퍼런스 이미지 속 치아의 평균색을 비교 (잇몸도 같은 방식)
- 단위는 ΔE00 (사람 눈이 느끼는 색 차이, 0이면 같은 색)
- 필요한 이유 : 치아가 통째로 붉으면 ①의 기준 치아색도 붉어져서 침범으로 안 잡힘

**③ 치아 얼룩 : 치아 표면이 얼마나 얼룩덜룩한가**

- 0.3mm 떨어진 치아 위 두 점의 밝기 차이를 여러 쌍에서 재서 평균 (RMS)
- 경계의 색 변화가 섞이지 않도록 경계에서 1.5mm 안쪽은 제외
- CLS를 막자 얼룩이 생겨서 추가. 자잘한 얼룩만 잡고, 몇 mm짜리 큰 얼룩은 못 잡음

**④ 경계 전환 폭 : 잇몸색이 치아색으로 얼마나 빨리 바뀌나**

- 경계선에서 떨어진 거리별로 평균색을 구함 (잇몸 쪽 3mm ~ 치아 쪽 3mm)
- 색이 잇몸색에서 치아색으로 10% 바뀐 곳부터 90% 바뀐 곳까지의 거리
- 좁으면 색이 짧은 구간에서 바뀐다는 뜻. 경계 위치가 맞는지는 알 수 없음

수치는 seed마다 따로 잰 뒤 7개를 평균냄.

