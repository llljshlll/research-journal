# 치아·잇몸 부위별 attention 제한

## 요약

**치아 mesh의 vertex 라벨과 레퍼런스 이미지의 라벨을 이용해, 치아는 치아를, 잇몸은 잇몸을 참고하며 텍스처를 생성하게 함.**

| 바꾸는 것 | 그대로 두는 것 |
| :-- | :-- |
| Material DiT의 self-attention과 cross-attention에서 "볼 수 있는 대상" | 모델 가중치, 입력 mesh와 레퍼런스 이미지 |

CaliTex의 PAA·CRA에서 **연결을 제한하는 방식**만 가져오고, CaliTex의 학습은 적용하지 않음.

### 결론

**문제 : 잇몸색이 치아 위로 올라옴(침범).** ①(지금의 TRELLIS.2)과 비교.

| | 방법 | 침범 면적 | 치아 색 오차 | 비고 |
| :-: | :-- | :-: | :-: | :-- |
| 기준 | ① 지금의 TRELLIS.2 | 26.8% | 17.7 | 심하면 치아의 49%가 침범 |
| ✗ | self 제한 (②④) | 27–41% | 23–24 | 침범은 안 줄고 색은 나빠짐 |
| △ | cross 제한 (③) | 14.3% | 19.0 | 침범은 줄지만 색은 그대로 |
| △ | ③ + CLS 차단 (③+) | 18.4% | **7.9** | 색은 좋아지나 얼룩이 생김 |
| ○ | **③+를 짝수 번째 block에만** (③+ 짝수) | **7.1%** | 11.6 | 7번 모두 침범 감소, 최대 8%. 잇몸 음영은 밋밋해짐 |

모두 낮을수록 좋음. AKHIE0CJ, seed 7개 평균. 다른 레퍼런스 결과는 5-4.

---

## 1. 왜 필요한가

- 지금도 TRELLIS.2는 레퍼런스 이미지를 따라 텍스처 있는 mesh를 만들지만, 일부 mesh에서 치아-잇몸 경계가 잘 지켜지지 않음(잇몸-치아 경계를 명시적으로 구분하지 못하고 치아도 붉게 생성)
- 현재 vertex 별 치아-잇몸 label 존재, 해당 label 쓰며 경계를 유지하는 방안 필요함


## 2. 가진 데이터

| 치아 mesh | vertex 라벨 | 레퍼런스 이미지 | 레퍼런스의 라벨 이미지 |
| :-: | :-: | :-: | :-: |
| ![치아 mesh](../../docs/assets/meetings/20261211/input_mesh.png) | ![vertex 라벨 mesh](../../docs/assets/meetings/20261211/input_mesh_label.png) | ![레퍼런스](../../docs/assets/meetings/20261211/input_reference.png) | ![라벨](../../docs/assets/meetings/20261211/input_seg.png) |
| 텍스처를 입힐 형상 | 3D 토큰의 치아(노랑)/잇몸(빨강) 구분 | 색과 질감 | 이미지의 치아(노랑)/잇몸(빨강) 구분 |

5장 결과는 모두 AKHIE0CJ mesh 기준.


## 3. 연결 규칙

**Material DiT 구조** : 같은 구조의 block 30개(0–29번)를 차례로 통과.

```
Material DiT block 하나
  ① self-attention    3D 토큰 → 3D 토큰  
  ② cross-attention   3D 토큰 → 이미지 토큰 
  ③ MLP
```

| block 번호 | 0 | 1 | 2 | 3 | … | 28 | 29 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| ③+ : cross 제한 | ✓ | ✓ | ✓ | ✓ | … | ✓ | ✓ |
| ③+ : CLS 차단 | ✓ | ✓ | ✓ | ✓ | … | ✓ | ✓ |
| **③+ 짝수** : cross 제한 | ✓ | ✓ | ✓ | ✓ | … | ✓ | ✓ |
| **③+ 짝수** : CLS 차단 | ✓ | – | ✓ | – | … | ✓ | – |

**Self-attention : 3D 토큰끼리**

| 보는 토큰 | 볼 수 있는 토큰 |
| :-- | :-- |
| 치아 | 치아 + 경계 |
| 잇몸 | 잇몸 + 경계 |
| 경계 | 전부 |

**Cross-attention : 3D 토큰 → 레퍼런스 이미지**

| 보는 토큰 | 볼 수 있는 이미지 영역 |
| :-- | :-- |
| 치아 | 이미지의 치아 + 경계 |
| 잇몸 | 이미지의 잇몸 + 경계 |
| 경계 | 치아 + 잇몸 + 경계 |

- 경계 : 치아와 잇몸이 함께 들어 있는 칸
- 배경 영역은 아무도 보지 않음
- 이미지 전체를 요약하는 토큰(CLS)은 모두에게 허용
- 어디가 치아인지는 mesh 라벨이, 어떤 색인지는 이미지가 정함

**용어**

| 용어 | 뜻 |
| :-- | :-- |
| 3D 토큰 | latent space의 칸 하나 (64³ 격자, 한 칸 약 1.1mm). mesh 표면이 지나는 칸마다 벡터 1개 (이 mesh는 4,742개) |
| CLS | 이미지의 특정 위치가 아니라 전체를 요약하는 토큰 |
| hard | 경계 3D 토큰을 양쪽이 아니라 면적이 큰 쪽 하나에만 배정 |

**CLS** : DINOv3는 이미지를 16×16 픽셀 패치로 잘라 패치마다 토큰을 만들고, 앞에 패치와 무관한 CLS 토큰을 붙임. CLS는 모든 패치를 참고해 이미지 전체를 요약한 대표값. Cross-attention에서 3D 토큰은 패치와 함께 CLS도 참고함.

```
1024×1024 레퍼런스 → [CLS]       [패치 1] … [패치 4096]
                     └ 위치 없음 ┘ └─ 위치 있음 (64×64) ─┘
```

## 4. 실험

1024³, 12 step. 같은 mesh·레퍼런스·seed로 attention 설정만 바꿔 비교.

| 조건 | 코드명 | Self 제한 | Cross 제한 | CLS 차단 |
| :-- | :-- | :-: | :-: | :-: |
| ① 적용 안 함 (지금의 TRELLIS.2) | C0 | – | – | – |
| ② Self만 | E1 | ✓ | – | – |
| ③ Cross만 | E2 | – | ✓ | – |
| ④ 둘 다 | E3 | ✓ | ✓ | – |
| ①+ | `C0-noCLS` | – | – | 30개 block 전부 |
| ②+ | `E1-noCLS` | ✓ | – | 30개 block 전부 |
| ③+ | `E2-noCLS` | – | ✓ | 30개 block 전부 |
| ④+ | `E3-noCLS` | ✓ | ✓ | 30개 block 전부 |
| **③+ 짝수** | `E2-even15` | – | ✓ | 짝수 번째 15개 block |

## 5. 결과

**흐름** : 부위 제한만 (경계가 안 지켜짐) → CLS 차단 (경계는 갈리나 얼룩) → CLS를 짝수 block에만 (얼룩 없이 침범 감소)

모두 AKHIE0CJ mesh (5-4만 레퍼런스를 바꿔 비교). 5-1 ~ 5-5는 생성 결과(정성), 5-6은 수치(정량).

### 5-1. 부위 제한만 (①~④) → 경계가 제대로 안 지켜짐

|  | ① 적용 안 함 | ② Self만 | ③ Cross만 | ④ 둘 다 |
| :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/55fb5262-bf32-421c-a705-0fd6c9f8a373" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/3a34f7c0-bf04-4859-a025-ce7382d1aed0" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/e08825a9-e760-4b51-b54d-5e38432ba9bf" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/80e77a6f-a564-477e-9c41-feaa3b54e60e" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(base color) | <img src="../../docs/assets/meetings/20261211/off_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/self_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/cross_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/both_zoom.png" width="230"> |

- 네 조건 모두 치아에 잇몸색이 남아 있음
- ③에서 치아 토큰 cross-attention의 63%가 CLS(register 4개 포함)로 감 → **CLS를 막아봄**

### 5-2. CLS 차단 (①+~④+) → ③+, ④+는 경계가 뚜렷, 얼룩은 남음

|  | ①+ | ②+ | ③+ | ④+ |
| :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/699ccbe6-82d7-42c3-b0d8-fe0fb8623bef" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/279a56a0-e743-46e8-af29-2568d4e22be2" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/b4304059-aa11-49a2-8acd-c87b09fbfe30" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/1d90f69c-2a49-44a0-b583-8195984dab36" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(base color) | <img src="../../docs/assets/meetings/20261211/off_nocls_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/self_nocls_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/cross_nocls_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/both_nocls_zoom.png" width="230"> |

- ①+, ②+ : 치아가 여전히 잇몸색 → cross 제한 없이 CLS만 막아서는 안 됨
- ③+, ④+ : 치아가 밝아져 잇몸과 뚜렷이 갈림
- 대신 치아와 잇몸에 얼룩이 생김

### 5-3. CLS를 짝수 번째 block에만 (③+ 짝수) → 얼룩 없이 침범 감소

|  | ① 적용 안 함 | ③+ | **③+ 짝수** |
| :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/55fb5262-bf32-421c-a705-0fd6c9f8a373" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/b4304059-aa11-49a2-8acd-c87b09fbfe30" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/4a85bbb8-8aad-480b-b60a-32f536dc9530" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(base color) | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_c0_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_all_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_even15_zoom.png" width="230"> |

**어디가 침범인지** : 왼쪽부터 ①, ③, ③+, ③+ 짝수. 위 : 생성 결과 / 아래 : 파랑 = 침범

![AKHIE0CJ](../../docs/assets/meetings/20261211/invasion_AKHIE0CJ.png)

- ③+의 얼룩이 사라지고, 침범(파랑)이 가장 적음
- 어느 block에 거느냐가 중요 : 홀수 번째 block에 하면 실패 (이유는 모름)

### 5-4. AKHIE0CJ mesh에 다른 레퍼런스 적용

- **확인한 것** : 레퍼런스를 바꿔도 ③+ 짝수가 똑같이 동작하는지
- mesh와 attention 설정은 그대로, 레퍼런스(이미지 + 라벨)만 `CX7JD1LO`로 교체

| AKHIE0CJ 레퍼런스 (기존) | CX7JD1LO 레퍼런스 |
| :-: | :-: |
| <img src="../../docs/assets/meetings/20261211/input_reference.png" width="200"> | <img src="../../docs/assets/meetings/20261211/input_reference_CX7JD1LO.png" width="200"> |

|  | AKHIE0CJ 레퍼런스<br>① | AKHIE0CJ 레퍼런스<br>③+ 짝수 | CX7JD1LO 레퍼런스<br>① | CX7JD1LO 레퍼런스<br>③+ 짝수 |
| :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/55fb5262-bf32-421c-a705-0fd6c9f8a373" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/4a85bbb8-8aad-480b-b60a-32f536dc9530" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/725cc7e9-31c5-4f2a-8e2d-02aa8028fe17" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/40bc5a52-f157-45f6-bf53-c645b42a3d0f" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(base color) | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_c0_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_even15_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_c0_cxref_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261211/block_AKHIE0CJ_even15_cxref_zoom.png" width="230"> |

- ① : CX7JD1LO를 줘도 치아가 붉게 나옴
- ③+ 짝수 : 치아가 밝아지고 잇몸과 뚜렷이 갈림. 잇몸은 레퍼런스보다 진한 붉은색

### 5-5. seed에 따른 차이 → ③+ 짝수는 모두 나쁘지 않음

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
- 경계부근은 치아와 잇몸 전체를 보므로, 경계 위치를 100퍼센트 세밀히는 제어하지 못함. 그래도 육안으로 봤을 때 차이 안나는 수준까지는 제어 가능

**지표를 정한 방법**

표면에 점 100만 개를 면적에 비례해 뿌려 base color를 읽고, seed별로 잰 뒤 평균냄.

| 지표 | 왜 | 어떻게 |
| :-- | :-- | :-- |
| 침범 면적 | 풀려는 문제를 직접 잼. 레퍼런스는 조명이 있어 결과 자신의 색을 기준으로 함 | 치아 표면 중, 치아 끝색(경계에서 먼 25%)보다 잇몸색(경계에서 2mm 밖)에 가까운 비율 |
| 색 오차 | 치아 전체가 붉은 경우를 잡음 | 부위별 평균색과 레퍼런스 평균색의 ΔE00 |
| 치아 얼룩 | CLS 차단에서 생긴 얼룩을 잼 | 경계에서 1.5mm 넘게 떨어진 치아에서, 0.3mm 간격 두 점의 밝기 차이(RMS). 자잘한 얼룩만 잡힘 |
| 경계 전환 폭 | 경계가 또렷한지 봄 | 경계 ±3mm의 평균색이 잇몸색→치아색으로 10→90% 바뀌는 거리. 경계 위치는 알 수 없음 |

**결과를 읽을 때**
- 침범 면적은 치아 끝 색을 기준으로 해서, 치아 전체가 붉은 경우는 못 잡음 → 색 오차와 함께 봐야 함
- ③+ 짝수는 seed 조합을 보고 고른 것.
