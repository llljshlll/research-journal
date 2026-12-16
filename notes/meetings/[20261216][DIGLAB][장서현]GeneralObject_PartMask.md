# 일반 물체 확장 

치아 모델에서 쓰던 부위 제한(③)과 전역 토큰 차단이 일반 물체에서도 "한 부위의 색이 다른 부위로 넘어오는 것(침범)"을 막는지 확인함. 3DCoMPaT++의 의자·조명·자동차로 reference A·B 쌍을 만들고, 목표 부위의 색만 바꾼 B에서 보호 부위 색이 따라 바뀌는지 봄.

## 요약

1. **일반 물체 3개에 기존 ③을 적용하자 물체 전체의 색이 틀어짐** → 원인을 찾아보니 기존 ③ 구현이 reference 이미지의 **배경 패치를 cross-attention에서 빼고** 있었음. TRELLIS.2는 어텐션의 약 37%를 이 검은 배경 패치에 두므로, 빼면 cross-attention 출력이 2.1~3.5배로 커져 색이 틀어짐(일반 물체는 어두워짐, 치아는 채도 상승)
2. **배경 패치를 다시 넣은 ③(이후 ③은 모두 이것)** 은 색이 TRELLIS.2 수준으로 돌아옴. 치아 모델에서도 잇몸·치아 색이 reference에 더 가까워짐(잇몸 ΔE 11.9 → 9.0, 치아 19.0 → 15.0). 대신 기존 ③+16+28번의 침범 감소(6.2%)는 배경을 넣으면 17.2%로, 큰 침범 감소 폭은 출력 증폭으로 인한 현상이었음
3. **단순한 일반 물체에서 침범이 실제로 생기는 형상은 드묾** : 48개 중 뚜렷한 것은 자동차 0b_026(바퀴가 차체 색을 따라감) 하나, 이후 재현에서 의자 0c_3f3
4. **색이 넘어오는 통로는 형상마다 다름** : 0b_026은 전역 토큰(③으로는 그대로, **바퀴 토큰에서만 전역 토큰을 막으면** 침범 44%·바퀴 GT 오차 13.2 / 23.1 → 9.3 / 14.2), 0c_3f3은 이미지 패치(③만으로 침범이 사라짐). 한 가지 조건으로 모든 형상을 해결하지 못함
5. 한계 : 침범이 확인된 일반 물체 2개, seed 3개. 치아 모델은 AKHIE0CJ 1개

**공통 설정** : TRELLIS.2-4B, 해상도 1024³, 12 step, guidance 1.0, 모델 가중치 고정. 일반 물체는 생성 albedo를 mesh 표면점에서 GT와 비교(ΔE00). **GT** = reference를 만든 실제 mesh 텍스처, **TRELLIS.2** = 아무것도 바꾸지 않은 모델의 생성 결과.

| 조건 | 내용 |
| :-- | :-- |
| TRELLIS.2 | 아무것도 바꾸지 않은 TRELLIS.2 (비교 기준) |
| ③ | 30개 block 전부에서 3D 토큰이 reference의 **자기 부위 패치만** 보도록 cross-attention 제한(12/15 노트와 같음) |
| ③+16번 등 | ③에 더해 그 block에서 전역 토큰 5개(CLS + register 4개)를 막음 |

---

## 1. 데이터와 라벨

- **3DCoMPaT++** : mesh 8,753개(train·valid). 의자 1,002개, 조명 458개, 자동차 36개. 부위별로 재질·텍스처가 따로 지정
- **reference A·B** : A = 원래 스타일 렌더, B = 목표 부위 텍스처의 Lab 평균만 옮긴 렌더(무늬 그대로). 같은 시점·실루엣(alpha 픽셀 단위 동일), 목표 부위 밖 픽셀 변화 0
- **조명** : 조명 없는 albedo 렌더를 넣으면 생성 결과가 크게 어두워져서 Lambert 조명(주변광 0.35 + 주광 0.85 + 보조광 0.25)을 넣은 렌더를 씀(TRELLIS.2에서도 크게 어두워짐)

| 범주 | 목표 부위 (T) : B에서 색을 바꿈 | 보호 부위 (P) : 색을 지켜야 함 | 제외 |
| :-- | :-- | :-- | :-- |
| 의자 | 좌석 | 등받이, 다리·프레임 | – |
| 조명 | 갓 | 받침 | 전구 |
| 자동차 | 차체 | 바퀴 | 유리창 |


<img src="../../docs/assets/meetings/20261216/ref_lighting_0c_000.png" width="800">

(의자 0c_000. 왼쪽부터 A, B (조명 없음), A, B (조명 넣음). 형상별 reference는 각 절에)

**부위 라벨** (치아 모델 라벨(12/11 노트)을 확장. 부위마다 비트 하나)

- 3D 토큰 : 64³ 칸마다 부위별 면적 비율 10% 이상인 부위의 비트를 모두 줌
- 이미지 패치 : reference 부위 라벨을 전처리 자르기와 같게 잘라 16×16 패치마다 같은 기준. 어느 부위도 아닌 패치(배경)는 비트 0
- 이미지에 패치가 없는 부위의 토큰은 전역 토큰을 막을 때도 유지(치아 모델과 같은 규칙)

| 형상 | 쓰인 절 | 3D 토큰 | 픽셀 일치 | 배경 패치 (4,096개 중) |
| :-- | :-- | :-: | :-: | :-: |
| 의자 0c_000 | 2 | 5,785 | 99.96% | 3,117 |
| 조명 18_011 | 2 | 9,227 | 100% | 2,411 |
| 자동차 0b_001 | 2 | 9,378 | 99.91% | 2,528 |
| 자동차 0b_026 | 2, 3 | 9,843 | 99.76% | 2,484 |
| 자동차 0b_009 | 3 | 8,885 | 99.38% | – |
| 의자 0c_3f3 | 3 | 11,839 | 99.99% | – |

픽셀 일치 = reference 픽셀을 깊이로 3D에 되돌렸을 때 토큰 라벨과 일치하는 비율.

**지표** (모든 절 공통. 어느 시점에서든 보이는 표면점만)

- **보호 색조 이동** : 보호 부위 a\*b\* 변화(B 결과 − A 결과)를 목표 부위 GT 색의 A → B 방향에 투영. + = 목표 색 쪽으로 끌려감(침범). A·B seed 교차 9쌍 평균
- **seed 잡음** : 같은 reference seed 쌍끼리의 같은 값(절댓값 최대). 색조 이동이 이보다 작으면 침범이라 보기 어려움
- **A·B 사이 간격** : (B 결과 3개 중 최솟값) − (A 결과 3개 중 최댓값). 0보다 크면 seed 3개끼리 A와 B가 겹치지 않음
- **GT 오차** : 부위별 ΔE00(생성, GT)
- **L_spill** (연구 계획의 설계 지표, 3-5) : 보호 부위 ΔE00(A 결과, B 결과) 평균. 밝기 변화와 seed 차이까지 섞여서(침범이 없는 TRELLIS.2 의자 결과도 7.7, 대부분 밝기) 침범 판단은 보호 색조 이동으로 하고, L_spill은 같은 결론이 나오는지 확인용으로 둠

---

## 2. 일반 물체에 ③ 적용

### 2-1. 일반 물체 3개에 적용 : 기존 ③에서 색이 틀어짐

형상 3개 × A·B × 조건 6개(TRELLIS.2, 기존 ③, 기존 ③+16번, +28번, +16+28번, +짝수 15개) × seed 3개(42, 0, 1).

| 의자 0c_000 | 조명 18_011 | 자동차 0b_001 |
| :-: | :-: | :-: |
| <img src="../../docs/assets/meetings/20261216/ref_0c_000.png" width="280"> | <img src="../../docs/assets/meetings/20261216/ref_18_011.png" width="280"> | <img src="../../docs/assets/meetings/20261216/ref_0b_001.png" width="400"> |

| 형상 | 조건 | 보호 색조 이동 (seed 잡음) | 목표 GT 오차 A / B | 목표 밝기 A / B | 보호 밝기 A / B |
| :-- | :-- | :-: | :-: | :-: | :-: |
| 의자 0c_000 | GT | | | 22 / 46 | 65 / 65 |
| | TRELLIS.2 | +0.3 (3.9) | 4.6 / 12.5 | 23 / 37 | 85 / 75 |
| | 기존 ③ | +0.1 (5.1) | 5.7 / 13.0 | 28 / 36 | 85 / 69 |
| | 기존 ③+16번 | −0.5 (5.3) | 7.2 / 13.7 | 30 / 36 | 82 / 66 |
| | 기존 ③+28번 | −0.7 (6.3) | 5.5 / 12.0 | 23 / 41 | 86 / 72 |
| | 기존 ③+16+28번 | −1.1 (6.9) | 4.9 / 12.6 | 25 / 40 | 83 / 68 |
| | 기존 ③+짝수 15개 | +0.8 (8.4) | **16.4 / 21.9** | 16 / 43 | 83 / 74 |
| 조명 18_011 | GT | | | 86 / 65 | 63 / 63 |
| | TRELLIS.2 | +0.7 (2.2) | 17.8 / 14.3 | 68 / 55 | 48 / 55 |
| | 기존 ③ | −0.1 (1.0) | **38.5** / 13.4 | 55 / 58 | 41 / 47 |
| | 기존 ③+16번 | +0.1 (1.1) | **39.8** / 14.1 | 55 / 57 | 38 / 46 |
| | 기존 ③+28번 | +0.7 (1.4) | **30.9** / 12.8 | 59 / 63 | 43 / 48 |
| | 기존 ③+16+28번 | +0.7 (1.5) | **32.4** / 13.1 | 58 / 60 | 40 / 47 |
| | 기존 ③+짝수 15개 | +2.8 (5.0) | **49.7 / 22.2** | 37 / 43 | 31 / 34 |
| 자동차 0b_001 | GT | | | 6 / 88 | 46 / 46 |
| | TRELLIS.2 | +1.9 (5.0) | 6.5 / 16.3 | 6 / 69 | 51 / 53 |
| | 기존 ③ | +1.7 (1.8) | 6.1 / **24.5** | 1 / 57 | 39 / 38 |
| | 기존 ③+16번 | +0.8 (0.8) | 6.0 / **31.6** | 1 / 50 | 37 / 38 |
| | 기존 ③+28번 | +6.1 (4.6) | 6.2 / 19.0 | 2 / 63 | 47 / 45 |
| | 기존 ③+16+28번 | +7.1 (5.8) | 5.8 / **24.4** | 1 / 57 | 43 / 44 |
| | 기존 ③+짝수 15개 | **+16.0** (12.0) | 8.8 / **46.1** | 2 / 37 | 42 / 40 |

- **기존 ③ 계열 모두 물체 전체의 색이 틀어짐** : 조명 A 갓이 어두워져(밝기 68 → 55~59) 목표 오차 17.8 → 31~40, 받침도 48 → 38~43. 자동차 B 차체 69 → 50~63(오차 16.3 → 19~32), 바퀴 51~53 → 37~47. 의자 A 좌석 채도 47 → 최대 63. 보호·목표 부위가 함께 바뀌어 부위 제한만으로는 설명되지 않음 → 2-2에서 원인 확인
- +짝수 15개는 세 형상 모두 목표 색을 크게 망침(조명 A 49.7, 자동차 B 46.1)
- TRELLIS.2에서도 침범이 거의 없어(색조 이동 +0.3~+1.9 < seed 잡음 2.2~5.0) 보호 효과는 판단 불가. 자동차 0b_001의 +28번·+16+28번·+짝수 15개는 오히려 TRELLIS.2보다 색조 이동이 커짐(+6.1, +7.1, +16.0)

**reference 시점 이미지 (seed 42)** : 생성된 base color를 reference와 같은 Lambert 조명으로 칠해 reference 시점에서 본 것. reference와 바로 색을 비교할 수 있음

의자 0c_000

| | reference | TRELLIS.2 | 기존 ③ | 기존 ③+16번 | 기존 ③+28번 | 기존 ③+16+28번 | 기존 ③+짝수 15개 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| A | <img src="../../docs/assets/meetings/20261216/refview/0c_000_A_ref.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_A_orig.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_A_c3.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_A_b16.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_A_b28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_A_b16_28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_A_even15.png" width="120"> |
| B | <img src="../../docs/assets/meetings/20261216/refview/0c_000_B_ref.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_B_orig.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_B_c3.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_B_b16.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_B_b28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_B_b16_28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0c_000_B_even15.png" width="120"> |

조명 18_011

| | reference | TRELLIS.2 | 기존 ③ | 기존 ③+16번 | 기존 ③+28번 | 기존 ③+16+28번 | 기존 ③+짝수 15개 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| A | <img src="../../docs/assets/meetings/20261216/refview/18_011_A_ref.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_A_orig.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_A_c3.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_A_b16.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_A_b28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_A_b16_28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_A_even15.png" width="120"> |
| B | <img src="../../docs/assets/meetings/20261216/refview/18_011_B_ref.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_B_orig.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_B_c3.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_B_b16.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_B_b28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_B_b16_28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/18_011_B_even15.png" width="120"> |

자동차 0b_001

| | reference | TRELLIS.2 | 기존 ③ | 기존 ③+16번 | 기존 ③+28번 | 기존 ③+16+28번 | 기존 ③+짝수 15개 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| A | <img src="../../docs/assets/meetings/20261216/refview/0b_001_A_ref.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_A_orig.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_A_c3.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_A_b16.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_A_b28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_A_b16_28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_A_even15.png" width="120"> |
| B | <img src="../../docs/assets/meetings/20261216/refview/0b_001_B_ref.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_B_orig.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_B_c3.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_B_b16.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_B_b28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_B_b16_28.png" width="120"> | <img src="../../docs/assets/meetings/20261216/refview/0b_001_B_even15.png" width="120"> |

### 2-2. 원인 : 배경 패치가 cross-attention에서 빠져 있었음

| | 입력 이미지 | 배경 패치 어텐션 | 부위 제한 |
| :-- | :-- | :-- | :-- |
| TRELLIS.2 | RGB × 알파 → 배경 검정, RGB만 입력 | 열림 | 없음 |
| 기존 ③ | 같음 | **막힘** | 있음 |
| ③ (수정) | 같음 | 열림 | 있음 |

- **TRELLIS.2** : reference의 배경을 검정으로 칠한 뒤(알파는 물체 주변 자르기와 배경 칠하기에만 씀) 이미지 전체를 DINOv3에 넣음. 따로 가리는 마스크가 없어서 3D 토큰은 cross-attention에서 이미지 토큰 4,101개(전역 5개 + 패치 64×64)를 **검은 배경 패치까지 모두** 봄
- **기존 ③** : 이미지 처리는 TRELLIS.2와 같음. cross-attention에서 3D 토큰마다 **자기 부위가 찍힌 패치만** 보게 함(치아 토큰 → 치아 패치, 잇몸 토큰 → 잇몸 패치. 전역 토큰 5개는 모두 허용). 그런데 배경 패치는 어느 부위에도 속하지 않아서 **결과적으로 어떤 토큰도 배경 패치를 못 봄**(이렇게 막힌 배경 패치 수 : 이미지 패치 4,096개 중 일반 물체 2,411~3,117개(59~76%), 치아 모델 11개 mesh 1,397~2,992개(34~73%)). 의도하지 않은 부작용
- **③ (수정)** : 배경 패치만 모든 토큰에 다시 열어 둠(부위 패치 규칙은 기존 ③과 같음을 assert로 확인). 배경색은 TRELLIS.2와 같은 검정

**어텐션 측정** (seed 42, 30개 block·12 step 평균)

| 대상 | 조건 | 전역 토큰 | 배경 패치 | 자기 부위 패치 | 출력 크기 | 생성 색 |
| :-- | :-- | :-: | :-: | :-: | :-: | :-- |
| 자동차 0b_026 바퀴 토큰 | TRELLIS.2 | 53% | **37%** (14~29번 block 57%) | 2% | 1.23 | 차체 밝기 50.8 |
| | 기존 ③ | 70% | 0% | 30% | **3.41** | 차체 밝기 **22.4** |
| | ③ (수정) | 55% | 42% | 3% | 1.34 | 차체 밝기 44.8 |
| 치아 모델 AKHIE0CJ 치아 토큰 | TRELLIS.2 | 52% | **37%** (14~29번 block 58%) | 6% | 1.59 | 잇몸 채도 42.2 |
| | 기존 ③ | 63% | 0% | 37% | **3.36** | 잇몸 채도 **54.6** |
| | ③ (수정) | 53% | 40% | 7% | 1.58 | 잇몸 채도 40.6 |

출력 크기 = cross-attention 출력 벡터 크기 평균. TRELLIS.2 행은 마스크를 전부 허용하고 계산 경로만 ③과 같게 한 것(TRELLIS.2와 표면 색차 0.13~0.48, latent 차이 1.8% 이하로 같음).

- TRELLIS.2는 검은 배경 패치에 어텐션의 약 37%를 줌. 자기 부위 패치(2~8%)보다 훨씬 많음
- 배경을 막으면 그 몫이 전역 토큰·부위 패치로 몰려 **출력이 2.1~3.5배**. 일반 물체는 어두워지고(차체 50.8 → 22.4), 치아는 밝기는 그대로 채도가 오름(잇몸 42.2 → 54.6). 2-1의 색 이상과 같은 현상
- 배경을 열면 분포·출력 크기가 TRELLIS.2 수준으로 돌아옴

**자동차 0b_026에서 확인** (seed 3개. TRELLIS.2에서 침범이 생기는 형상, 3-1에서 찾음)

<img src="../../docs/assets/meetings/20261216/ref_0b_026.png" width="520">

| 조건 | 바퀴 색조 이동 (TRELLIS.2 대비) | 차체 GT 오차 A / B | 차체 밝기 A (GT 58.8) | 바퀴 채도 A / B (GT 31.1) |
| :-- | :-: | :-: | :-: | :-: |
| TRELLIS.2 | +11.5 (100%) | 11.8 / 19.2 | 55.3 | 17.4 / 6.0 |
| 기존 ③ | +2.2 (20%) | 31.4 / 26.2 | 26.2 | 7.8 / 1.8 |
| ③ (수정) | +10.9 (95%) | 14.1 / 18.4 | 49.6 | 14.0 / 6.0 |

기존 ③에서 침범이 20%로 줄어든 것은 **차 전체가 어두워지고 바퀴가 무채색이 된 결과**(색이 없으니 끌려갈 색조도 없음). 배경을 열면 어두워짐이 사라지고 침범도 95%로 돌아옴.

| | TRELLIS.2 | 기존 ③ | ③ (수정) |
| :-- | :-: | :-: | :-: |
| reference A | <video src="https://github.com/user-attachments/assets/2a8efbed-d574-42fc-8e35-4528b83c3e95" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/d1cd86c9-1b6d-42a1-85d8-aee5546b5395" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/9ee19719-b2b4-44dd-a5fe-5e676fca4ecd" width="300" controls loop muted preload="metadata"></video> |
| reference B | <video src="https://github.com/user-attachments/assets/2d6cb607-efc9-41be-b177-12ff07802e05" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/c5c1b2ca-fe0f-4995-b40c-0faf5920745f" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/87e36ebb-bafe-43e4-89df-c0d057120e37" width="300" controls loop muted preload="metadata"></video> |

### 2-3. 치아 모델 AKHIE0CJ에서 확인

치아 모델 라벨도 배경 패치(2,644개)를 막고 있었으므로 같은 방법으로 열고 다시 생성 : TRELLIS.2, ③, ③+16+28번 × seed 7개(42, 0~5). 기존 ③ 결과는 12/14·12/15 노트(같은 seed). 지표는 12/14 노트와 같음.

| 조건 | 침범 면적 (seed 범위) | 치아 색 오차 | 잇몸 색 오차 | 치아 얼룩 | 잇몸 얼룩 | 치아-잇몸 대비 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| TRELLIS.2 | 26.7% (10.8~48.9) | 17.7 | 8.6 | 1.56 | 1.44 | 18.7 |
| 기존 ③ | 14.3% (8.6~27.1) | 19.0 | 11.9 | 1.53 | 1.04 | 20.2 |
| **③ (수정)** | 19.1% (8.2~40.5) | **15.0** | **9.0** | 1.57 | 1.46 | 22.5 |
| 기존 ③+16+28번 | **6.2%** (3.5~8.9) | 12.6 | 7.5 | 1.25 | 0.87 | 24.4 |
| ③+16+28번 (수정) | 17.2% (7.7~37.2) | 14.5 | 8.0 | 1.20 | 1.14 | 21.0 |

seed 7개 평균, 실패 0/7. 색 오차 = reference 대비 ΔE00. 대비는 클수록, 나머지는 낮을수록 좋음.

<img src="../../docs/assets/meetings/20261216/dental_bg_AKHIE0CJ.png" width="1000">

(seed 42 정면. 위 = PBR, 아래 = albedo. 왼쪽부터 TRELLIS.2, 기존 ③, ③ (수정), 기존 ③+16+28번, ③+16+28번 (수정))

| TRELLIS.2 | 기존 ③ | ③ (수정) | 기존 ③+16+28번 | ③+16+28번 (수정) |
| :-: | :-: | :-: | :-: | :-: |
| <video src="https://github.com/user-attachments/assets/9bdfee13-6c8b-4ff5-a7fe-bfdc5de39c4a" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/48739a27-afcc-4dfd-b925-4907bb06cb2b" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/6155314b-dbd7-410c-b5a8-7b05908cf1ee" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/c0511962-3e70-4afe-a8f3-cf484b7166f2" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/41e02e4d-94c1-4d6d-afc1-d41a70c38ea6" width="190" controls loop muted preload="metadata"></video> |

- **배경을 열면 잇몸·치아 색이 reference에 더 가까워짐** : 잇몸 11.9 → 9.0, 치아 19.0 → 15.0(둘 다 7/7 seed). 기존 ③에서 진한 빨강이던 잇몸(채도 54.6)이 TRELLIS.2 수준(40.6)으로 돌아옴
- **대신 침범은 늘어남** : ③ 14.3% → 19.1%(6/7 seed), ③+16+28번 6.2% → 17.2%(7/7 seed). 수정 후 ③+16+28번은 ③보다 6/7 seed에서 낮지만 차이는 2%p. 두 조건 모두 TRELLIS.2보다는 7/7 seed에서 낮음
- 기존 ③은 TRELLIS.2에 없던 어텐션 분포이고 일반 물체에서는 색을 망가뜨리므로, **이후 ③은 모두 수정한 것(배경 패치 포함)으로 진행**

### 2-4. 수정한 ③으로 다시 적용

2-1과 같은 형상·조건·seed. TRELLIS.2는 2-1과 같음.

| 형상 | 조건 | 보호 색조 이동 (seed 잡음) | A·B 사이 간격 | 목표 GT 오차 A / B |
| :-- | :-- | :-: | :-: | :-: |
| 의자 0c_000 | TRELLIS.2 | +0.3 (3.9) | −3.3 | 4.6 / 12.5 |
| | ③ | +0.3 (4.0) | −3.0 | 4.5 / 13.1 |
| | ③+16번 | +0.5 (4.5) | −3.7 | 4.7 / 13.3 |
| | ③+28번 | +0.8 (5.1) | −3.4 | 4.5 / 12.8 |
| | ③+16+28번 | +0.8 (5.8) | −4.4 | 4.8 / 13.1 |
| | ③+짝수 15개 | +0.4 (4.7) | −4.3 | **9.6 / 16.6** |
| 조명 18_011 | TRELLIS.2 | +0.7 (2.2) | −0.5 | 17.8 / 14.3 |
| | ③ | +0.6 (2.3) | −0.5 | 18.5 / 14.4 |
| | ③+16번 | +0.1 (1.2) | −0.6 | 18.9 / 15.1 |
| | ③+28번 | +1.8 (2.3) | +0.3 | 16.6 / 13.4 |
| | ③+16+28번 | +1.2 (1.2) | +0.2 | 17.2 / 14.1 |
| | ③+짝수 15개 | +2.3 (2.9) | +0.0 | 21.5 / 15.1 |
| 자동차 0b_001 | TRELLIS.2 | +1.9 (5.0) | −0.5 | 6.5 / 16.3 |
| | ③ | +2.1 (5.3) | −1.1 | 6.0 / 15.5 |
| | ③+16번 | +1.7 (4.8) | −1.1 | 5.3 / 18.0 |
| | ③+28번 | +3.2 (5.9) | −1.6 | 7.0 / 13.9 |
| | ③+16+28번 | +3.0 (5.1) | −1.3 | 6.0 / 16.4 |
| | ③+짝수 15개 | **+13.2** (8.7) | **+7.3** | 8.6 / **30.3** |

- **목표 색이 TRELLIS.2 수준으로 돌아옴** : 기존 대비 조명 A ③ 38.5 → 18.5, ③+16번 39.8 → 18.9, 자동차 B ③ 24.5 → 15.5, ③+16번 31.6 → 18.0. 밝기도 TRELLIS.2와 같음(조명 A 갓 ③ 68, 자동차 B 차체 69)
- **보호 효과는 여전히 판단 불가** : TRELLIS.2의 침범이 seed 잡음 안이라 ③·③+16번·③+28번·③+16+28번 모두 TRELLIS.2와 구분되지 않음 → 3절에서 침범이 생기는 형상을 따로 찾음
- **③+짝수 15개는 배경을 열어도 생성을 망침** : 의자 목표 오차 4.6 / 12.5 → 9.6 / 16.6, 자동차 B 16.3 → 30.3, 자동차 0b_001에서 TRELLIS.2에 없던 침범(+13.2, seed 잡음보다 크고 A·B가 겹치지 않음)

**PBR 영상 (seed 42, TRELLIS.2는 2-1과 같음)**

의자 0c_000

| | ③ | ③+16번 | ③+28번 | ③+16+28번 | ③+짝수 15개 |
| :-- | :-: | :-: | :-: | :-: | :-: |
| reference A | <video src="https://github.com/user-attachments/assets/594d9663-4a32-418a-a4ea-f800ac24952e" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/3a46baa7-519e-4538-bd56-e3e1bafe4ea8" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/a680f022-cd1c-4d3b-a80d-b3015a11756e" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/80e10c99-07ba-4c06-929a-19af2fb1fc12" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/b6f4579d-ac41-4179-86fa-ca79dc52a95e" width="190" controls loop muted preload="metadata"></video> |
| reference B | <video src="https://github.com/user-attachments/assets/55b781db-2247-4042-a38b-b95c8d86593a" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/7af9580b-6a87-4bfe-baef-cea77d7c88f0" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/43595bd6-ba18-4056-a8c8-6804cf754b56" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/6df405b5-ad77-4db8-8f92-69494106c952" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/f9c9c6ea-c690-4487-adb4-a845f1f2268a" width="190" controls loop muted preload="metadata"></video> |

조명 18_011

| | ③ | ③+16번 | ③+28번 | ③+16+28번 | ③+짝수 15개 |
| :-- | :-: | :-: | :-: | :-: | :-: |
| reference A | <video src="https://github.com/user-attachments/assets/e79ebbef-0eab-495a-bb66-db1cd7ec3dd1" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/cb2e543d-93a3-49d4-90e4-47d0d916ea91" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/c31f5349-3ac1-4740-884f-17ae837cee7d" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/97b3db63-17fe-4967-b3b1-b589033a4da8" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/80a78b44-4f78-4267-9fc5-b79a223bf04e" width="190" controls loop muted preload="metadata"></video> |
| reference B | <video src="https://github.com/user-attachments/assets/3844a606-968d-4ca1-9d2a-8dd5e63323ef" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/6f328b6a-9fc1-4d86-9256-d329fd1817bc" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/423c5348-0be2-4c0d-a1d8-7f568f1b478d" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/ec32db9c-9f13-4933-a028-165544f97734" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/c9dc231c-4a54-40e4-9d12-d7fb980769c2" width="190" controls loop muted preload="metadata"></video> |

자동차 0b_001

| | ③ | ③+16번 | ③+28번 | ③+16+28번 | ③+짝수 15개 |
| :-- | :-: | :-: | :-: | :-: | :-: |
| reference A | <video src="https://github.com/user-attachments/assets/1321c809-6867-4106-b2d5-1ca71a98bd83" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/9b793676-94d6-4af7-b674-b99a377fa8f2" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/3663454b-91be-4763-8f39-b52c10397553" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/04ea5488-4769-4bb8-800c-525d46897949" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/011632c4-333b-4fa7-aa14-f659ef6855b8" width="190" controls loop muted preload="metadata"></video> |
| reference B | <video src="https://github.com/user-attachments/assets/4fdc5a8b-94b5-4ee3-917b-1af7c7108510" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/ab025a6d-55bf-4b4a-a2ac-3a97b7985eb7" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/b8425f5d-84e1-451e-9889-c5da7794be43" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/46d2e1be-4783-40fd-93a8-eaec514afb59" width="190" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/1bbf2cca-90f2-4a66-a058-68bf6ca3c5b2" width="190" controls loop muted preload="metadata"></video> |

---

## 3. 침범이 생기는 형상에서의 비교

### 3-1. TRELLIS.2에서 침범이 생기는 형상 찾기

TRELLIS.2에서 침범이 생기는 형상을 찾으려고 의자 21개, 조명 16개, 자동차 11개(2절의 3개 + 무작위)를 **TRELLIS.2로만** 생성(A·B × seed 3개 = 288회). 다음 두 조건을 모두 만족하면 침범 후보로 봄

- 보호 색조 이동이 seed 잡음의 2배보다 큼(최소 2)
- 목표 색 쪽으로 움직인 보호 부위 표면점 비율이 seed끼리 비교할 때보다 5%p 이상 많음(일부 점만 튀는 경우 제외)

**보이는 면만 쓰는 이유**

- 처음에는 보호 부위 **모든 표면점**으로 쟀더니 의자 0c_150 하나가 후보로 나옴(색조 이동 5.7, seed 잡음 1.3). 그런데 보면 **의자 안쪽에 묻혀 어디서도 안 보이는 속 프레임(보호 부위의 29%)만 노랗게 칠해진 것**이었고(+39.5), 눈에 보이는 면은 그대로(+0.8)
- 안 보이는 면은 렌더에 나오지 않고 모델도 근거 없이 채우는 곳이라, **64개 방향 중 하나에서라도 보이는 표면점만** 쓰도록 바꿈(이후 모든 지표 같음) → 이 기준으로는 엄격 기준(seed 잡음 2배)을 넘는 형상 0개

<img src="../../docs/assets/meetings/20261216/screen_0c_150_B.png" width="600">

**지표로는 후보였지만 침범이 아니었던 예** (0c_150, reference B. 열 = GT, seed 42, 0, 1 / 행 = 시점 5개) : 눈에 보이는 곳은 좌석만 노랗고 등받이·다리·프레임은 GT처럼 검정·회색 그대로

| 형상 | 보호 부위 | 색조 이동 (보이는 면) | seed 잡음 | 모든 표면점 |
| :-- | :-- | :-: | :-: | :-: |
| **자동차 0b_026** | 바퀴 | **+11.5** | 6.1 | +11.5 |
| 자동차 0b_009 | 바퀴 | +7.0 | 8.3 | +6.4 |
| 의자 0c_3f3 | 등받이, 다리 | +6.1 | 7.8 | +5.8 |
| 조명 18_0ad | 받침 | +31.8 | 39.7 | +31.9 |
| 자동차 0b_00d | 바퀴 | +17.6 | 24.9 | +17.4 |
| 의자 0c_150 | 등받이, 다리 | +0.2 | 1.2 | +5.7 |

- **0b_026** : 2배 기준(12.2)은 못 넘지만 A 결과 3개(−9.4, −4.8, −9.4)와 B 결과 3개(+0.8, +6.8, +3.2)가 겹치지 않음. 차체를 파랑으로 바꾼 B에서 적갈색 바퀴가 검정·남색으로 바뀜. **경계에서 번지지 않고 바퀴 전체가 고르게 이동**
- 18_0ad, 0b_00d는 seed마다 색이 크게 달라 판단 불가. 나머지 대부분은 −3~+3

<img src="../../docs/assets/meetings/20261216/wheel_0b_026.png" width="800">

**실제 침범이라는 근거** (0b_026 앞바퀴 확대, reference 시점, 기본색) : GT 바퀴는 B에서도 적갈색 그대로인데, TRELLIS.2 생성 결과는 seed 3개 모두 B에서 바퀴가 차체 파랑을 따라 검정·남색으로 바뀜(색조 이동 +10.8~+13.0, GT +0.1)

<img src="../../docs/assets/meetings/20261216/screen_0b_026_toward.png" width="900">

**침범의 모양** (0b_026 바퀴 픽셀의 색조 이동 지도. 빨강 = 목표 색 쪽, 회색 = 차체. 열 = GT, 같은 seed의 A → B 3개, 같은 reference의 seed 차이 2개 / 행 = 시점 5개. reference는 2-2) : A → B(+11~+14)가 seed만 바꾼 경우(+5~+7)보다 확실히 크고, 경계 근처만이 아니라 **바퀴 전체가 고르게** 빨강 → 번짐이 아니라 부위 전체의 이동

### 3-2. 0b_026 조건 비교 : 색이 넘어오는 통로

0b_026 × A·B × seed 3개. ③과 치아 모델에서 쓴 block별 전역 차단에 더해, 통로를 가르려고 두 조건을 추가함.

| 조건 | 내용 |
| :-- | :-- |
| ③+16번 / +28번 / +16+28번 / +짝수 15개 | 그 block에서 **모든 3D 토큰**의 전역 토큰 5개를 막음 |
| ③+전역 전부 차단 | 30개 block 전부에서 모든 토큰의 전역 토큰 차단 |
| ③+self 제한 | self-attention도 같은 부위 토큰끼리만(허용 비율 55.7%) |

| 조건 | 바퀴 색조 이동 (TRELLIS.2 대비) | A·B 사이 간격 | 바퀴 GT 오차 A / B | 바퀴 채도 A / B | 차체 GT 오차 A / B | 차체 A↔B 변화 | 차체 밝기 A |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| TRELLIS.2 | +11.5 (100%) | +5.5 | 13.2 / 23.1 | 17.4 / 6.0 | 11.8 / 19.2 | 42.9 | 55.3 |
| ③ | +10.9 (95%) | +3.3 | 14.0 / 24.1 | 14.0 / 6.0 | 14.1 / 18.4 | 42.6 | 49.6 |
| ③+16번 | +14.4 (126%) | +4.6 | 13.7 / 24.3 | 14.3 / 9.4 | 15.8 / 18.5 | 43.6 | 46.4 |
| ③+28번 | +12.6 (110%) | +4.7 | 14.4 / 24.3 | 14.4 / 6.3 | 13.7 / 17.4 | 43.9 | 50.2 |
| ③+16+28번 | +16.1 (140%) | +5.9 | 14.0 / 24.5 | 14.8 / 9.4 | 15.2 / 17.8 | 45.3 | 47.5 |
| ③+짝수 15개 | +17.3 (151%) | +8.1 | 16.7 / 22.1 | 15.0 / 6.7 | 20.5 / 17.7 | 34.6 | 40.5 |
| ③+전역 전부 차단 | +6.2 (54%) | −1.1 | 22.3 / 26.5 | 12.0 / 7.0 | 31.8 / 36.5 | **15.2** | 28.1 |
| ③+self 제한 | **+34.4 (300%)** | +19.7 | 15.9 / 29.5 | 15.5 / 27.7 | 15.7 / 17.5 | 39.3 | 47.3 |

GT : 바퀴 채도 31.1, 차체 밝기 A 58.8, 차체 A↔B 변화 48.0.

- **③만으로는 침범이 그대로(95%)** : 바퀴 토큰이 차체 패치를 못 봐도 같음 → 통로는 이미지 패치가 아님
- **block별 전역 차단은 침범을 키움(110~151%)** : 차체 토큰도 전역 토큰을 잃기 때문. 치아 모델(기존 ③)에서 침범을 줄인 16+28번과 반대
- **전역 전부 차단은 생성이 무너짐** : A·B 모두 같은 어두운 올리브색(차체 A↔B 변화 15.2). 색조 이동 감소도 이 때문 → reference 색은 주로 전역 토큰으로 들어옴
- **self 제한은 침범 3배** : B에서 바퀴가 파랑·보라(채도 27.7). 차체 토큰과 정보를 못 주고받자 바퀴 토큰이 전역 토큰에 더 의존한 것으로 추정. self-attention은 바퀴를 바퀴답게 유지하는 쪽
- → 통로는 **전역 토큰**. 모든 토큰에서 막으면 차체도 망가지므로 바퀴 토큰에서만 막아 봄(3-3)

<img src="../../docs/assets/meetings/20261216/wheel_0b_026_conds.png" width="1000">

(앞바퀴 확대, reference 시점, 기본색, seed 42. 아래 숫자 = 이 칸 바퀴의 색조 이동, 위 표는 seed 3개·모든 시점 평균이라 조금 다름) : ③과 block별 전역 차단은 B에서 바퀴가 TRELLIS.2처럼 검정. 전역 전부 차단은 A·B 모두 같은 갈색 얼룩(생성이 무너짐), self 제한은 B에서 바퀴가 보라색

### 3-3. 바퀴 토큰만 전역 차단

③ 위에서 **바퀴 비트를 가진 토큰(혼합 포함 1,332 / 9,843개)의 행에서만** 전역 토큰 5개를 막음(차체 토큰은 그대로). 막는 block 30개 전부 / 16+28번 × A·B × seed 3개.

| 조건 | 바퀴 색조 이동 (TRELLIS.2 대비) | A·B 사이 간격 | 바퀴 GT 오차 A / B | 바퀴 채도 A / B | 차체 GT 오차 A / B | 차체 A↔B 변화 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| TRELLIS.2 | +11.5 (100%) | +5.5 | 13.2 / 23.1 | 17.4 / 6.0 | 11.8 / 19.2 | 42.9 |
| ③ | +10.9 (95%) | +3.3 | 14.0 / 24.1 | 14.0 / 6.0 | 14.1 / 18.4 | 42.6 |
| **③+바퀴만 전역 차단 (30개)** | **+5.1 (44%)** | **−2.6** | **9.3 / 14.2** | **20.8 / 11.6** | 18.2 / 18.8 | 38.9 |
| ③+바퀴만 전역 차단 (16+28번) | +12.4 (108%) | +4.2 | 14.6 / 24.4 | 13.8 / 7.0 | 13.2 / 18.1 | 42.1 |

- **처음으로 보호 부위를 실제로 지키는 조건** : B에서도 바퀴가 GT처럼 적갈색(TRELLIS.2는 검정). 색조 이동이 seed 잡음 안(A·B가 겹침), 바퀴 GT 오차 13.2 / 23.1 → 9.3 / 14.2
- 무채색화가 아님 : 바퀴 채도가 오히려 GT 쪽으로 오름(A 17.4 → 20.8). 차체는 reference를 따라감(A↔B 변화 38.9, TRELLIS.2 42.9)
- **30개 block 전부에서 막아야 함** : 16+28번만은 효과 없음(108%)
- 대가 : 차체가 조금 어두워지고 A 차체 오차 11.8 → 18.2. 바퀴에 녹슨 듯한 얼룩. B 바퀴 채도가 아직 A보다 낮음(11.6 ↔ 20.8)

<img src="../../docs/assets/meetings/20261216/wheel_0b_026_gP.png" width="900">

(앞바퀴 확대, reference 시점, 기본색, seed 42) : 바퀴만 전역 차단(30개)에서만 B 바퀴가 GT처럼 적갈색으로 남음. 대신 녹슨 듯한 얼룩. 16+28번만 막으면 TRELLIS.2와 같이 검정

### 3-4. 다른 형상에서 재현

3-1에서 0b_026 다음으로 색조 이동이 컸던 두 형상에 같은 방법(보호 부위 토큰만 전역 차단)을 적용. 조건 3개(TRELLIS.2, ③, ③+보호 부위만 전역 차단 30개 block) × A·B × seed 3개.

| | 자동차 0b_009 (차체 → 노랑, 보호 = 바퀴) | 의자 0c_3f3 (좌석 → 노랑, 보호 = 등받이·다리) |
| :-- | :-: | :-: |
| reference A, B | <img src="../../docs/assets/meetings/20261216/ref_0b_009.png" width="400"> | <img src="../../docs/assets/meetings/20261216/ref_0c_3f3.png" width="400"> |
| 보호 부위 토큰 (전역 차단 대상) | 1,132 (13%) | **7,886 (67%)** |
| 보호 부위 패치 | 120 | 990 |

| 형상 | 조건 | 보호 색조 이동 (TRELLIS.2 대비) | A·B 사이 간격 | seed 잡음 | 보호 GT 오차 A / B | 목표 GT 오차 A / B | 목표 A↔B 변화 / GT |
| :-- | :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 0b_009 | TRELLIS.2 | +7.0 (100%) | +1.6 | 8.3 | 13.2 / 17.6 | 7.8 / 17.6 | 59.8 / 86.5 |
| | ③ | +9.0 (129%) | +4.0 | 7.1 | 12.3 / 17.8 | 8.1 / 15.8 | 61.9 / 86.5 |
| | ③+보호 부위만 전역 차단 | +2.9 (42%) | −1.3 | 4.8 | 19.9 / 21.5 | 7.8 / 17.7 | 60.5 / 86.5 |
| 0c_3f3 | TRELLIS.2 | +6.1 (100%) | +1.2 | 7.7 | 16.6 / 15.4 | 17.9 / 35.9 | 30.3 / 47.6 |
| | **③** | **−0.1 (−2%)** | −2.3 | 3.5 | **14.8 / 13.8** | 18.1 / 35.2 | 32.2 / 47.6 |
| | ③+보호 부위만 전역 차단 | −4.8 (−80%) | −14.7 | 10.8 | 25.4 / 24.3 | 22.1 / **50.6** | 25.1 / 47.6 |

<img src="../../docs/assets/meetings/20261216/repro_0b_009.png" width="600"> <img src="../../docs/assets/meetings/20261216/repro_0c_3f3.png" width="600">

(albedo. 왼쪽 0b_009, 오른쪽 0c_3f3. 열 = GT, TRELLIS.2, ③, ③+보호 부위만 전역 차단 / 행 = reference A의 reference 시점·+90°, reference B의 같은 시점. seed 42)

두 형상 모두 **TRELLIS.2부터 GT보다 어둡게 생성**하므로 그림이 어두움(배경 패치와 무관, ③도 같은 수준). 보이는 면 평균 밝기 L\* : 0b_009 B GT 72 → TRELLIS.2 52~57 / ③ 54~58, 0c_3f3 B GT 47 → TRELLIS.2 26~34 / ③ 25~34(seed 3개)

- **0b_009는 판단 불가** : TRELLIS.2의 색조 이동(+7.0)이 seed 잡음(8.3) 안. GT 남색 바퀴가 모든 조건에서 검정. 보호 부위만 전역 차단하면 색조 이동은 42%지만 **바퀴 GT 오차는 나빠짐**(회갈색으로 밝아짐)
- **0c_3f3은 ③만으로 침범이 사라짐** : TRELLIS.2에서는 등받이가 좌석 색을 따라감(A 어두운 갈색, B 올리브색). ③은 A·B 모두 GT처럼 초록, 보호 GT 오차도 줄어듦. 목표 부위 그대로 → **이 의자의 통로는 이미지 패치**(등받이 토큰이 좌석 패치를 봄)
- **0c_3f3에서 보호 부위만 전역 차단하면 생성이 나빠짐** : 보호 토큰이 67%라 의자 대부분이 전역 토큰을 잃음. 등받이 회녹색, 다리 청록색, 좌석 검정(목표 B 오차 35.9 → 50.6). −80%도 이 변화 때문
- **종합 : 통로는 형상마다 다름.** 0b_026(바퀴, 작은 부위)은 전역 토큰, 0c_3f3(등받이, reference에 넓게 보임)은 이미지 패치. ③은 세 형상 모두 목표 부위를 해치지 않음. 보호 부위만 전역 차단은 보호 부위가 작은 0b_026에서만 이득(형상 2개에서의 추정)

**PBR 영상 (seed 42)**

자동차 0b_009

| | GT | TRELLIS.2 | ③ | ③+보호 부위만 전역 차단 (30개) |
| :-- | :-: | :-: | :-: | :-: |
| reference A | <video src="https://github.com/user-attachments/assets/3363b49a-a5b0-4801-967a-025b07a9614a" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/c738bbe2-b1b5-479f-94a3-b41a9b9dd8fd" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/6ddeb926-f642-4629-94b0-7a0d857fe35d" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/a23ed227-cd4c-45d2-9925-9feb24788fb8" width="300" controls loop muted preload="metadata"></video> |
| reference B | <video src="https://github.com/user-attachments/assets/9b57bd2b-53e6-49fc-835f-25fbf777371f" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/4fba1410-9373-4914-ac3c-c4d78f28da20" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/539777d2-875e-49ad-8588-0170bc89b77b" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/fd27f13b-b46a-4c13-8ead-2017fbe9d366" width="300" controls loop muted preload="metadata"></video> |

의자 0c_3f3

| | GT | TRELLIS.2 | ③ | ③+보호 부위만 전역 차단 (30개) |
| :-- | :-: | :-: | :-: | :-: |
| reference A | <video src="https://github.com/user-attachments/assets/82770f63-ca74-45f2-9fc6-a5ad46d8d745" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/630c79e4-1fd7-4bd9-a953-1fb9a8eed1bc" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/84eeb70d-3b31-4830-babd-61943f23b8fd" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/7722284c-46a9-41ae-9158-a55ffc32bc64" width="300" controls loop muted preload="metadata"></video> |
| reference B | <video src="https://github.com/user-attachments/assets/377729e3-811a-4777-8713-8c736a951f19" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/5a1d7b47-c37a-4b5e-adda-db07001b642c" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/dadefa96-55d1-4a8f-8d72-6b3baf7cc793" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/fb222170-c0e1-49a9-bd47-45e5d0ca9570" width="300" controls loop muted preload="metadata"></video> |

### 3-5. 설계 지표(L_spill)로 다시 보기

배경을 연 결과 전체(2-4, 3-2~3-4)에 설계 지표를 그대로 계산. 같은 seed의 A 결과·B 결과 쌍으로 계산해 seed 3개 평균. GT A·B 쌍을 넣으면 모두 0, 모든 실행에서 수치 오류 없음.

- **L_spill** = 보호 부위 ΔE00(A 결과, B 결과) 평균. 괄호 = seed 잡음(같은 reference의 다른 seed 결과끼리 같은 값)
- **색조 / 밝기** : L_spill을 밝기를 뺀 ΔE00과 |ΔL\*|로 나눈 것
- **경계 인접 / 내부** : 목표 부위까지 거리가 대각선 1% 미만 / 이상인 보호 부위 표면점
- **가려진 면** : 64개 방향 어디서도 안 보이는 보호 부위 표면점(나머지 열은 모든 표면점)
- **목표 GT 오차** : 목표 부위 ΔE00(생성, GT), A·B 평균. **무늬 오차** : reference 시점 목표 부위 안 밝기 기울기의 |생성 − GT|

| 형상 | 조건 | L_spill (seed 잡음) | 색조 / 밝기 | 경계 인접 / 내부 | 가려진 면 | 목표 GT 오차 | 무늬 오차 |
| :-- | :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 의자 0c_000 | TRELLIS.2 | 7.7 (5.9) | 1.2 / 10.7 | 10.7 / 7.6 | 11.5 | 8.7 | 2.5 |
|  | ③ | 7.6 (6.4) | 1.1 / 10.6 | 10.6 / 7.5 | 11.1 | 8.9 | 2.5 |
|  | ③+16번 | 8.0 (6.0) | 1.2 / 11.1 | 10.9 / 7.9 | 12.3 | 9.1 | 2.6 |
|  | ③+28번 | 7.5 (6.7) | 1.5 / 10.4 | 10.6 / 7.4 | 11.4 | 8.8 | 2.5 |
|  | ③+16+28번 | 7.7 (6.3) | 1.4 / 10.7 | 10.8 / 7.6 | 12.2 | 9.0 | 2.5 |
|  | ③+짝수 15개 | 7.4 (8.0) | 1.4 / 9.6 | 10.4 / 7.3 | 11.7 | 13.0 | 3.7 |
| 조명 18_011 | TRELLIS.2 | 7.6 (9.1) | 1.5 / 7.2 | 9.5 / 7.6 | 9.8 | 16.2 | 0.8 |
|  | ③ | 10.9 (9.3) | 1.6 / 10.7 | 12.1 / 10.8 | 11.5 | 16.6 | 0.8 |
|  | ③+16번 | 11.8 (9.3) | 1.4 / 12.0 | 14.1 / 11.8 | 13.6 | 17.2 | 0.8 |
|  | ③+28번 | 10.9 (9.5) | 2.5 / 10.6 | 11.6 / 10.9 | 11.4 | 15.2 | 0.8 |
|  | ③+16+28번 | 11.4 (8.9) | 1.6 / 12.0 | 13.5 / 11.4 | 13.4 | 15.8 | 0.8 |
|  | ③+짝수 15개 | 7.7 (9.9) | 2.8 / 7.6 | 11.8 / 7.7 | 13.7 | 18.3 | 0.9 |
| 자동차 0b_001 | TRELLIS.2 | 8.9 (24.6) | 2.9 / 9.5 | 9.1 / 8.9 | 9.0 | 12.0 | 0.9 |
|  | ③ | 8.8 (26.4) | 3.4 / 8.8 | 9.2 / 8.7 | 8.8 | 11.3 | 0.9 |
|  | ③+16번 | 8.1 (27.5) | 3.3 / 8.1 | 9.3 / 8.0 | 7.9 | 12.3 | 0.9 |
|  | ③+28번 | 9.0 (25.4) | 4.1 / 8.6 | 9.8 / 8.9 | 9.0 | 11.0 | 0.9 |
|  | ③+16+28번 | 8.5 (26.5) | 4.0 / 8.1 | 9.7 / 8.4 | 8.3 | 11.9 | 0.9 |
|  | ③+짝수 15개 | 12.2 (14.1) | 9.6 / 7.3 | 10.8 / 12.3 | 11.9 | 20.4 | 1.3 |
| 자동차 0b_026 | TRELLIS.2 | 13.2 (10.5) | 12.5 / 6.7 | 13.1 / 13.2 | 13.5 | 18.3 | 4.7 |
|  | ③ | 12.8 (9.8) | 12.4 / 5.2 | 12.5 / 12.9 | 13.2 | 17.8 | 4.6 |
|  | ③+16번 | 14.1 (10.4) | 13.6 / 4.6 | 13.1 / 14.3 | 14.1 | 18.4 | 4.7 |
|  | ③+28번 | 13.7 (10.0) | 13.1 / 5.9 | 13.4 / 13.7 | 14.1 | 17.0 | 4.5 |
|  | ③+16+28번 | 15.1 (10.6) | 14.6 / 5.5 | 14.4 / 15.2 | 15.2 | 17.5 | 4.7 |
|  | ③+짝수 15개 | 14.8 (9.3) | 14.6 / 4.4 | 14.4 / 15.0 | 14.8 | 19.6 | 4.4 |
|  | ③+전역 전부 차단 | 8.3 (13.8) | 7.8 / 3.9 | 8.2 / 8.3 | 8.2 | 34.2 | 9.4 |
|  | ③+self 제한 | 22.9 (15.0) | 22.4 / 5.5 | 23.5 / 22.8 | 25.1 | 18.0 | 4.6 |
|  | **③+보호 부위만 전역 차단 (30개)** | **7.6** (11.7) | 7.4 / 2.1 | 8.1 / 7.5 | 7.8 | 20.2 | 4.8 |
|  | ③+보호 부위만 전역 차단 (16+28번) | 13.4 (10.4) | 13.0 / 4.8 | 12.9 / 13.6 | 13.8 | 17.4 | 4.5 |
| 자동차 0b_009 | TRELLIS.2 | 7.1 (7.0) | 5.5 / 5.4 | 10.8 / 6.5 | 6.0 | 14.5 | 2.5 |
|  | ③ | 8.7 (7.9) | 7.3 / 5.6 | 12.2 / 8.2 | 7.4 | 13.7 | 2.5 |
|  | ③+보호 부위만 전역 차단 (30개) | 6.3 (12.0) | 5.2 / 4.7 | 6.6 / 6.3 | 6.3 | 14.5 | 2.6 |
| 의자 0c_3f3 | TRELLIS.2 | 6.7 (12.4) | 5.0 / 5.3 | 8.3 / 6.7 | 2.0 | 26.9 | 9.8 |
|  | **③** | **3.5** (11.0) | 3.0 / 2.2 | 5.7 / 3.5 | 2.0 | 26.6 | 10.2 |
|  | ③+보호 부위만 전역 차단 (30개) | 5.2 (15.6) | 4.6 / 2.8 | 6.0 / 5.2 | 5.1 | 36.4 | 14.0 |

- **일반 물체 3개(2-4)의 L_spill 7~12는 대부분 밝기 변화** (색조 1~4). 조명 ③ 계열에서 7.6 → 10.9~11.8로 오른 것도 밝기(7.2 → 10.6~12.0)라 색조 이동과 같은 결론(침범 없음). 예외는 자동차 ③+짝수 15개(색조 9.6), 2-4의 침범 +13.2와 일치
- **0b_026은 L_spill이 거의 색조** (13.2 중 12.5) → 실제 침범. 보호 부위만 전역 차단(30개) 13.2 → 7.6(−42%)으로 색조 이동(44%)과 같은 결과. 전역 전부 차단도 8.3이지만 목표 GT 오차 18.3 → 34.2, 무늬 오차 4.7 → 9.4로 생성이 무너진 결과. self 제한은 22.9로 커짐
- **경계 인접과 내부가 비슷함** (0b_026 TRELLIS.2 13.1 / 13.2) → 경계에서 번지는 게 아니라 부위 전체가 이동(3-1과 같음). 0b_009 TRELLIS.2만 경계 인접이 큼(10.8 / 6.5)
- **0c_3f3 ③은 6.7 → 3.5** 로 색조 이동 결론과 같음. 보호 부위만 전역 차단은 5.2지만 목표 GT 오차 26.9 → 36.4, 무늬 오차 9.8 → 14.0
- seed 잡음은 다른 seed끼리 비교라 같은 seed 쌍인 L_spill보다 큰 경우가 많음(자동차 0b_001 8.9 vs 24.6) → 침범 여부를 가르는 기준으로는 느슨함

---

## 참고

- 일반 물체의 지표는 보호 부위 색조 이동(ΔE 단위)으로, 치아 모델의 침범 면적(%)과 다름. 0b_026의 침범도 경계에서 번지는 형태가 아니라 부위 전체의 이동
- 스크리닝 기준(seed 잡음의 2배)은 엄격해서 0b_026도 못 넘음. seed 3개끼리 A·B가 겹치지 않는지를 함께 봄
- 조명 18_011은 크림색 갓이 주황·빨강으로 나와 목표 오차가 큼(원인 미확인)
- 어텐션 측정은 seed 42 한 번
- PBR 영상 : forest.exr 환경광, 768×768, 120프레임(15fps). 카메라 거리 치아 모델 2.0, 일반 물체 1.9
