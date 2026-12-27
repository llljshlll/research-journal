# Surface Adapter : 생성 결과 위에 부위 간 간섭을 줄이는 표면 보정을 학습

TRELLIS.2와 ③의 출력 위에 작은 표면 보정 모델을 붙여 학습함. 목표는 reference의 목표 부위 외관(색·거칠기·무늬)은 더 정확히 전달하고, 다른 부위는 덜 움직이게 하는 것. 교수님 변경대로 치아 모델로 먼저 학습·평가함 : 치아 1개로 학습이 되는지 확인(2절), 치아 7개로 학습하고 안 쓴 3개로 평가(3절), 같은 모델로 평가 치아 3개와 lower의 realistic reference 평가(4절). 변경 전에 키트 기본값(소파로 학습, 치아로 평가)으로 돌린 결과는 범주 간 실험으로 5절에 둠

## 핵심

1. **합성 재질에서는 목표 부위 전달과 보호 부위 보존이 동시에 좋아짐** (3절)
   - 학습에 안 쓴 치아 3개 모두에서, 목표 부위 오차가 ③의 절반 아래(12.6 → 5.3), 보호 부위 변화가 약 1/15(3.93 → 0.27)
   - reference에 가려진 면도 보이는 면과 같은 수준으로 좋아짐
2. **제안 방법의 핵심 항(계수 지도)은 기여가 확인되지 않음** (3절)
   - 이 항을 뺀 모델이 치아 3개 모두에서 색은 조금 더 좋음. 거칠기만 제안 방법이 조금 나음
   - TRELLIS.2와 ③의 차이를 입력에서 빼도 거의 같아서, 생성을 두 번 하는 이점도 아직 없음
3. **평균색은 정답에 가깝게 맞추지만 무늬는 지움** (3절)
   - 줄무늬 재질에서 출력의 무늬 세기가 정답의 1/4 이하
4. **realistic reference에서도 부위 간 간섭은 사라지고 전달은 커지지만, 색이 크게 밝아짐** (4·5절)
   - 평가 치아 3개, 잇몸 색만 바꾼 reference : 잇몸이 바꾼 색을 따라간 정도 ③ 0.48 → 1.00, 치아 색 변화 2.80 → 0.22, 잇몸색이 도는 치아 면적 8.1 → 0%. 가려진 면도 같은 수준
   - lower, 치아 색만 바꾼 reference : 잇몸 반대 이동 −0.47 → 0.00
   - 대신 치아·잇몸이 reference보다 훨씬 밝고 창백함(평가 치아 3개 잇몸 밝기 reference 60, ③ 47, 제안 74). 소파로 학습한 모델도 소파·셔츠 reference에서 똑같이 바래고 결이 사라짐
5. **같은 학습 데이터로 절대값만 학습한 비교 실행이 realistic reference 외관에 가장 가까움** (4절)
   - 평가 치아 3개에서 밝기 치아 69·잇몸 61(reference 70·60). 치아 색 변화 0.69로 간섭도 ③의 1/4
   - 편집 쌍 항(목표·보호)을 쓴 실행은 계수 지도 유무와 관계없이 모두 밝기가 +11\~14 넘침. 따라서 밝기 과다는 학습 정답·조명 차이만으로는 설명되지 않고, 편집 쌍 학습과 함께 나타남
   - 다만 합성 재질에서는 절대값만이 보호 부위가 제안의 약 4배 움직임(1.01 vs 0.27)

**용어**

- **TRELLIS.2** : 기본 모델. **③** : 3D의 각 부위가 reference의 같은 부위만 보도록 cross-attention을 제한한 방법(배경과 이미지 전체 정보는 둘 다 봄)
- **제안** : 이번에 학습한 표면 보정 모델(Surface Adapter). TRELLIS.2와 ③을 같은 초기 잡음으로 한 번씩 생성한 뒤, 표면점마다 최종 기본색과 거칠기를 고침
- **합성 재질** : 메쉬 위에 수식으로 만든 색·거칠기·줄무늬. 표면 전체에서 정답을 알 수 있음
- **목표 부위 / 보호 부위** : reference에서 재질을 바꾼 부위 / 바꾸지 않은 부위
- **목표 부위 오차** : 출력과 정답의 색차(ΔE00) 평균. 낮을수록 좋음
- **보호 부위 변화** : 다른 부위만 바꿨을 때 이 부위의 출력이 움직인 색차(ΔE00). 0이 가장 좋음
- **따라간 정도 / 잇몸 반대 이동 / 잇몸색 면적** : 12/22 노트와 같음. 정답이 없는 realistic reference에서 씀
- **보이는 면 / 가려진 면** : reference 카메라에서 그 표면이 직접 보이는지
- 모든 생성은 seed 42 한 회. 4절 평가 치아 realistic reference만 이미 있는 seed 0·1·42 생성 결과를 다시 씀

## 1. 무엇을 학습하나

- TRELLIS.2는 그대로 두고, 출력 위의 작은 모델(학습 파라미터 25,948개)만 학습함
- **입력** : reference 한 장으로 TRELLIS.2와 ③을 같은 초기 잡음으로 생성하고, 표면점 20만 개에서 색·거칠기를 읽음
  - 같은 부위 안의 가까운 점 8개·48개 평균으로 넓은 색(low), 중간 결(mid), 세부 결(high)로 나눔
  - 각 표면점은 reference에서 자기 부위 안의 조각 32개만 읽음(치아 점은 치아 조각, 잇몸 점은 잇몸 조각)
- **출력** : 세 대역마다 ③을 얼마나 키울지, TRELLIS.2와 ③의 차이를 얼마나 섞을지 두 계수를 정하고 작은 보정을 더함. 처음에는 ③과 똑같은 출력에서 시작함. 금속성은 ③ 그대로
- **학습 데이터** : 메쉬는 그대로 두고 치아·잇몸에 합성 재질을 입혀, 한 부위만 바꾼 reference 네 장(원래, 치아만, 잇몸만, 둘 다)을 만듦
  - 재질 묶음마다 바꾸는 속성이 다름 : 색, 거칠기, 줄무늬 방향, 셋 다
  - reference는 위 45°에서 빛 두 개로 렌더한 합성 이미지(그림자 없음). 정답은 같은 수식으로 계산한 표면점의 조명 없는 기본색과 거칠기
- **손실** : 정답과의 절대 오차, 목표 부위가 정답만큼 바뀌는지, 보호 부위가 안 움직이는지(가중치 2), 둘 다 바꿀 때의 상호작용, 이웃 점과의 색 차이(세부 결), 계수 지도 항의 합
  - **계수 지도** : 네 장의 정답 변화로 점마다 이상적인 두 계수를 미리 풀어 두고, 모델의 계수가 이를 따르게 하는 항. 학습 때만 씀
- **추론** : reference 한 장, 생성 두 번, 보정 한 번. 정답이나 편집 쌍은 쓰지 않음

<details>
<summary><b>손실과 비교 실행</b></summary>

| 항 | 가중치 | 내용 |
| :-- | :-: | :-- |
| 재구성 | 1 | 네 장 모두 출력과 정답의 차이 |
| 목표 | 1 | 편집 전후 출력 변화가 정답 변화와 같도록(목표 부위) |
| 보호 | 2 | 편집 전후 출력 변화가 0이 되도록(보호 부위) |
| 동시 편집 | 0.25 | 둘 다 바꾼 결과가 한쪽씩 바꾼 효과의 합과 맞도록 |
| 세부 | 0.5 | 같은 부위 두 점의 색 차이가 정답과 같도록 |
| 계수 지도 | 0.1 | 정답으로 미리 푼 계수와 예측 계수의 차이(제안에만) |

- 차이는 L\*·a\*·b\*를 100으로 나눈 값의 절대 오차 평균에 거칠기 오차 × 0.25를 더해 잼
- 학습 : 1,200회 갱신, 한 번에 표면점 512개(치아·잇몸 반씩, 보이는 면·가려진 면을 고르게) × 네 장. AdamW, 학습률 0.001

| 실행 | 바꾼 점 | 판정할 질문 |
| :-- | :-- | :-- |
| 제안 | 전체 | 목표 전달과 보호 부위 보존이 함께 좋아지는가 |
| 계수 지도 제거 | 계수 지도 항만 뺌 | 계수 지도가 기여하는가 |
| 절대값만 | 재구성과 세부 항만 | 편집 쌍 학습이 필요한가 |
| ③만 입력 | TRELLIS.2와 ③의 차이를 입력에서 0으로 | 생성을 두 번 할 이유가 있는가 |

- 비교 방법 : TRELLIS.2, ③, 두 결과 평균, 평균색 보정(③ 결과의 부위 평균 a\*b\*를 reference 부위 평균에 맞추고 세부는 그대로 둠)

</details>

## 2. 치아 1개로 학습이 되는지 확인

- 치아 모델 1개(12/22 노트의 lower)의 재질 4묶음으로 학습하고, 같은 치아의 다른 재질 4묶음으로 평가함
- 손실이 0.48에서 0.05 안팎으로 내려감. 학습 재질에서 목표 부위 오차 ③ 16.9 → 3.7

| 학습에 안 쓴 재질 | TRELLIS.2 | ③ | 제안 |
| :-- | :-: | :-: | :-: |
| 목표 부위 오차 (가려진 면) | 15.6 (15.8) | 14.9 (15.2) | 5.4 (5.5) |
| 보호 부위 변화 (가려진 면) | 4.18 (4.35) | 4.30 (4.48) | 0.45 (0.47) |

- 학습이 정상으로 이루어지는 것을 확인하고 3절로 넘어감

## 3. 치아 모델 7개로 학습, 안 쓴 3개로 평가

- 치아 모델 10개(12/22 노트의 lower는 뺌)를 무작위로 7개 학습, 3개 평가로 나눔. 치아마다 재질 4묶음(색, 거칠기, 줄무늬, 셋 다)
- 평가 치아는 학습 치아와 다른 재질 묶음을 씀

| 평가 치아 3개 평균 | TRELLIS.2 | ③ | 제안 |
| :-- | :-: | :-: | :-: |
| 목표 부위 오차 : 전체 / 가려진 면 | 12.2 / 12.1 | 12.6 / 12.7 | **5.3 / 5.5** |
| 목표 부위 거칠기 오차 | 0.164 | 0.166 | **0.079** |
| 보호 부위 변화 : 전체 / 가려진 면 | 4.00 / 4.03 | 3.93 / 3.97 | **0.27 / 0.26** |

- 치아 3개 모두 목표 부위 오차와 보호 부위 변화가 함께 줄어듦(③ 대비 목표 −7.3, 보호 −3.7, 3/3)
- 가려진 면과 보이는 면이 거의 같음(목표 5.5 / 5.2, 보호 0.26 / 0.27)
- 12/22 노트의 lower(학습에 안 씀)에서도 같은 경향 : 목표 14.9 → 5.5, 보호 4.30 → 0.35

**가장 잘 된 사례** : 색 묶음에서 치아만 바꾼 reference. 목표 부위 오차 ③ 19.6 → 5.0

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_FJPU30RL_D10.png" width="150" alt="치아만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_E0_labial.png" width="150" alt="치아만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_E0_lingual.png" width="150" alt="치아만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_ON_labial.png" width="150" alt="치아만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_ON_lingual.png" width="150" alt="치아만 바꿈, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_projected_labial.png" width="150" alt="치아만 바꿈, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_projected_lingual.png" width="150" alt="치아만 바꿈, 제안, 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_GT_labial.png" width="150" alt="치아만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D10_GT_lingual.png" width="150" alt="치아만 바꿈, 정답, 뒤쪽"> |

- TRELLIS.2와 ③은 잇몸이 정답보다 훨씬 진하고 붉음. 제안은 치아·잇몸 색이 정답에 가까움

**가장 덜 된 사례** : 줄무늬 묶음. 목표 부위 오차 ③ 11.2 → 7.6으로 개선 폭이 가장 작음

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_0166M778_D10.png" width="150" alt="치아만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_E0_labial.png" width="150" alt="치아만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_E0_lingual.png" width="150" alt="치아만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_ON_labial.png" width="150" alt="치아만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_ON_lingual.png" width="150" alt="치아만 바꿈, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_projected_labial.png" width="150" alt="치아만 바꿈, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_projected_lingual.png" width="150" alt="치아만 바꿈, 제안, 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_GT_labial.png" width="150" alt="치아만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D10_GT_lingual.png" width="150" alt="치아만 바꿈, 정답, 뒤쪽"> |

- 정답의 잇몸에는 뚜렷한 줄무늬가 있지만 제안 결과에는 거의 없음. TRELLIS.2와 ③에도 무늬가 약하게만 남음

| 같은 부위 이웃 점과의 밝기 차이(무늬 세기) | 정답 | ③ | 제안 |
| :-- | :-: | :-: | :-: |
| 줄무늬 묶음 : 치아 / 잇몸 | 1.17 / 1.34 | 2.29 / 0.92 | 0.28 / 0.17 |
| 셋 다 바꾼 묶음 : 치아 / 잇몸 | 1.01 / 1.51 | 2.13 / 1.14 | 0.26 / 0.21 |

- ③의 치아는 정답보다 결이 강하고(생성 모델 자체의 결), 제안은 정답보다 훨씬 약함

<details>
<summary><b>다른 그림 : 같은 사례의 원래 재질·잇몸만 바꾼 결과, 다른 평가 치아</b></summary>

가장 잘 된 사례, 원래 재질

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **원래 재질**<br><img src="../../docs/assets/meetings/20261227/csa/ref_FJPU30RL_D00.png" width="150" alt="원래 재질 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D00_E0_labial.png" width="150" alt="원래 재질, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D00_E0_lingual.png" width="150" alt="원래 재질, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D00_ON_labial.png" width="150" alt="원래 재질, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D00_ON_lingual.png" width="150" alt="원래 재질, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D00_projected_labial.png" width="150" alt="원래 재질, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D00_projected_lingual.png" width="150" alt="원래 재질, 제안, 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D00_GT_labial.png" width="150" alt="원래 재질, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D00_GT_lingual.png" width="150" alt="원래 재질, 정답, 뒤쪽"> |

가장 잘 된 사례, 잇몸만 바꿈

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_FJPU30RL_D01.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D01_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D01_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D01_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D01_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D01_projected_labial.png" width="150" alt="잇몸만 바꿈, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D01_projected_lingual.png" width="150" alt="잇몸만 바꿈, 제안, 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D01_GT_labial.png" width="150" alt="잇몸만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/FJPU30RL_D01_GT_lingual.png" width="150" alt="잇몸만 바꿈, 정답, 뒤쪽"> |

가장 덜 된 사례, 원래 재질

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **원래 재질**<br><img src="../../docs/assets/meetings/20261227/csa/ref_0166M778_D00.png" width="150" alt="원래 재질 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D00_E0_labial.png" width="150" alt="원래 재질, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D00_E0_lingual.png" width="150" alt="원래 재질, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D00_ON_labial.png" width="150" alt="원래 재질, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D00_ON_lingual.png" width="150" alt="원래 재질, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D00_projected_labial.png" width="150" alt="원래 재질, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D00_projected_lingual.png" width="150" alt="원래 재질, 제안, 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D00_GT_labial.png" width="150" alt="원래 재질, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/0166M778_D00_GT_lingual.png" width="150" alt="원래 재질, 정답, 뒤쪽"> |

세 번째 평가 치아, 색 묶음

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **치아만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_01J4YSDX_D10.png" width="150" alt="치아만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_E0_labial.png" width="150" alt="치아만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_E0_lingual.png" width="150" alt="치아만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_ON_labial.png" width="150" alt="치아만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_ON_lingual.png" width="150" alt="치아만 바꿈, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_projected_labial.png" width="150" alt="치아만 바꿈, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_projected_lingual.png" width="150" alt="치아만 바꿈, 제안, 뒤쪽"> |
|  | 정답 | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_GT_labial.png" width="150" alt="치아만 바꿈, 정답, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/01J4YSDX_D10_GT_lingual.png" width="150" alt="치아만 바꿈, 정답, 뒤쪽"> |

</details>

<details>
<summary><b>세부 수치 : 치아별, 비교 실행</b></summary>

**치아별 (전체 / 가려진 면)**

| 평가 치아 | 지표 | TRELLIS.2 | ③ | 평균색 보정 | 제안 |
| :-- | :-- | :-: | :-: | :-: | :-: |
| 1 | 목표 부위 오차 | 11.20 / 10.73 | 10.68 / 10.38 | 9.75 / 9.46 | 5.85 / 6.11 |
| 1 | 보호 부위 변화 | 3.86 / 3.85 | 3.92 / 3.95 | 3.58 / 3.61 | 0.24 / 0.23 |
| 2 | 목표 부위 오차 | 13.63 / 13.75 | 14.43 / 14.65 | 11.65 / 11.80 | 5.03 / 5.13 |
| 2 | 보호 부위 변화 | 3.61 / 3.62 | 3.34 / 3.33 | 3.08 / 3.05 | 0.27 / 0.27 |
| 3 | 목표 부위 오차 | 11.66 / 11.81 | 12.73 / 12.98 | 11.13 / 11.31 | 5.10 / 5.18 |
| 3 | 보호 부위 변화 | 4.53 / 4.62 | 4.52 / 4.63 | 3.33 / 3.48 | 0.29 / 0.29 |

- 평가 치아 1 = 가장 덜 된 사례의 치아, 2 = 가장 잘 된 사례의 치아

**재질 묶음별 (평가 치아 3개 평균, ③ → 제안)**

| 묶음 | 목표 부위 오차 | 보호 부위 변화 |
| :-- | :-: | :-: |
| 색 | 14.8 → 4.6 | 5.29 → 0.30 |
| 거칠기 | 11.3 → 4.5 | 3.93 → 0.29 |
| 줄무늬 | 11.9 → 6.2 | 1.40 → 0.16 |
| 셋 다 | 12.5 → 6.0 | 5.08 → 0.32 |

**비교 실행 (평가 치아 3개 평균)**

| 실행 | 목표 부위 오차 | 편집량 오차 | 목표 거칠기 오차 | 보호 부위 변화 |
| :-- | :-: | :-: | :-: | :-: |
| ③ | 12.62 | 11.86 | 0.166 | 3.93 |
| 평균색 보정 | 10.84 | 8.00 | 0.166 | 3.33 |
| 제안 | 5.33 | 4.81 | 0.079 | 0.27 |
| 계수 지도 제거 | 5.15 | 4.74 | 0.083 | 0.20 |
| 절대값만 | 4.56 | 6.02 | 0.075 | 1.01 |
| ③만 입력 | 5.45 | 4.65 | 0.085 | 0.19 |

- 편집량 오차 : 편집 전후 출력 변화와 정답 변화의 차이(ΔE)
- 계수 지도 제거가 제안보다 목표 −0.18, 보호 −0.06으로 조금 나음(3/3). 제안은 거칠기만 조금 나음
- ③만 입력도 제안과 거의 같음
- 절대값만 학습하면 절대 오차는 가장 낮지만 보호 부위가 4배 더 움직여, 편집 쌍 학습은 보호에 필요함
- 평균색 보정은 ③보다 조금 나을 뿐이라, 제안의 개선은 평균색 맞추기만으로는 나오지 않음

</details>

## 4. realistic reference로 평가

- 3절 모델을 realistic reference에 그대로 씀. 정답이 없어 12/22 노트 지표와, reference 대비 부위 평균 밝기·채도로 잼

### 평가 치아 3개 : 잇몸 색만 바꾼 reference

- reference : 12/19 노트의 치아 R01(기존 치아 실험에서 Gemini로 만든 realistic 이미지)과, 여기서 잇몸 색조만 옮긴 이미지(a\* +16, b\* −12, 밝기 그대로). 목표 부위는 잇몸, 보호 부위는 치아
- 새로 생성하지 않고, 이미 있는 TRELLIS.2·③ 결과(초기값 seed 0·1·42)에 보정만 적용함. 치아별로 평균한 뒤 3개 평균

| 평가 치아 3개 평균 | TRELLIS.2 | ③ | 평균색 보정 | 제안 | 계수 지도 제거 | 절대값만 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| 잇몸 따라간 정도 (가려진 잇몸) | 0.49 (0.49) | 0.48 (0.48) | 1.00 (1.00) | **1.00 (1.00)** | 1.00 (1.00) | 0.92 (0.92) |
| 치아 반대 이동 | −0.08 | −0.08 | 0.00 | 0.01 | 0.00 | −0.01 |
| 치아 색 변화 ΔE00 (가려진 치아) | 2.91 (2.92) | 2.80 (2.84) | 2.31 (2.36) | **0.22 (0.28)** | 0.19 (0.24) | 0.69 (0.69) |
| 잇몸색이 도는 치아 면적 (가려진 치아) | 10.2% (19.7%) | 8.1% (14.5%) | 14.7% (28.3%) | **0% (0%)** | 0% (0%) | 0.2% (0.3%) |
| 치아 밝기 L\* (reference 70) | 63 | 65 | 65 | 82 | 81 | **69** |
| 잇몸 밝기 L\* (reference 60) | 49 | 47 | 47 | 74 | 73 | **61** |
| 치아 채도 C\* (reference 16) | 27 | 27 | 16 | 24 | 23 | 21 |
| 잇몸 채도 C\* (reference 27) | 39 | 39 | 27 | 34 | 33 | 30 |

- **간섭과 전달이 함께 좋아짐** : 잇몸에 바꾼 색이 거의 그대로 반영되고(③ 0.48 → 1.00), 치아 색 변화는 ③의 1/10 이하. 가려진 면도 같은 수준이고 치아 3개·초기값 3개 모두 같은 방향
- 반응이 약해져 침범만 줄어든 경우가 아님. 잇몸 반응은 오히려 ③의 두 배
- 평균색 보정은 따라간 정도는 1.00이지만 치아 색 변화가 크고, 잇몸색 면적은 ③보다 늘어남(8.1 → 14.7%)
- **제안은 밝기가 틀림** : 치아 +12, 잇몸 +14로 reference보다 밝아 창백함. TRELLIS.2와 ③은 반대로 어둡고 채도가 높음(치아가 누렇고 잇몸이 진함)
- **절대값만은 밝기·채도가 reference에 가장 가까움**. 간섭도 ③의 1/4이고 잇몸색 면적은 거의 0
- 편집 쌍 항을 쓴 세 실행(제안, 계수 지도 제거, ③만 입력)은 밝기가 모두 같은 수준으로 넘침(③만 입력 치아 83, 잇몸 73)

**평가 치아 3 (③의 잇몸색 면적이 가장 큰 치아)**

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_01J4YSDX_B.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_projected_labial.png" width="150" alt="잇몸만 바꿈, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_projected_lingual.png" width="150" alt="잇몸만 바꿈, 제안, 뒤쪽"> |
|  | 절대값만 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_absolute_labial.png" width="150" alt="잇몸만 바꿈, 절대값만, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_B_absolute_lingual.png" width="150" alt="잇몸만 바꿈, 절대값만, 뒤쪽"> |

- TRELLIS.2와 ③은 잇몸이 reference보다 붉고 진함. 제안은 치아·잇몸이 모두 하얗게 바램. 절대값만은 분홍 잇몸과 흰 치아가 reference와 가장 비슷함

<details>
<summary><b>다른 평가 치아, 원래 reference, 세부 수치</b></summary>

**평가 치아 2 (3절 가장 잘 된 사례의 치아)**

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_FJPU30RL_B.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_projected_labial.png" width="150" alt="잇몸만 바꿈, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_projected_lingual.png" width="150" alt="잇몸만 바꿈, 제안, 뒤쪽"> |
|  | 절대값만 | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_absolute_labial.png" width="150" alt="잇몸만 바꿈, 절대값만, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_FJPU30RL_B_absolute_lingual.png" width="150" alt="잇몸만 바꿈, 절대값만, 뒤쪽"> |

**평가 치아 1 (3절 가장 덜 된 사례의 치아)**

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **잇몸만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_0166M778_B.png" width="150" alt="잇몸만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_E0_labial.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_E0_lingual.png" width="150" alt="잇몸만 바꿈, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_ON_labial.png" width="150" alt="잇몸만 바꿈, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_ON_lingual.png" width="150" alt="잇몸만 바꿈, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_projected_labial.png" width="150" alt="잇몸만 바꿈, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_projected_lingual.png" width="150" alt="잇몸만 바꿈, 제안, 뒤쪽"> |
|  | 절대값만 | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_absolute_labial.png" width="150" alt="잇몸만 바꿈, 절대값만, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_0166M778_B_absolute_lingual.png" width="150" alt="잇몸만 바꿈, 절대값만, 뒤쪽"> |

**평가 치아 3, 원래 reference**

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **원래 reference**<br><img src="../../docs/assets/meetings/20261227/csa/ref_r01_01J4YSDX_A.png" width="150" alt="원래 reference reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_E0_labial.png" width="150" alt="원래 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_E0_lingual.png" width="150" alt="원래 reference, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_ON_labial.png" width="150" alt="원래 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_ON_lingual.png" width="150" alt="원래 reference, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_projected_labial.png" width="150" alt="원래 reference, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_projected_lingual.png" width="150" alt="원래 reference, 제안, 뒤쪽"> |
|  | 절대값만 | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_absolute_labial.png" width="150" alt="원래 reference, 절대값만, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/r01_01J4YSDX_A_absolute_lingual.png" width="150" alt="원래 reference, 절대값만, 뒤쪽"> |

**치아별 (③ / 제안 / 절대값만, 초기값 3개 평균)**

| 평가 치아 | 잇몸 따라간 정도 | 치아 색 변화 | 잇몸색 면적 | 치아 밝기 (reference) | 잇몸 밝기 (reference) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| 1 | 0.41 / 1.04 / 0.91 | 2.31 / 0.16 / 0.57 | 4.1 / 0 / 0.1% | 64 / 81 / 69 (69) | 48 / 71 / 60 (58) |
| 2 | 0.55 / 0.94 / 0.94 | 2.55 / 0.22 / 0.73 | 8.1 / 0 / 0% | 61 / 82 / 67 (71) | 45 / 75 / 61 (63) |
| 3 | 0.48 / 1.02 / 0.91 | 3.56 / 0.27 / 0.75 | 12.2 / 0 / 0.4% | 68 / 83 / 71 (71) | 49 / 74 / 62 (60) |

**초기값별 치아 색 변화 (평가 치아 3개 평균, ③ → 제안)** : seed 0 2.69 → 0.20, seed 1 2.62 → 0.21, seed 42 3.11 → 0.23

**다른 치아의 같은 reference (③ / 제안 / 절대값만)**

| 치아 | 치아 색 변화 | 잇몸색 면적 | 치아 밝기 (reference) | 잇몸 밝기 (reference) |
| :-- | :-: | :-: | :-: | :-: |
| 학습 치아 7개 평균 | 2.13 / 0.17 / 0.59 | 9.0 / 0 / 0.1% | 64 / 85 / 72 (74) | 44 / 73 / 60 (59) |
| lower (학습에 안 씀) | 4.04 / 0.33 / 0.93 | 16.0 / 0 / 0% | 61 / 84 / 74 (70) | 46 / 69 / 59 (54) |

- 학습에 쓴 치아에서도 제안은 밝기가 +11\~15 넘침. 절대값만은 reference와 −2\~+5 차이

</details>

### lower : 치아만 / 잇몸만 바꾼 reference

- 3절 모델을 12/22 노트의 realistic reference(정면·사선·위쪽, 치아만 / 잇몸만 바꾼 것)에 그대로 씀. 정답이 없어 12/22 지표로 잼

| 세 방향 평균 | TRELLIS.2 | ③ | 제안 |
| :-- | :-: | :-: | :-: |
| 치아만 바꿈 : 따라간 정도 (가려진 치아) | 0.55 (0.45) | 0.63 (0.55) | 0.70 (0.71) |
| 치아만 바꿈 : 잇몸 반대 이동 (가려진 잇몸) | −0.41 (−0.38) | −0.47 (−0.45) | **0.00 (0.00)** |
| 잇몸만 바꿈 : 따라간 정도 | 0.85 | 0.90 | 0.84 |
| 잇몸만 바꿈 : 치아 반대 이동 | −0.13 | −0.24 | 0.01 |
| 잇몸색이 도는 치아 면적 (가려진 치아) | 22.3% (37.2%) | 10.4% (20.9%) | 0% (0%) |
| 치아 밝기 L\* (reference 78) | 52 | 54 | **90** |
| 잇몸 밝기 L\* (reference 63) | 39 | 37 | **77** |

- 부위 간 간섭은 거의 없어짐. 가려진 치아에도 바꾼 색이 보이는 치아만큼 반영됨
- 대신 전체가 reference보다 크게 밝아져 잇몸이 창백함. 잇몸색 면적 0%도 잇몸까지 밝아진 영향이 섞여 있음

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **정면 0°**<br><img src="../../docs/assets/meetings/20261227/csa/ref_real_front_D10.png" width="150" alt="정면 0° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_E0_labial.png" width="150" alt="정면 0°, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_E0_lingual.png" width="150" alt="정면 0°, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_ON_labial.png" width="150" alt="정면 0°, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_ON_lingual.png" width="150" alt="정면 0°, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_projected_labial.png" width="150" alt="정면 0°, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D10_projected_lingual.png" width="150" alt="정면 0°, 제안, 뒤쪽"> |

<details>
<summary><b>다른 방향과 원래 reference</b></summary>

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **사선 45°**<br><img src="../../docs/assets/meetings/20261227/csa/ref_real_oblique_D10.png" width="150" alt="사선 45° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/real_oblique_D10_E0_labial.png" width="150" alt="사선 45°, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_oblique_D10_E0_lingual.png" width="150" alt="사선 45°, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/real_oblique_D10_ON_labial.png" width="150" alt="사선 45°, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_oblique_D10_ON_lingual.png" width="150" alt="사선 45°, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/real_oblique_D10_projected_labial.png" width="150" alt="사선 45°, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_oblique_D10_projected_lingual.png" width="150" alt="사선 45°, 제안, 뒤쪽"> |

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **위쪽 90°**<br><img src="../../docs/assets/meetings/20261227/csa/ref_real_top_D10.png" width="150" alt="위쪽 90° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/real_top_D10_E0_labial.png" width="150" alt="위쪽 90°, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_top_D10_E0_lingual.png" width="150" alt="위쪽 90°, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/real_top_D10_ON_labial.png" width="150" alt="위쪽 90°, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_top_D10_ON_lingual.png" width="150" alt="위쪽 90°, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/real_top_D10_projected_labial.png" width="150" alt="위쪽 90°, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_top_D10_projected_lingual.png" width="150" alt="위쪽 90°, 제안, 뒤쪽"> |

정면, 원래 reference

| reference | 방법 | 앞니 정면 | 뒤쪽 |
| :-: | :-- | :-: | :-: |
| **정면 0°**<br><img src="../../docs/assets/meetings/20261227/csa/ref_real_front_D00.png" width="150" alt="정면 0° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/real_front_D00_E0_labial.png" width="150" alt="정면 0°, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D00_E0_lingual.png" width="150" alt="정면 0°, TRELLIS.2, 뒤쪽"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/real_front_D00_ON_labial.png" width="150" alt="정면 0°, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D00_ON_lingual.png" width="150" alt="정면 0°, ③, 뒤쪽"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/real_front_D00_projected_labial.png" width="150" alt="정면 0°, 제안, 앞니 정면"> | <img src="../../docs/assets/meetings/20261227/csa/real_front_D00_projected_lingual.png" width="150" alt="정면 0°, 제안, 뒤쪽"> |

</details>

## 5. 범주 간 실험 : 소파로 학습한 모델 (교수님 변경 전 키트 기본값)

- 소파 1개의 합성 재질 4묶음으로 학습하고, 치아 합성 재질·realistic reference, 12/22 Part Appearance의 소파·셔츠 reference에 씀
- 소파 reference는 학습 소파와 같은 형상이라 진단용. 셔츠는 학습에 안 쓴 물체

| 소파로 학습한 모델 | ③ | 제안 |
| :-- | :-: | :-: |
| 치아 합성 재질 : 목표 부위 오차 / 보호 부위 변화 | 14.9 / 4.30 | 6.1 / 1.12 |
| 치아 realistic reference : 잇몸 반대 이동 | −0.36 | −0.07 |
| 평가 치아 3개 R01 : 치아 색 변화 / 잇몸 밝기 (reference 60) | 2.80 / 47 | 1.01 / 64 |
| 소파 좌판 밝기 L\* (reference 26) | 15 | 53 |
| 셔츠 앞판 밝기 L\* (reference 60) | 57 | 73 |
| 소파 좌판 재질 구분 (가죽 / 패브릭) | 0.76 | 0.03 |
| 셔츠 앞판 재질 구분 (가로 / 세로 줄무늬) | 1.12 | 0.63 |

- **재질 구분** : 출력의 결이 자기 reference에 다른 reference보다 얼마나 더 가까운지. 0이면 두 재질의 결이 구분 안 됨
- 치아에서는 3절보다 덜하지만 같은 방향으로 좋아짐
- 소파·셔츠에서는 색이 바래고 가죽·패브릭 결과 셔츠 줄무늬가 사라짐. **가장 크게 나빠진 사례**

**소파 : 좌판만 바꾼 reference**

| reference | 방법 | 앞쪽 (좌판) | 뒤쪽 (등받이) |
| :-: | :-- | :-: | :-: |
| **좌판만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_sofa_M10.png" width="150" alt="좌판만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_E0_front.png" width="150" alt="소파 좌판만 바꿈, TRELLIS.2, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_E0_back.png" width="150" alt="소파 좌판만 바꿈, TRELLIS.2, back"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_ON_front.png" width="150" alt="소파 좌판만 바꿈, ③, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_ON_back.png" width="150" alt="소파 좌판만 바꿈, ③, back"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_mean_ab_front.png" width="150" alt="소파 좌판만 바꿈, 평균색 보정, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_mean_ab_back.png" width="150" alt="소파 좌판만 바꿈, 평균색 보정, back"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_projected_front.png" width="150" alt="소파 좌판만 바꿈, 제안, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M10_projected_back.png" width="150" alt="소파 좌판만 바꿈, 제안, back"> |

**셔츠 : 앞판 줄무늬 방향만 바꾼 reference**

| 방법 | 가로 줄무늬 reference | 세로 줄무늬 reference |
| :-- | :-: | :-: |
| reference | <img src="../../docs/assets/meetings/20261227/csa/ref_shirt_H.png" width="150" alt="가로 줄무늬 reference"> | <img src="../../docs/assets/meetings/20261227/csa/ref_shirt_V.png" width="150" alt="세로 줄무늬 reference"> |
| TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/shirt_H_E0_front.png" width="150" alt="셔츠 H, TRELLIS.2"> | <img src="../../docs/assets/meetings/20261227/csa/shirt_V_E0_front.png" width="150" alt="셔츠 V, TRELLIS.2"> |
| ③ | <img src="../../docs/assets/meetings/20261227/csa/shirt_H_ON_front.png" width="150" alt="셔츠 H, ③"> | <img src="../../docs/assets/meetings/20261227/csa/shirt_V_ON_front.png" width="150" alt="셔츠 V, ③"> |
| 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/shirt_H_mean_ab_front.png" width="150" alt="셔츠 H, 평균색 보정"> | <img src="../../docs/assets/meetings/20261227/csa/shirt_V_mean_ab_front.png" width="150" alt="셔츠 V, 평균색 보정"> |
| 제안 | <img src="../../docs/assets/meetings/20261227/csa/shirt_H_projected_front.png" width="150" alt="셔츠 H, 제안"> | <img src="../../docs/assets/meetings/20261227/csa/shirt_V_projected_front.png" width="150" alt="셔츠 V, 제안"> |

- TRELLIS.2와 ③은 가죽·패브릭 결과 줄무늬 방향이 reference대로 나옴. 제안은 색이 연해지고 결과 줄무늬가 거의 사라짐

<details>
<summary><b>소파 : 다른 reference</b></summary>

| reference | 방법 | 앞쪽 (좌판) | 뒤쪽 (등받이) |
| :-: | :-- | :-: | :-: |
| **원래 재질**<br><img src="../../docs/assets/meetings/20261227/csa/ref_sofa_M00.png" width="150" alt="원래 재질 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_E0_front.png" width="150" alt="소파 원래 재질, TRELLIS.2, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_E0_back.png" width="150" alt="소파 원래 재질, TRELLIS.2, back"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_ON_front.png" width="150" alt="소파 원래 재질, ③, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_ON_back.png" width="150" alt="소파 원래 재질, ③, back"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_mean_ab_front.png" width="150" alt="소파 원래 재질, 평균색 보정, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_mean_ab_back.png" width="150" alt="소파 원래 재질, 평균색 보정, back"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_projected_front.png" width="150" alt="소파 원래 재질, 제안, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M00_projected_back.png" width="150" alt="소파 원래 재질, 제안, back"> |

| reference | 방법 | 앞쪽 (좌판) | 뒤쪽 (등받이) |
| :-: | :-- | :-: | :-: |
| **등받이만 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_sofa_M01.png" width="150" alt="등받이만 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_E0_front.png" width="150" alt="소파 등받이만 바꿈, TRELLIS.2, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_E0_back.png" width="150" alt="소파 등받이만 바꿈, TRELLIS.2, back"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_ON_front.png" width="150" alt="소파 등받이만 바꿈, ③, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_ON_back.png" width="150" alt="소파 등받이만 바꿈, ③, back"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_mean_ab_front.png" width="150" alt="소파 등받이만 바꿈, 평균색 보정, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_mean_ab_back.png" width="150" alt="소파 등받이만 바꿈, 평균색 보정, back"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_projected_front.png" width="150" alt="소파 등받이만 바꿈, 제안, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M01_projected_back.png" width="150" alt="소파 등받이만 바꿈, 제안, back"> |

| reference | 방법 | 앞쪽 (좌판) | 뒤쪽 (등받이) |
| :-: | :-- | :-: | :-: |
| **둘 다 바꿈**<br><img src="../../docs/assets/meetings/20261227/csa/ref_sofa_M11.png" width="150" alt="둘 다 바꿈 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_E0_front.png" width="150" alt="소파 둘 다 바꿈, TRELLIS.2, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_E0_back.png" width="150" alt="소파 둘 다 바꿈, TRELLIS.2, back"> |
|  | ③ | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_ON_front.png" width="150" alt="소파 둘 다 바꿈, ③, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_ON_back.png" width="150" alt="소파 둘 다 바꿈, ③, back"> |
|  | 평균색 보정 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_mean_ab_front.png" width="150" alt="소파 둘 다 바꿈, 평균색 보정, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_mean_ab_back.png" width="150" alt="소파 둘 다 바꿈, 평균색 보정, back"> |
|  | 제안 | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_projected_front.png" width="150" alt="소파 둘 다 바꿈, 제안, front"> | <img src="../../docs/assets/meetings/20261227/csa/sofa_M11_projected_back.png" width="150" alt="소파 둘 다 바꿈, 제안, back"> |

</details>

## 6. 지침서 판단 기준

| 지침서 기준 | 이번 결과 |
| :-- | :-- |
| 목표 재질 전달과 보호 부위 보존이 함께 좋아지는가 | 합성 재질에서는 해당됨(치아 3/3, 가려진 면 포함). realistic reference에서는 간섭이 사라지고 바꾼 색도 더 따라가지만(평가 치아 3/3, 가려진 면 포함), 밝기가 크게 틀어짐. 밝기는 절대값만 학습한 실행이 가장 맞음 |
| 보호·목표 부위가 함께 둔해지면 실패 | 색 반응은 해당 안 됨(realistic reference에서 잇몸 반응 ③ 0.48 → 1.00). 무늬는 해당됨. 평균색은 전달되지만 줄무늬와 결이 정답의 1/4 이하로 줄어듦 |
| 계수 지도를 빼서 이점이 없으면 계수 학습의 기여를 주장하지 않음 | 이점 없음. 뺀 쪽이 색에서 조금 나음 → 기여 주장 보류 |
| 생성 두 번의 비용 | ③만 입력과 거의 같아 아직 정당화 안 됨 |
| 평균색만 보정한 결과가 동등하면 재질 전이 주장 보류 | 합성 재질에서는 제안이 평균색 보정보다 크게 나음(10.8 → 5.3). 다만 무늬 소실 때문에 재질 전이 주장은 보류 |

<details>
<summary><b>지침서 양식 항목 : 지표 정의, 입력과 재현 기록</b></summary>

**지표 정의**

| 지표 | 뜻 | 좋은 방향 |
| :-- | :-- | :-: |
| **목표 부위 오차** | 목표 부위 표면점에서 출력과 정답의 ΔE00 평균. 네 장, 묶음 4개 평균 | 낮게 |
| **편집량 오차** | 편집 전후 출력 변화와 정답 변화의 차이(Lab 거리) | 낮게 |
| **거칠기 오차** | 출력과 정답 거칠기의 절대 오차(0\~1) | 낮게 |
| **보호 부위 변화** | 다른 부위만 바꾼 두 장 사이에서 이 부위 표면점의 ΔE00 평균. 편집 4쌍 평균 | 0 |
| **무늬 세기** | 같은 부위의 가까운 이웃 점과의 L\* 차이 평균 | 정답에 가깝게 |
| **재질 구분** | 출력 결 특징(밝기 세부 변화의 세기·방향)이 자기 reference에 다른 reference보다 가까운 정도 | 크게 |
| **따라간 정도 / 잇몸 반대 이동 / 잇몸색 면적** | 12/22 노트와 같음 | 1 / 0 / 낮게 |
| **보이는 면 / 가려진 면** | reference 카메라에서 표면점이 직접 보이는지 | |
| **치아별 짝 비교** | 같은 치아에서 제안 − 비교 방법 차이. 치아 단위로 셈(묶음·장은 치아 안에서 평균) | |

**입력과 재현 기록**

| 항목 | 기록 |
| :-- | :-- |
| 가중치 / 장치 | TRELLIS.2-4B / RTX 4070 SUPER, 최대 메모리 4.2GB |
| 키트 코드 변경 | 원본 그대로. 학습 확인과 치아 7/3 분할은 키트 명령의 인자로만 지정 |
| 치아 분할 | 치아 모델 10개(lower 제외)를 무작위(seed 0)로 7 / 3. 학습 재질 묶음 index 0\~3, 평가 4\~7 |
| 합성 reference | 위 45° 직교 렌더, 512px, 빛 두 개(GGX 근사), 그림자·간접광 없음, 금속성 0. 치아 11개 모두 preview로 시점·부위 확인 |
| 정답 | 같은 재질 수식을 표면점 20만 개 위치에서 계산한 기본색(sRGB)과 거칠기. 가려진 면에도 정답 있음 |
| 생성 수 / 실패 | 학습 확인 32회, 치아 7/3 320회, 소파 학습 pilot 64회 / 실패 0. 초기값 seed 42. 치아 R01 평가는 새 생성 없이 기존 결과(치아 11개 × 2장 × 2방법 × seed 0·1·42) 재사용 |
| 학습 | 1,200회 갱신, 표면점 512개 × 네 장, AdamW 학습률 0.001, 학습 seed 47, 같은 초기화 |
| 실행 시간 | 학습 확인 11.5분. 치아 7/3 전체 92분 : 생성 약 76분(샘플링만 49분), 학습 실행당 약 1.2분, 평가 실행당 약 1.7분. 소파 학습 pilot 22.6분. 치아 R01 평가 8.4분(보정과 지표 계산만) |
| reference 한 장 처리 | TRELLIS.2 약 9초 + ③ 약 10초(샘플링) + 보정 1\~2초. 치아 기준 |
| 렌더 | 모든 방법을 같은 방식으로 그림 : 표면점 값을 512³ 복셀에 옮겨(같은 부위 점 4개 거리 가중 평균) 12/22 노트와 같은 조명·카메라로 PBR 렌더. 그래서 TRELLIS.2와 ③ 그림도 GLB 렌더보다 조금 부드러움 |
| 미수행 | 소파·셔츠 같은 범주 안 학습·평가, 합성 재질에서 여러 초기값, 사람 판정, 외부 방법 비교 |
| 환자 식별 정보 | 그림과 표에는 스캔 형상 렌더와 합성·realistic reference뿐 |

</details>
