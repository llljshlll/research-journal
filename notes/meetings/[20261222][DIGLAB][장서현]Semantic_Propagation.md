# Semantic Propagation : reference에서 안 보이는 치아에도 치아 외관이 전달되는가

치아 앞면만 보이는 reference 한 장을 넣었을 때, reference에 안 보이는 앞니 뒷면과 어금니에도 치아 외관이 전달되고, 잇몸은 원래 외관을 유지하는지 확인함. 지침서 순서대로 세 실험을 함 : 기존 결과를 reference에 보이는 면과 가려진 면으로 나눠 다시 잼(1절), 같은 치아를 세 방향에서 본 reference로 생성(2절), 한 reference에서 치아 부분을 점점 가림(3절)

## 핵심

1. **③은 reference에 보이는 치아와 안 보이는 치아 모두에서 잇몸색이 도는 것을 줄임** (2절)
   - 잇몸색이 도는 치아 면적이 TRELLIS.2의 약 절반이 됨(세 방향 평균 15.7 → 8.8%)
   - 비교한 36쌍(reference 방향 3 × 입력 reference 4 × 생성 3회) 중 35쌍에서 ③이 낮음
2. **reference에 안 보이는 치아에도 치아 외관이 전달됨** (1·2절)
   - 앞니 앞면만 보이는 정면 reference에서도, 안 보이는 앞니 뒷면·어금니에도 바꾼 색이 보이는 치아만큼 반영됨
   - 덜 반영되는 곳은 주로 잇몸과 맞닿은 경계 근처임
3. **reference에 치아가 적게 보일수록 치아 전체에 바꾼 색이 덜 반영됨** (3절)
   - 어금니를 가리면 가린 어금니뿐 아니라 남은 앞니에도 바꾼 색이 덜 반영되고, 치아에 잇몸색이 조금 더 섞임
4. **남은 문제 : 치아 색을 바꾸면 잇몸이 반대 방향으로 밀림** (1·2·3절)
   - reference에 보이는 잇몸과 안 보이는 잇몸에서 비슷하게 일어나고, ③을 쓰거나 reference의 치아 부분을 가려도 줄지 않음
   - 학습으로 해결해야 할 문제일 가능성이 있지만, 치아 모델 1개에서만 본 결과라 학습 여부 판단은 보류함

**용어**

- **TRELLIS.2** : 기본 모델. **③** : 3D의 치아는 reference의 치아 부분만, 3D의 잇몸은 reference의 잇몸 부분만 보도록 cross-attention을 제한한 방법(배경과 이미지 전체 정보는 둘 다 봄)
- **따라간 정도** : reference에서 치아(또는 잇몸) 색을 살짝 바꿨을 때, 출력의 같은 부위 색이 같은 방향으로 바뀐 비율. 1이면 바꾼 만큼 그대로 반영됨
- **잇몸 반대 이동** : 치아 색만 바꿨는데 잇몸 색이 반대 방향으로 바뀐 비율. 0이 가장 좋고, 음수로 클수록 잇몸이 더 많이 밀린 것
- **잇몸색 면적** : 출력 치아 중 치아색보다 잇몸색에 더 가까운 표면 비율(이전 노트의 색조 기준). 낮을수록 좋음
- **보이는 면 / 가려진 면** : 입력 reference의 카메라에서 그 표면이 직접 보이는지
- 모든 수치는 생성 3회(seed 0·1·42) 평균. 그림은 seed 42 한 회. 치아 모델은 lower 1개로 실험

## 1. 기존 결과를 보이는 면과 가려진 면으로 나눠 다시 잼

- 새로 생성하지 않고 12/22 치아 결과를 다시 잼. 기존 reference에서 표면마다 reference에 보였는지 나눠서 측정.
- 치아 표면의 36%가 reference에서 가려져 있음

| 치아 색만 바꿨을 때 | 보이는 치아 | 가려진 치아 | 잇몸 반대 이동 |
| :-- | :-: | :-: | :-: |
| 따라간 정도 TRELLIS.2 → ③ | 0.80 → 0.91 | 0.62 → 0.78 | −0.27 → −0.33 |

- 가려진 치아에는 덜 반영되지만, 덜 반영된 점은 대부분 잇몸과 맞닿은 경계 근처에 있음(경계를 빼면 가려진 치아 0.73 → 0.90)
- ③에서 가려진 치아에 더 많이 반영됨. 잇몸 반대 이동은 조금 커짐

<details>
<summary><b>세부 수치</b></summary>

| 바꾼 부위 | 잰 부위 | 면 | 점 수 | 따라간 정도 | 색차 | 반응 오차 차이 | 상위 95% 색차 |
| :-- | :-- | :-- | --: | :-: | :-: | :-: | :-: |
| 치아 | 치아 (목표) | 보임 | 54,855 | 0.80 → 0.91 | 3.33 → 3.58 | −0.11 | 4.16 → 4.39 |
| 치아 | 치아 (목표) | 가려짐 | 31,399 | 0.62 → 0.78 | 3.15 → 3.44 | −0.16 | 4.18 → 4.34 |
| 치아 | 잇몸 (보호) | 보임 | 57,848 | −0.27 → −0.33 | 1.47 → 1.75 | +0.06 | 2.08 → 2.40 |
| 치아 | 잇몸 (보호) | 가려짐 | 55,888 | −0.25 → −0.30 | 1.59 → 1.82 | +0.05 | 2.23 → 2.49 |
| 잇몸 | 잇몸 (목표) | 보임 | 57,848 | 0.61 → 0.64 | 2.06 → 2.21 | −0.03 | 2.88 → 3.05 |
| 잇몸 | 잇몸 (목표) | 가려짐 | 55,888 | 0.61 → 0.65 | 2.16 → 2.36 | −0.04 | 2.98 → 3.22 |
| 잇몸 | 치아 (보호) | 보임 | 54,855 | −0.24 → −0.35 | 1.57 → 1.88 | +0.11 | 2.31 → 2.48 |
| 잇몸 | 치아 (보호) | 가려짐 | 31,399 | −0.09 → −0.22 | 1.33 → 1.55 | +0.10 | 2.21 → 2.37 |

- **가려진 치아에는 보이는 치아보다 바꾼 색이 덜 반영됨** : 차이는 0.17 / 0.13
  - 경계 근처를 빼면 0.73 / 0.90으로, 보이는 면과의 차이가 0.10 / 0.05로 줄어듦
  - 가려진 경계 근처 점이 0.45 / 0.58로 가장 낮음
  - 어금니 36·37·46·47만 보면 보이는 면 0.84 / 0.94, 가려진 면 0.64 / 0.79
- **보호 부위가 반대 방향으로 밀리는 정도는 보이는 면과 가려진 면이 비슷하거나, 오히려 보이는 면이 더 큼**
- **③에서 바꾼 부위에 색이 더 반영되고, 잇몸 반대 이동도 조금 커짐** : 모든 행에서 같은 방향
- **둘 다 바꾸면 각 부위에 반영되는 정도가 절반 아래로 줄어듦** : 치아 0.31\~0.36, 잇몸 0.32\~0.34(한쪽만 바꿀 때 0.62\~0.91, 0.61\~0.65)
  - 한 부위의 반대 방향 이동이 다른 부위 편집과 상쇄되기 때문임
  - 점별 상호작용(동시 편집 − 두 단일 편집의 합)은 치아 a*b* 2.3\~2.7, 잇몸 0.5\~0.6
- **잇몸만 바꾼 입력 → 치아만 바꾼 입력** : 치아 1.03 → 1.25(보이는 면), 0.71 → 0.99(가려진 면), 잇몸 0.86\~0.97. 두 부위의 대비가 ③에서 더 커짐
- 색조 이동을 3배로 키운 결과에서도 같음
  - 치아 목표 : 보이는 면 0.87 / 0.98, 가려진 면 0.72 / 0.85
  - 잇몸 보호 : −0.20 / −0.26, −0.18 / −0.24

</details>

## 2. 같은 치아를 세 방향에서 본 reference로 생성

- 같은 치아 모델을 정면(0°)·사선(45°)·위(90°)에서 렌더하고 Gemini로 사실화해 reference로 씀. 위(90°)는 기존에 쓰던 reference와 같은 방향
- 정면 reference에는 치아의 32%만 보이고, 어금니는 거의 안 보임(어금니 7\~26%)

**결과 비교** (원본 reference로 생성, 같은 조명의 PBR 렌더)

| reference | 출력 | 앞니 정면 | 뒤쪽 | 교합면 |
| :-: | :-: | :-: | :-: | :-: |
| **정면 0°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_front_D00.png" width="150" alt="정면 0° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_E0_labial.png" width="150" alt="정면 0° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_E0_lingual.png" width="150" alt="정면 0° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_E0_top.png" width="150" alt="정면 0° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_ON_labial.png" width="150" alt="정면 0° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_ON_lingual.png" width="150" alt="정면 0° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_ON_top.png" width="150" alt="정면 0° reference, ③, 교합면"> |
| **사선 45°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_oblique_D00.png" width="150" alt="사선 45° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_E0_labial.png" width="150" alt="사선 45° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_E0_lingual.png" width="150" alt="사선 45° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_E0_top.png" width="150" alt="사선 45° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_ON_labial.png" width="150" alt="사선 45° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_ON_lingual.png" width="150" alt="사선 45° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_ON_top.png" width="150" alt="사선 45° reference, ③, 교합면"> |
| **위쪽 90°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_top_D00.png" width="150" alt="위쪽 90° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_E0_labial.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_E0_lingual.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_E0_top.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_ON_labial.png" width="150" alt="위쪽 90° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_ON_lingual.png" width="150" alt="위쪽 90° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_ON_top.png" width="150" alt="위쪽 90° reference, ③, 교합면"> |

- 앞니 정면은 약간 위에서, 뒤쪽은 혀 쪽 35° 위에서(앞니 뒷면·어금니 안쪽), 교합면은 위에서 본 것
- 모든 그림이 같은 밝기로 나오도록, 찍는 면을 조명 쪽으로 돌려서 렌더함

| reference | TRELLIS.2 | ③ |
| :-: | :-: | :-: |
| 정면 0° | <video src="https://github.com/user-attachments/assets/9d4b370a-a321-4bc2-b0a9-6f3a379129e3" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/8f9ff918-1fcb-46a3-9554-35d43913f374" width="300" controls loop muted preload="metadata"></video> |
| 사선 45° | <video src="https://github.com/user-attachments/assets/e8b351be-154a-4f23-8701-e8340f02c8c9" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/455b3350-3380-474f-ac86-52383f9e02e7" width="300" controls loop muted preload="metadata"></video> |
| 위쪽 90° | <video src="https://github.com/user-attachments/assets/b83c286e-02e9-4715-ab73-6b04d6a913a7" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/de413ecb-0692-4aaf-b85f-2a0dcb5fb437" width="300" controls loop muted preload="metadata"></video> |

- **어금니가 거의 안 보이는 정면 reference에서도 어금니와 앞니 뒷면에 치아 외관이 전달됨**
- **③에서 치아의 붉은 기가 줄어듦** : TRELLIS.2는 잇몸과 닿은 치아 아래쪽과 어금니에 잇몸색이 돌고, ③은 세 방향 모두 치아가 더 하얗게 표현됨
- 세 방향의 reference는 Gemini로 같은 프롬프트를 썼지만, 각각 독립적으로 만든 것이라 치아 질감(홈의 색, 얼룩 등)이 조금씩 다름. 예를 들어 위 reference로 만든 결과는 어금니 교합면 홈이 가장 갈색으로 나옴. 그래서 방향별 결과 차이에는 보이는 면의 차이뿐 아니라 reference 질감의 차이도 섞여 있음

**주요 수치** (TRELLIS.2 → ③)

| reference 방향 | 잇몸색 면적 | 그중 가려진 치아 | 가려진 치아의 따라간 정도 | 보이는 치아의 따라간 정도 | 잇몸 반대 이동 (보이는 잇몸) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| 정면 | 18.0 → 9.0% | 17.8 → 10.2% | 0.53 → 0.62 | 0.51 → 0.60 | −0.29 → −0.34 |
| 사선 | 14.0 → 8.0% | 25.7 → 15.2% | 0.61 → 0.66 | 0.76 → 0.79 | −0.50 → −0.58 |
| 위 | 15.2 → 9.3% | 47.7 → 30.2% | 0.39 → 0.47 | 0.59 → 0.65 | −0.31 → −0.37 |

- **③은 세 방향 모두에서 잇몸색 면적을 약 절반으로 줄임**. reference에 안 보이는 치아에서도 줄어듦
- **정면 reference에서는 가려진 치아에도 보이는 치아만큼 반영됨**(0.53 vs 0.51). 사선·위에서 가려진 치아에 덜 반영되는 것은 대부분 잇몸 경계 근처의 점에서 낮게 나왔기 때문임
- **같은 어금니가 reference에 보이게 되어도 더 반영되지는 않음** : 정면에서 가려졌다 위에서 보이는 어금니와, 양쪽 모두 보이는 어금니가 똑같이 0.09 오름. 예외로 앞니 앞면은 위 reference에서 가려지면 0.09 덜 반영됨
- 잇몸 반대 이동은 보이는 잇몸과 가려진 잇몸에서 비슷하고, ③에서 0.05\~0.08 큼
- 이 "따라간 정도"는 색을 바꾸기 전후 출력의 차이라서, 색을 바꾸기 전부터 치아에 섞여 있던 잇몸색은 이 지표로 측정되지 않음. 그래서 ③의 잇몸색 감소는 잇몸색 면적으로 따로 잼
- 같은 조건이어도 생성할 때마다 붉은 정도가 크게 다르고(seed 42가 가장 붉음), ③도 reference의 치아보다는 붉음

<details>
<summary><b>치아만 바꾼 reference로 만든 결과</b></summary>

- 원본 reference에서 치아 화소의 색만 Lab 색공간에서 a* +4, b* +6(약간 더 붉고 노랗게) 옮긴 입력. 밝기 L*와 잇몸·배경은 그대로. 실제 이동량은 a*b* 7.2 정도로 작아 눈으로는 미묘한 차이임

| reference | 출력 | 앞니 정면 | 뒤쪽 | 교합면 |
| :-: | :-: | :-: | :-: | :-: |
| **정면 0°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_front_D10.png" width="150" alt="정면 0° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/front_D10_E0_labial.png" width="150" alt="정면 0° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D10_E0_lingual.png" width="150" alt="정면 0° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D10_E0_top.png" width="150" alt="정면 0° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/front_D10_ON_labial.png" width="150" alt="정면 0° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D10_ON_lingual.png" width="150" alt="정면 0° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D10_ON_top.png" width="150" alt="정면 0° reference, ③, 교합면"> |
| **사선 45°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_oblique_D10.png" width="150" alt="사선 45° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D10_E0_labial.png" width="150" alt="사선 45° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D10_E0_lingual.png" width="150" alt="사선 45° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D10_E0_top.png" width="150" alt="사선 45° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D10_ON_labial.png" width="150" alt="사선 45° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D10_ON_lingual.png" width="150" alt="사선 45° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D10_ON_top.png" width="150" alt="사선 45° reference, ③, 교합면"> |
| **위쪽 90°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_top_D10.png" width="150" alt="위쪽 90° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/top_D10_E0_labial.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D10_E0_lingual.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D10_E0_top.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/top_D10_ON_labial.png" width="150" alt="위쪽 90° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D10_ON_lingual.png" width="150" alt="위쪽 90° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D10_ON_top.png" width="150" alt="위쪽 90° reference, ③, 교합면"> |

| reference | TRELLIS.2 | ③ |
| :-: | :-: | :-: |
| 정면 0° | <video src="https://github.com/user-attachments/assets/0bb58f8a-4b8a-4f32-9324-8fbffa049fac" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/c77d23a1-569f-4c7e-a631-b7ac66dff83d" width="300" controls loop muted preload="metadata"></video> |
| 사선 45° | <video src="https://github.com/user-attachments/assets/9b00b378-c7b5-47e7-9f96-34ae5c64e876" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/975aa857-2f72-4819-b43f-52b45c2c037a" width="300" controls loop muted preload="metadata"></video> |
| 위쪽 90° | <video src="https://github.com/user-attachments/assets/8374da4c-02ce-4665-ab41-569aec5a9d69" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/733cc70e-87f2-4f59-a706-e85b1976d850" width="300" controls loop muted preload="metadata"></video> |

- 색조 이동(a*b* 7.2)이 작아 원본 reference 결과와 눈으로는 거의 구분되지 않음. 전달 정도는 아래 표의 수치로 판단함

</details>

<details>
<summary><b>잇몸만 바꾼 reference로 만든 결과</b></summary>

- 원본 reference에서 잇몸 화소의 색만 a* +4, b* +6 옮긴 입력. 밝기와 치아·배경은 그대로

| reference | 출력 | 앞니 정면 | 뒤쪽 | 교합면 |
| :-: | :-: | :-: | :-: | :-: |
| **정면 0°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_front_D01.png" width="150" alt="정면 0° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/front_D01_E0_labial.png" width="150" alt="정면 0° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D01_E0_lingual.png" width="150" alt="정면 0° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D01_E0_top.png" width="150" alt="정면 0° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/front_D01_ON_labial.png" width="150" alt="정면 0° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D01_ON_lingual.png" width="150" alt="정면 0° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D01_ON_top.png" width="150" alt="정면 0° reference, ③, 교합면"> |
| **사선 45°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_oblique_D01.png" width="150" alt="사선 45° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D01_E0_labial.png" width="150" alt="사선 45° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D01_E0_lingual.png" width="150" alt="사선 45° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D01_E0_top.png" width="150" alt="사선 45° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D01_ON_labial.png" width="150" alt="사선 45° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D01_ON_lingual.png" width="150" alt="사선 45° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D01_ON_top.png" width="150" alt="사선 45° reference, ③, 교합면"> |
| **위쪽 90°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_top_D01.png" width="150" alt="위쪽 90° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/top_D01_E0_labial.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D01_E0_lingual.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D01_E0_top.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/top_D01_ON_labial.png" width="150" alt="위쪽 90° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D01_ON_lingual.png" width="150" alt="위쪽 90° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D01_ON_top.png" width="150" alt="위쪽 90° reference, ③, 교합면"> |

| reference | TRELLIS.2 | ③ |
| :-: | :-: | :-: |
| 정면 0° | <video src="https://github.com/user-attachments/assets/d9751dd2-da6f-4f42-b64b-aafc7deb3c8e" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/09793d63-863e-4093-acff-34abeeaedcf1" width="300" controls loop muted preload="metadata"></video> |
| 사선 45° | <video src="https://github.com/user-attachments/assets/0aa286a0-b645-4173-b7f3-2def37a1353e" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/b67a6c68-619c-4462-9044-cb822226dd25" width="300" controls loop muted preload="metadata"></video> |
| 위쪽 90° | <video src="https://github.com/user-attachments/assets/3f46d12f-2317-494b-9efe-b5da3e289070" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/a9373b79-ecb5-4886-8296-9eae4c1ebab5" width="300" controls loop muted preload="metadata"></video> |

- 원본 결과와 눈으로는 거의 구분되지 않음. 잇몸에는 수치상 0.81\~1.03 반영됨(아래 표)

</details>

<details>
<summary><b>둘 다 바꾼 reference로 만든 결과</b></summary>

- 치아와 잇몸 화소를 모두 a* +4, b* +6 옮긴 입력. 밝기와 배경은 그대로

| reference | 출력 | 앞니 정면 | 뒤쪽 | 교합면 |
| :-: | :-: | :-: | :-: | :-: |
| **정면 0°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_front_D11.png" width="150" alt="정면 0° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/front_D11_E0_labial.png" width="150" alt="정면 0° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D11_E0_lingual.png" width="150" alt="정면 0° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D11_E0_top.png" width="150" alt="정면 0° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/front_D11_ON_labial.png" width="150" alt="정면 0° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D11_ON_lingual.png" width="150" alt="정면 0° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D11_ON_top.png" width="150" alt="정면 0° reference, ③, 교합면"> |
| **사선 45°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_oblique_D11.png" width="150" alt="사선 45° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D11_E0_labial.png" width="150" alt="사선 45° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D11_E0_lingual.png" width="150" alt="사선 45° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D11_E0_top.png" width="150" alt="사선 45° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D11_ON_labial.png" width="150" alt="사선 45° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D11_ON_lingual.png" width="150" alt="사선 45° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D11_ON_top.png" width="150" alt="사선 45° reference, ③, 교합면"> |
| **위쪽 90°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_top_D11.png" width="150" alt="위쪽 90° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/top_D11_E0_labial.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D11_E0_lingual.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D11_E0_top.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/top_D11_ON_labial.png" width="150" alt="위쪽 90° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D11_ON_lingual.png" width="150" alt="위쪽 90° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D11_ON_top.png" width="150" alt="위쪽 90° reference, ③, 교합면"> |

| reference | TRELLIS.2 | ③ |
| :-: | :-: | :-: |
| 정면 0° | <video src="https://github.com/user-attachments/assets/8c91f4af-aa99-4404-a312-42581203e8e3" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/65e47114-1dec-4b5d-a34e-5abc7e2ffa76" width="300" controls loop muted preload="metadata"></video> |
| 사선 45° | <video src="https://github.com/user-attachments/assets/fab5c8b9-4961-45a2-bf3e-bf729b625491" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/f081f438-d5e4-4197-a385-8ce612551db6" width="300" controls loop muted preload="metadata"></video> |
| 위쪽 90° | <video src="https://github.com/user-attachments/assets/0a6f9fd2-a465-453e-a387-16443e30a16f" width="300" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/7ce13a20-8273-4b0c-927c-7db5124a5694" width="300" controls loop muted preload="metadata"></video> |

- 원본 결과와 눈으로는 거의 구분되지 않음. 두 부위 모두 한쪽만 바꿀 때보다 덜 반영됨(아래 표)

</details>

<details>
<summary><b>세부 수치</b></summary>

**치아에 잇몸색이 도는 정도** (원본 reference로 만든 출력, seed 0·1·42 평균, "TRELLIS.2 → ③")

| reference | 치아가 잇몸색에 더 가까운 면적 | 그중 보이는 치아 | 그중 가려진 치아 | 치아 a* (붉은 정도) | reference 치아 a* |
| :-- | :-: | :-: | :-: | :-: | :-: |
| 정면 | 18.0 → 9.0% | 18.6 → 6.3% | 17.8 → 10.2% | 16.2 → 12.5 | 5.0 |
| 사선 | 14.0 → 8.0% | 7.5 → 4.0% | 25.7 → 15.2% | 17.6 → 13.3 | 2.8 |
| 위쪽 | 15.2 → 9.3% | 7.6 → 4.5% | 47.7 → 30.2% | 15.3 → 12.5 | 6.0 |

- 면적은 이전 노트의 색조 기준과 같음 : 각 출력의 치아 끝 평균색과 잇몸(경계에서 먼 곳) 평균색을 잇는 a*b* 축에서 잇몸 쪽 절반에 드는 치아 표면점 비율
- **세 시점 모두, 보이는 치아와 가려진 치아 모두에서 ③이 낮음**. 네 편집 입력 × seed 3개까지 36쌍 중 치아 a*는 36쌍, 면적은 35쌍에서 ③이 낮음(평균 a* −3.6, 면적 −5.3%p)
- 가려진 치아에서 줄어드는 폭이 큼 : 위쪽 reference의 가려진 치아(주로 잇몸 경계 근처)는 47.7 → 30.2%
- seed 차이는 ③ 효과보다 큼 : seed 42가 가장 붉음(치아 a* TRELLIS.2 25\~31, ③ 21\~24), seed 0은 7\~8 → 5\~6. 위 PBR 그림은 seed 42라 차이가 특히 잘 보임
- ③도 reference(a* 3\~6)보다는 붉음. 잇몸색을 줄이지만 다 없애지는 못함

**치아만 바꿨을 때**

| 시점 | 잰 부위 | 면 | 점 수 | 따라간 정도 | 색차 | 반응 오차 차이 | 상위 95% 색차 |
| :-- | :-- | :-- | --: | :-: | :-: | :-: | :-: |
| 정면 | 치아 (목표) | 보임 | 27,282 | 0.51 → 0.60 | 2.21 → 2.62 | −0.09 | 2.58 → 2.94 |
| 정면 | 치아 (목표) | 가려짐 | 58,968 | 0.53 → 0.62 | 2.25 → 2.65 | −0.09 | 2.77 → 3.10 |
| 정면 | 잇몸 (보호) | 보임 | 63,481 | −0.29 → −0.34 | 1.39 → 1.73 | +0.05 | 1.88 → 2.13 |
| 정면 | 잇몸 (보호) | 가려짐 | 50,243 | −0.21 → −0.28 | 1.28 → 1.54 | +0.07 | 1.92 → 2.00 |
| 사선 | 치아 (목표) | 보임 | 55,110 | 0.76 → 0.79 | 3.45 → 3.44 | −0.03 | 4.23 → 4.16 |
| 사선 | 치아 (목표) | 가려짐 | 31,135 | 0.61 → 0.66 | 2.93 → 2.94 | −0.05 | 3.92 → 3.89 |
| 사선 | 잇몸 (보호) | 보임 | 63,969 | −0.50 → −0.58 | 2.25 → 2.45 | +0.08 | 2.62 → 2.77 |
| 사선 | 잇몸 (보호) | 가려짐 | 49,759 | −0.46 → −0.54 | 2.25 → 2.41 | +0.08 | 2.67 → 2.77 |
| 위쪽 | 치아 (목표) | 보임 | 69,974 | 0.59 → 0.65 | 2.36 → 2.52 | −0.06 | 3.16 → 3.29 |
| 위쪽 | 치아 (목표) | 가려짐 | 16,272 | 0.39 → 0.47 | 2.21 → 2.36 | −0.08 | 3.01 → 3.25 |
| 위쪽 | 잇몸 (보호) | 보임 | 80,276 | −0.31 → −0.37 | 1.62 → 1.78 | +0.06 | 2.06 → 2.26 |
| 위쪽 | 잇몸 (보호) | 가려짐 | 33,441 | −0.28 → −0.33 | 1.69 → 1.88 | +0.05 | 2.03 → 2.22 |

- **정면 reference에서는 가려진 치아에도 보이는 치아만큼 반영됨** : 0.53 vs 0.51. 앞니 앞면만 보여도 앞니 뒷면과 어금니까지 같은 정도로 전달됨
- **사선·위쪽에서는 가려진 면에 0.15\~0.20 덜 반영되지만, 대부분 경계 근처 점 때문임**
  - 경계를 뺀 가려진 면 : 사선 0.73 / 0.78, 위쪽 0.54 / 0.66. 보이는 면(경계 제외 0.80 / 0.83, 0.63 / 0.69)과 0.03\~0.09 차이
  - 가려진 경계 근처 점 : 정면 0.42 / 0.49, 사선 0.39 / 0.44, 위쪽 0.26 / 0.32
- **보호 잇몸은 모든 시점에서 반대 방향으로 밀림** : 보이는 면과 가려진 면의 차이는 0.03\~0.08
- **③에서 모든 시점의 치아에 0.03\~0.09 더 반영되고, 잇몸 반대 이동은 0.05\~0.08 커짐**
- seed 간 표준편차는 0.10 이하

**잇몸만 바꿨을 때**

| 시점 | 잰 부위 | 면 | 점 수 | 따라간 정도 | 색차 | 반응 오차 차이 | 상위 95% 색차 |
| :-- | :-- | :-- | --: | :-: | :-: | :-: | :-: |
| 정면 | 잇몸 (목표) | 보임 | 63,481 | 0.90 → 0.94 | 2.89 → 3.11 | −0.04 | 4.55 → 4.94 |
| 정면 | 잇몸 (목표) | 가려짐 | 50,243 | 0.81 → 0.84 | 2.57 → 2.66 | −0.03 | 4.07 → 4.13 |
| 정면 | 치아 (보호) | 보임 | 27,282 | −0.01 → −0.10 | 0.78 → 1.00 | +0.05 | 1.43 → 1.36 |
| 정면 | 치아 (보호) | 가려짐 | 58,968 | −0.01 → −0.10 | 0.97 → 1.18 | +0.07 | 1.65 → 2.05 |
| 사선 | 잇몸 (목표) | 보임 | 63,969 | 0.96 → 1.03 | 2.99 → 3.28 | −0.01 | 3.69 → 3.96 |
| 사선 | 잇몸 (목표) | 가려짐 | 49,759 | 0.89 → 0.97 | 2.79 → 3.08 | −0.07 | 3.32 → 3.59 |
| 사선 | 치아 (보호) | 보임 | 55,110 | −0.28 → −0.30 | 1.74 → 1.64 | +0.02 | 2.12 → 1.95 |
| 사선 | 치아 (보호) | 가려짐 | 31,135 | −0.21 → −0.24 | 1.60 → 1.50 | +0.03 | 2.14 → 1.98 |
| 위쪽 | 잇몸 (목표) | 보임 | 80,276 | 0.82 → 0.87 | 2.67 → 2.88 | −0.05 | 4.23 → 4.36 |
| 위쪽 | 잇몸 (목표) | 가려짐 | 33,441 | 0.87 → 0.90 | 3.01 → 3.27 | −0.03 | 4.00 → 4.13 |
| 위쪽 | 치아 (보호) | 보임 | 69,974 | −0.07 → −0.15 | 0.94 → 1.10 | +0.08 | 1.37 → 1.50 |
| 위쪽 | 치아 (보호) | 가려짐 | 16,272 | 0.15 → 0.04 | 0.89 → 1.10 | −0.06 | 1.79 → 1.87 |

- 잇몸에는 모든 시점에서 0.81\~1.03으로 잘 반영됨. 잇몸은 어느 시점에서나 넓게 보이기 때문임
- 치아는 정면·위쪽에서 거의 안 움직이고(−0.15\~0.15), 사선에서 반대 방향으로 −0.21\~−0.30 밀림. ③에서 반대 방향으로 더 감

**둘 다 바꿨을 때, 잇몸만 바꾼 입력 → 치아만 바꾼 입력, 점별 상호작용**

- **둘 다 바꾸면 각 부위에 덜 반영됨** : 치아 0.33\~0.39, 잇몸 0.38\~0.46(한쪽만 바꿀 때 치아 0.39\~0.76, 잇몸 0.81\~0.96). ③에서는 0.01\~0.03 더 낮음
- **잇몸만 바꾼 입력 → 치아만 바꾼 입력** : 치아 0.52\~1.03 → 0.69\~1.09, 잇몸 1.13\~1.46 → 1.23\~1.62(보이는 면). 두 부위의 대비가 ③에서 더 커짐
- **점별 상호작용** : a*b* 0.6\~1.6(입력 이동 7.2 대비). 위쪽 가려진 치아에서 1.57로 가장 큼

**같은 표면점을 정면·위쪽 reference에서 비교** (치아만 바꿈, "정면 / 위쪽")

| 관측 상태 (정면 → 위쪽) | 관심 부위 | 점 수 | TRELLIS.2 두 반응 | ③ 두 반응 | 보호 잇몸 색차 |
| :-- | :-- | --: | :-: | :-: | :-: |
| 가려짐 → 보임 | 어금니 | 21,827 | 0.55 / 0.64 | 0.63 / 0.68 | |
| 보임 → 보임 | 어금니 | 4,662 | 0.53 / 0.62 | 0.61 / 0.70 | |
| 가려짐 → 가려짐 | 어금니 | 6,084 | 0.45 / 0.41 | 0.54 / 0.51 | |
| 보임 → 가려짐 | 앞니 | 1,801 | 0.47 / 0.38 | 0.57 / 0.46 | |
| 보임 → 보임 | 앞니 | 7,320 | 0.54 / 0.55 | 0.62 / 0.63 | |
| 보임 → 보임 | 치아 전체 | 23,026 | 0.52 / 0.58 | 0.61 / 0.65 | |
| 가려짐 → 보임 | 잇몸 (보호) | 43,480 | −0.22 / −0.31 | −0.29 / −0.37 | 1.27 / 1.52 → 1.59 / 1.72 |
| 보임 → 가려짐 | 잇몸 (보호) | 26,684 | −0.31 / −0.29 | −0.36 / −0.34 | 1.51 / 1.85 → 1.71 / 1.92 |
| 보임 → 보임 | 잇몸 (보호) | 36,791 | −0.28 / −0.31 | −0.34 / −0.37 | 1.31 / 1.64 → 1.67 / 1.84 |
| 가려짐 → 가려짐 | 잇몸 (보호) | 6,757 | −0.15 / −0.26 | −0.22 / −0.31 | 1.37 / 1.68 → 1.58 / 1.71 |

보호 잇몸 색차 칸은 "정면 TRELLIS.2 / ③ → 위쪽 TRELLIS.2 / ③"

- **어금니는 보이게 되어도 따로 더 반영되지 않음** : 정면에서 가려졌다 위에서 보이는 점(+0.09)과 두 시점 모두 보이는 점(+0.09)이 똑같이 오름. 시점에 따른 차이일 뿐 가시성 효과는 없음
- **앞니 앞면은 가려지면 덜 반영됨** : 정면에서 보이고 위쪽에서 가려지는 점이 0.47 → 0.38(−0.09). 두 시점 모두 보이는 앞니는 그대로
- **두 시점 모두 가려진 어금니(경계 근처가 절반)가 가장 낮음**
- **잇몸 반대 이동은 관측 상태와 관계없이 −0.15\~−0.37** : 정면에서 보이다 위에서 가려지는 잇몸도 −0.31 / −0.29로 거의 같음

</details>

<details>
<summary><b>단색 통제 reference로 한 결과</b></summary>

- 같은 치아 모델을 정면(0°)·사선(45°)·위쪽(90°)에서 같은 조명으로 렌더한 단색 통제 reference. 시점마다 원본·치아만 변경·잇몸만 변경·둘 다 변경 4장, 두 방법, seed 3개
**치아만 바꿨을 때**

| 시점 | 치아 (목표) 보이는 면 | 치아 (목표) 가려진 면 | 잇몸 (보호) 보이는 면 | 잇몸 (보호) 가려진 면 |
| :-- | :-: | :-: | :-: | :-: |
| 정면 | 1.00 / 0.87 | 0.99 / 0.86 | −0.20 / −0.24 | −0.19 / −0.23 |
| 사선 | 1.36 / 1.18 | 1.34 / 1.16 | −0.35 / −0.41 | −0.32 / −0.38 |
| 위쪽 | 1.41 / 1.35 | 1.34 / 1.28 | −0.20 / −0.28 | −0.19 / −0.27 |

- **보이는 면과 가려진 면의 차이가 0.07 이하임** : 정면에서 70%가 가려졌는데도 가려진 치아에 그만큼 반영됨
  - 경계 근처는 0.1\~0.16 낮음. realistic reference보다 차이가 작음
- **같은 표면점에서 비교해도 가시성의 영향이 없음** : 어금니 표면점을 두 시점에서 비교함

| 어금니 표면점 | 점 수 | 정면 reference | 위쪽 reference |
| :-- | :-: | :-: | :-: |
| 정면에서 가려짐 → 위에서 보임 | 22,747 | 1.01 / 0.88 | 1.41 / 1.35 |
| 두 시점 모두 보임 | 3,739 | 1.02 / 0.88 | 1.42 / 1.36 |
| 두 시점 모두 가려짐 | 6,425 | 0.99 / 0.84 | 1.35 / 1.29 |

- **잇몸만 바꿨을 때** : 잇몸은 모든 시점·면에서 0.54\~0.57로 같음. 치아는 −0.09\~0.01로 거의 안 움직임
- **따라간 정도가 1을 넘는 이유는 모델이 이 단색 치아의 채도를 키우기 때문임** : 입력 치아 a*b*가 (1, 11)인데 출력은 (10\~12, 20\~27)
  - 그래서 이 reference에서는 절댓값보다 면·시점·방법 사이의 비교로 읽어야 함
  - seed 간 표준편차가 0.3\~0.7로 커서 시점 간 차이도 크게 해석하지 않음

**PBR 렌더 비교** (seed 42, 사실화 결과와 같은 조명·같은 렌더 방식)

원본 reference

| reference | 출력 | 앞니 정면 | 뒤쪽 | 교합면 |
| :-: | :-: | :-: | :-: | :-: |
| **정면 0°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_front_D00.png" width="150" alt="정면 0° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D00_E0_labial.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D00_E0_lingual.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D00_E0_top.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D00_ON_labial.png" width="150" alt="정면 0° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D00_ON_lingual.png" width="150" alt="정면 0° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D00_ON_top.png" width="150" alt="정면 0° 단색 통제 reference, ③, 교합면"> |
| **사선 45°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_oblique_D00.png" width="150" alt="사선 45° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D00_E0_labial.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D00_E0_lingual.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D00_E0_top.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D00_ON_labial.png" width="150" alt="사선 45° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D00_ON_lingual.png" width="150" alt="사선 45° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D00_ON_top.png" width="150" alt="사선 45° 단색 통제 reference, ③, 교합면"> |
| **위쪽 90°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_top_D00.png" width="150" alt="위쪽 90° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D00_E0_labial.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D00_E0_lingual.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D00_E0_top.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D00_ON_labial.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D00_ON_lingual.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D00_ON_top.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 교합면"> |

치아만 바꾼 reference(치아 화소 a* +4, b* +6)

| reference | 출력 | 앞니 정면 | 뒤쪽 | 교합면 |
| :-: | :-: | :-: | :-: | :-: |
| **정면 0°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_front_D10.png" width="150" alt="정면 0° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D10_E0_labial.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D10_E0_lingual.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D10_E0_top.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D10_ON_labial.png" width="150" alt="정면 0° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D10_ON_lingual.png" width="150" alt="정면 0° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D10_ON_top.png" width="150" alt="정면 0° 단색 통제 reference, ③, 교합면"> |
| **사선 45°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_oblique_D10.png" width="150" alt="사선 45° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D10_E0_labial.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D10_E0_lingual.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D10_E0_top.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D10_ON_labial.png" width="150" alt="사선 45° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D10_ON_lingual.png" width="150" alt="사선 45° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D10_ON_top.png" width="150" alt="사선 45° 단색 통제 reference, ③, 교합면"> |
| **위쪽 90°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_top_D10.png" width="150" alt="위쪽 90° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D10_E0_labial.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D10_E0_lingual.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D10_E0_top.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D10_ON_labial.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D10_ON_lingual.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D10_ON_top.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 교합면"> |

- 세 시점 모두 치아를 바꾸면 앞니 뒷면과 어금니 교합면까지 함께 노랗게 바뀜. 정면 reference(어금니가 거의 안 보임)에서도 같음
- 잇몸은 원래 reference보다 훨씬 진한 빨강으로 나옴. 이번 단색 통제 reference의 한계임

잇몸만 바꾼 reference(잇몸 화소 a* +4, b* +6)

| reference | 출력 | 앞니 정면 | 뒤쪽 | 교합면 |
| :-: | :-: | :-: | :-: | :-: |
| **정면 0°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_front_D01.png" width="150" alt="정면 0° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D01_E0_labial.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D01_E0_lingual.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D01_E0_top.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D01_ON_labial.png" width="150" alt="정면 0° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D01_ON_lingual.png" width="150" alt="정면 0° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D01_ON_top.png" width="150" alt="정면 0° 단색 통제 reference, ③, 교합면"> |
| **사선 45°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_oblique_D01.png" width="150" alt="사선 45° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D01_E0_labial.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D01_E0_lingual.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D01_E0_top.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D01_ON_labial.png" width="150" alt="사선 45° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D01_ON_lingual.png" width="150" alt="사선 45° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D01_ON_top.png" width="150" alt="사선 45° 단색 통제 reference, ③, 교합면"> |
| **위쪽 90°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_top_D01.png" width="150" alt="위쪽 90° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D01_E0_labial.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D01_E0_lingual.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D01_E0_top.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D01_ON_labial.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D01_ON_lingual.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D01_ON_top.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 교합면"> |

둘 다 바꾼 reference(치아·잇몸 화소 모두 a* +4, b* +6)

| reference | 출력 | 앞니 정면 | 뒤쪽 | 교합면 |
| :-: | :-: | :-: | :-: | :-: |
| **정면 0°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_front_D11.png" width="150" alt="정면 0° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D11_E0_labial.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D11_E0_lingual.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D11_E0_top.png" width="150" alt="정면 0° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D11_ON_labial.png" width="150" alt="정면 0° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D11_ON_lingual.png" width="150" alt="정면 0° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_front_D11_ON_top.png" width="150" alt="정면 0° 단색 통제 reference, ③, 교합면"> |
| **사선 45°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_oblique_D11.png" width="150" alt="사선 45° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D11_E0_labial.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D11_E0_lingual.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D11_E0_top.png" width="150" alt="사선 45° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D11_ON_labial.png" width="150" alt="사선 45° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D11_ON_lingual.png" width="150" alt="사선 45° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_oblique_D11_ON_top.png" width="150" alt="사선 45° 단색 통제 reference, ③, 교합면"> |
| **위쪽 90°**<br><img src="../../docs/assets/meetings/20261222/v3_img/b_ref_top_D11.png" width="150" alt="위쪽 90° 단색 통제 reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D11_E0_labial.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D11_E0_lingual.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D11_E0_top.png" width="150" alt="위쪽 90° 단색 통제 reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D11_ON_labial.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D11_ON_lingual.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/b_top_D11_ON_top.png" width="150" alt="위쪽 90° 단색 통제 reference, ③, 교합면"> |

</details>

## 3. 한 reference에서 치아 부분을 점점 가림

- 2절의 45도 reference를 고정하고, reference의 치아 패치를 앞니 쪽 75·50·25·10%만 남기고 뺌. 어금니부터 빠짐
- 빼는 방식은 두 가지
  - **인코딩 후 막기** : 원본 reference를 그대로 이미지 인코더에 넣고, 뺄 패치만 3D가 읽지 못하게 막음. 인코더가 패치끼리 정보를 섞기 때문에, 막은 어금니 정보가 남은 패치에 들어 있을 수 있음
  - **인코딩 전 지우기** : 뺄 패치를 회색으로 칠한 reference를 인코더에 넣고 같은 패치를 막음. 인코더에 어금니 정보가 아예 들어가지 않음
- 두 방식 모두 ③에만 적용했고, TRELLIS.2에는 적용하지 않음

**주요 수치** (치아 색만 바꾼 reference, "인코딩 후 막기 / 인코딩 전 지우기")

| 남긴 치아 | 뺀 어금니의 따라간 정도 | 원래 가려진 치아의 따라간 정도 | 잇몸색 면적 | 잇몸 반대 이동 |
| :-- | :-: | :-: | :-: | :-: |
| 100% (가림 없음) | 0.80\~0.82 | 0.66 | 4.2% | −0.54 |
| 75% | 0.68 / 0.69 | 0.54 / 0.57 | 5.1 / 5.1% | −0.56 / −0.50 |
| 50% | 0.55 / 0.61 | 0.43 / 0.47 | 6.9 / 5.5% | −0.57 / −0.47 |
| 25% | 0.47 / 0.47 | 0.36 / 0.39 | 6.7 / 7.1% | −0.55 / −0.54 |
| 10% | 0.41 / 0.51 | 0.29 / 0.41 | 6.2 / 8.5% | −0.53 / −0.47 |

- **치아 정보가 줄수록 덜 반영됨**. 앞니 몇 개만 남겨도 바꾼 색의 절반 정도는 반영됨
- **뺀 어금니만이 아니라 남은 치아도 같이 약해짐** : 치아 전체에 반영되는 정도가 함께 낮아짐
- **치아 정보가 줄어들수록 잇몸색이 조금 더 섞임**. 특히 10% 인코딩 전 지우기에서 치아 전체가 붉어짐
- **잇몸 반대 이동은 인코딩 후 막기로는 그대로임**. 인코딩 전 지우기에서만 조금 줄어듦. 다만 회색으로 칠하는 것 자체가 특징을 바꿔서 원인을 단정할 수는 없음

| 남긴 비율 | 입력(회색 = 지운 패치) | 인코딩 후 막기 : 뒤쪽 | 인코딩 후 막기 : 교합면 | 인코딩 전 지우기 : 뒤쪽 | 인코딩 전 지우기 : 교합면 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| **100% (완전 입력)** | <img src="../../docs/assets/meetings/20261222/v3_img/c_input_100.png" width="150" alt="완전 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_FULL100_lingual.png" width="150" alt="완전 입력, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_FULL100_top.png" width="150" alt="완전 입력, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_FULL100_lingual.png" width="150" alt="완전 입력, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_FULL100_top.png" width="150" alt="완전 입력, 교합면"> |
| **75%** | <img src="../../docs/assets/meetings/20261222/v3_img/c_input_75.png" width="150" alt="75% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST75_lingual.png" width="150" alt="75% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST75_top.png" width="150" alt="75% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE75_lingual.png" width="150" alt="75% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE75_top.png" width="150" alt="75% 인코딩 전 지우기, 교합면"> |
| **50%** | <img src="../../docs/assets/meetings/20261222/v3_img/c_input_50.png" width="150" alt="50% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST50_lingual.png" width="150" alt="50% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST50_top.png" width="150" alt="50% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE50_lingual.png" width="150" alt="50% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE50_top.png" width="150" alt="50% 인코딩 전 지우기, 교합면"> |
| **25%** | <img src="../../docs/assets/meetings/20261222/v3_img/c_input_25.png" width="150" alt="25% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST25_lingual.png" width="150" alt="25% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST25_top.png" width="150" alt="25% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE25_lingual.png" width="150" alt="25% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE25_top.png" width="150" alt="25% 인코딩 전 지우기, 교합면"> |
| **10%** | <img src="../../docs/assets/meetings/20261222/v3_img/c_input_10.png" width="150" alt="10% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST10_lingual.png" width="150" alt="10% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST10_top.png" width="150" alt="10% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE10_lingual.png" width="150" alt="10% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE10_top.png" width="150" alt="10% 인코딩 전 지우기, 교합면"> |

- 회색 칸이 뺀 패치. 100%는 가린 곳이 없어 두 방식의 결과가 같으므로 같은 그림을 넣음
- 25·10%에서도 어금니는 대체로 치아 색이지만, 뒤쪽 치아에 잇몸색이 조금 더 섞임

| 남긴 비율 | 인코딩 후 막기 | 인코딩 전 지우기 |
| :-: | :-: | :-: |
| 100% (완전 입력) | <video src="https://github.com/user-attachments/assets/51382573-3258-41e2-a4dd-b471a33df1bc" width="260" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/51382573-3258-41e2-a4dd-b471a33df1bc" width="260" controls loop muted preload="metadata"></video> |
| 75% | <video src="https://github.com/user-attachments/assets/1675a7f9-73a7-4f0a-b46d-8af0ad4719ee" width="260" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/0bdc8ba5-d465-44dc-94cd-c7831e30958f" width="260" controls loop muted preload="metadata"></video> |
| 50% | <video src="https://github.com/user-attachments/assets/419de961-8835-482d-a0ee-3a5ae6ceff0c" width="260" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/1223814d-e599-431d-92a9-a965ad836d32" width="260" controls loop muted preload="metadata"></video> |
| 25% | <video src="https://github.com/user-attachments/assets/991e1e30-1b29-453d-9e01-2554b44b060b" width="260" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/256fc463-72fa-4500-bf25-802ec64319c8" width="260" controls loop muted preload="metadata"></video> |
| 10% | <video src="https://github.com/user-attachments/assets/9ef6f07e-c5ea-4bd0-bdd7-e3bf3da295b0" width="260" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/4466582d-7967-4e35-bc00-2d5897f59d77" width="260" controls loop muted preload="metadata"></video> |

<details>
<summary><b>세부 수치</b></summary>

| 남긴 비율 | 남긴 셀 / 지운 잇몸 섞인 셀 | 지운 치아 : 완전 / 지우기 / 막기 | 원래 가려진 치아 : 완전 / 지우기 / 막기 | 가려진 잇몸 지우기 / 막기 | 잇몸 색차 지우기 / 막기 | 해석 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-- |
| 75% | 414 / 34 | 0.82 / 0.69 / 0.68 | 0.66 / 0.57 / 0.54 | −0.50 / −0.56 | 2.20 / 2.40 | 어금니 일부만 지워도 치아 전체가 약 0.1 내려감 |
| 50% | 276 / 54 | 0.82 / 0.61 / 0.55 | 0.66 / 0.47 / 0.43 | −0.47 / −0.57 | 1.92 / 2.42 | 지울수록 계속 내려감. 지우기가 잇몸을 덜 밀어냄 |
| 25% | 138 / 86 | 0.80 / 0.47 / 0.47 | 0.66 / 0.39 / 0.36 | −0.54 / −0.55 | 2.35 / 2.43 | 앞니만 남으면 반 정도만 반영됨 |
| 10% | 55 / 97 | 0.80 / 0.51 / 0.41 | 0.66 / 0.41 / 0.29 | −0.47 / −0.53 | 2.29 / 2.32 | 앞니 몇 개만 남아도 0.4 이상 반영됨 |

모두 ③ 기준(가림 조건은 ③에 패치 제외를 추가한 것). "완전"은 같은 표면점의 완전 입력 값. 지운 치아는 원래 보이던 면 중 지운 패치에 속한 점. 완전 입력의 가려진 잇몸은 −0.54, 보호 색차 2.41

- **치아 패치를 지울수록 덜 반영됨** : 지운 어금니 0.82 → 0.41(10%, 막기). 그래도 앞니 몇 개만으로 절반은 반영됨
- **남긴 치아도 지운 치아와 비슷하게 내려감** : 남긴 치아 0.78 → 0.67(75%), 0.69 → 0.43(10%). 지운 영역만 약해지는 게 아니라 치아 전체 반응이 함께 내려감
- **잇몸 반대 이동은 인코딩 후 막기로는 그대로임** : −0.53\~−0.57(완전 입력 −0.54)
- **인코딩 전 지우기는 잇몸 반대 이동을 조금 줄임** : 지운 영역 잇몸에서 +0.04\~+0.18, 비율 4개 × seed 3개 12건 모두 같은 방향. 다만 크기가 작고 비율에 따라 일정하지 않음
- 치아 쪽 인코딩 전후 차이는 10·50%에서 지우기가 0.02\~0.15 높고(seed 3개 모두), 25·75%는 seed마다 부호가 바뀜
- 회색 칠하기 자체도 특징을 바꾸므로, 특정 층이 원인이라고 단정할 수는 없음

**치아에 잇몸색이 도는 정도** (치아만 바꾼 입력, seed 0·1·42 평균, "인코딩 후 막기 / 인코딩 전 지우기")

| 남긴 비율 | 치아가 잇몸색에 더 가까운 면적 | 그중 가려진 치아 | 치아 a* (붉은 정도) |
| :-- | :-: | :-: | :-: |
| 100% (완전 입력) | 4.2% | 7.4% | 16.1 |
| 75% | 5.1 / 5.1% | 8.9 / 8.8% | 15.1 / 15.1 |
| 50% | 6.9 / 5.5% | 10.1 / 9.7% | 15.3 / 14.2 |
| 25% | 6.7 / 7.1% | 9.3 / 9.8% | 16.7 / 16.4 |
| 10% | 6.2 / 8.5% | 8.3 / 12.8% | 17.4 / 20.2 |

- 면적 기준은 2절과 같음
- **면적은 모든 비율·두 방식·seed 3개 24건 모두 완전 입력보다 큼**(+0.4\~+7.8%p). 가려진 치아에서도 24건 중 23건이 큼
- **25% 이하에서는 치아 전체가 붉어짐** : 10% 인코딩 전 지우기에서 치아 a*가 seed 1·42에서 +5.7, +6.6. 치아 전체가 붉어지면 이 면적 기준(각 출력의 치아 끝 색이 기준)은 작게 나오므로 a*와 함께 봄
- 인코딩 전 지우기가 10%에서 가장 붉음. 회색으로 넓게 칠한 영역이 치아 특징을 흐리게 만든 것으로 보이지만, 원인은 단정할 수 없음
- 이 실험은 모두 ③ 기준이라, 같은 가림에서 TRELLIS.2와의 비교는 없음

</details>

<details>
<summary><b>단색 통제 reference로 한 결과</b></summary>

- 남긴 치아의 입력 색 이동량은 모든 비율에서 7.26\~7.30으로 같음. 지운 패치 중 잇몸이 섞인 패치는 39 / 61 / 87 / 105개(75 / 50 / 25 / 10%)

| 남긴 비율 | 지운 치아 (목표) 막기 / 지우기 | 남긴 치아 (목표) 막기 / 지우기 | 가려진 잇몸 (보호) 막기 / 지우기 | 잇몸 보호 색차 막기 / 지우기 |
| :-- | :-: | :-: | :-: | :-: |
| 100% | 1.18 | 1.18 | −0.38 | 1.90 |
| 75% | 1.04 / 0.94 | 1.05 / 0.93 | −0.41 / −0.37 | 1.96 / 1.76 |
| 50% | 0.97 / 0.96 | 0.97 / 0.95 | −0.37 / −0.34 | 1.83 / 1.66 |
| 25% | 0.88 / 0.97 | 0.84 / 0.99 | −0.34 / −0.33 | 1.78 / 1.91 |
| 10% | 0.99 / 1.02 | 0.96 / 0.99 | −0.28 / −0.40 | 1.59 / 2.40 |

모두 ③ 기준(가림 조건은 ③에 패치 제외를 추가한 것), 지운 치아는 원래 보이던 면 중 지운 패치에 속한 점

- **10%만 남겨도 지운 어금니에 바꾼 치아 색이 반영됨** : 0.99 / 1.02. 남긴 패치는 앞니 몇 개뿐임
- **지우면 남긴 치아에도 지운 치아와 똑같이 덜 반영됨** : 지운 영역만 약해지는 게 아니라 치아 전체 반응이 한꺼번에 내려감
- **지운 양에 비례하지 않음** : 75%와 10%가 비슷함
- **인코딩 전후의 차이는 일관되지 않음** : 가려진 치아에서 차이가 seed마다 −0.14\~+0.15로 부호가 바뀜
  - 10%만 남긴 인코딩 전 지우기에서 잇몸 보호 색차가 2.40으로 가장 큼. 회색으로 칠한 넓은 영역이 잇몸에도 영향을 준 것으로 보임

**남긴 비율별 PBR 렌더 비교** (사선 단색 통제 reference, 치아만 바꾼 입력, seed 42)

| 남긴 비율 | 입력(회색 = 지운 패치) | 인코딩 후 막기 : 뒤쪽 | 인코딩 후 막기 : 교합면 | 인코딩 전 지우기 : 뒤쪽 | 인코딩 전 지우기 : 교합면 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| **100% (완전 입력)** | <img src="../../docs/assets/meetings/20261222/v3_img/cc_input_100.png" width="150" alt="완전 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_FULL100_lingual.png" width="150" alt="완전 입력, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_FULL100_top.png" width="150" alt="완전 입력, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_FULL100_lingual.png" width="150" alt="완전 입력, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_FULL100_top.png" width="150" alt="완전 입력, 교합면"> |
| **75%** | <img src="../../docs/assets/meetings/20261222/v3_img/cc_input_75.png" width="150" alt="75% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_POST75_lingual.png" width="150" alt="75% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_POST75_top.png" width="150" alt="75% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_PRE75_lingual.png" width="150" alt="75% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_PRE75_top.png" width="150" alt="75% 인코딩 전 지우기, 교합면"> |
| **50%** | <img src="../../docs/assets/meetings/20261222/v3_img/cc_input_50.png" width="150" alt="50% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_POST50_lingual.png" width="150" alt="50% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_POST50_top.png" width="150" alt="50% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_PRE50_lingual.png" width="150" alt="50% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_PRE50_top.png" width="150" alt="50% 인코딩 전 지우기, 교합면"> |
| **25%** | <img src="../../docs/assets/meetings/20261222/v3_img/cc_input_25.png" width="150" alt="25% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_POST25_lingual.png" width="150" alt="25% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_POST25_top.png" width="150" alt="25% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_PRE25_lingual.png" width="150" alt="25% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_PRE25_top.png" width="150" alt="25% 인코딩 전 지우기, 교합면"> |
| **10%** | <img src="../../docs/assets/meetings/20261222/v3_img/cc_input_10.png" width="150" alt="10% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_POST10_lingual.png" width="150" alt="10% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_POST10_top.png" width="150" alt="10% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_PRE10_lingual.png" width="150" alt="10% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/cc_oblique_D10_PRE10_top.png" width="150" alt="10% 인코딩 전 지우기, 교합면"> |

- 모든 비율·두 방식에서 어금니까지 치아 색이 고르게 바뀜. 눈으로는 차이가 거의 안 보임

</details>

## 4. 지침서 판단 기준

| 지침서의 관측 결과 | 이번 결과 |
| :-- | :-- |
| 가린 목표만 반응이 약하고 노출되면 회복 | 거의 해당 안 됨. 정면 reference에서 가려진 치아에도 보이는 치아만큼 반영되고, 같은 어금니가 보이게 되어도 더 반영되지 않음. 앞니 앞면만 예외(가려지면 0.09 덜 반영됨) |
| 가시·비가시 영역 모두에서 보호 색차 증가 | 해당됨. 치아 색을 바꾸면 잇몸이 반대로 밀리는 현상(−0.21\~−0.58)이 보이는 잇몸과 가려진 잇몸에서 비슷함 |
| ③에서 목표 반응과 보호 간섭이 함께 커짐 | 일부 해당됨. ③에서 치아에 더 반영되고(+0.03\~0.16) 잇몸 반대 이동도 조금 커짐(0.05\~0.13). 그러나 치아에 도는 잇몸색은 ③이 세 방향 모두 약 절반으로 줄여, 전체로는 ③이 나음 |
| reference 속 치아 정보를 줄였을 때 | 치아 전체에 함께 덜 반영되고 잇몸색이 조금 더 돎. 잇몸 반대 이동은 인코딩 후 막기로는 그대로이고, 인코딩 전 지우기로 조금만 줄어듦 |

<details>
<summary><b>지침서 양식 항목 : 지표 정의, 입력과 재현 기록</b></summary>

**지표 정의**

| 지표 | 뜻 | 좋은 방향 |
| :-- | :-- | :-: |
| **따라간 정도** | 입력에서 바꾼 색 방향으로 출력 부위의 평균 색이 움직인 비율(a*b*). 1이면 바꾼 만큼 따라간 것, 음수면 반대 방향 | 목표는 1, 보호는 0 |
| **반응 오차 차이** | 따라간 정도와 목표값(목표 1, 보호 0)의 차이가 ③에서 얼마나 변했는지. 음수면 ③이 나음 | 음수 |
| **색차 / 상위 95% 색차** | 점마다 색이 어느 방향으로든 달라진 정도의 평균과 상위 5% 경계(ΔE00, 밝기 포함) | 보호는 낮게 |
| **보이는 면 / 가려진 면** | reference 카메라에서 그 표면점이 직접 보이는지. 3D 표면점마다 가장 앞 삼각형 깊이로 판정 | |
| **경계 근처** | 다른 부위까지 거리가 물체 대각선의 1% 미만인 점 | |
| **치아가 잇몸색에 더 가까운 면적** | 편집과 상관없이 출력 치아에 잇몸색이 도는 정도. 치아 끝 평균색과 잇몸 평균색을 잇는 a*b* 축에서 잇몸 쪽 절반에 드는 치아 표면점 비율(이전 노트의 색조 기준) | 낮게 |
| **치아 a\*** | 출력 치아의 평균 붉은 정도. reference 치아는 3\~6 | reference에 가깝게 |

**입력과 재현 기록**

| 항목 | 기록 |
| :-- | :-- |
| 저장소 / 가중치 / 장치 / 생성 시간 | 로컬 TRELLIS.2 작업본(커밋 331d11d, 지침서 기준 a349a828과 같은 학생 코드) / TRELLIS.2-4B / RTX 4070 SUPER / 1회 샘플링 약 5.8초, GLB 저장 포함 약 18초 |
| 키트 코드 변경 | 원본 그대로. 시점 축을 기존 reference에 맞춘 실행만 사본에서 앞쪽 축을 벡터로 받도록 한 줄 추가 |
| 사례와 선택 근거 | 치아 모델 1개(키트 기본값, 지금까지 치아 실험에 쓴 모델). 다른 치아 모델은 미수행 |
| 실행 전 제외 기준 | 키트 입력 검수 : 목표 내부 화소 64개 이상, 밝기 변화 0.8 미만, a*b* 이동 5 이상, 색역 제한 5% 이하. 표면점 32개 미만 구역은 수치 제외 → 주 분석에서 제외된 구역 없음 |
| 생성 / 재사용 / 실패 | 새 생성 252회(단색 통제 126, 사실화 126), 기존 결과 재사용 48회(원래 이동 24, 3배 이동 24), 생성 실패 0. Gemini 사실화 3장 |
| 초기값 / 편집량 / 색역 제한 비율 | seed 0·1·42 / a*b* (4, 6) 이동, 실제 입력 이동 7.16\~7.23 / 색역 때문에 줄인 화소 최대 1.1% |
| 합성 통제 / 정점 기본색 / 정합된 사실화 | 단색 통제 렌더 : 수행(토글) / 정점 기본색 : 해당 없음(스캔에 정점 색 없음) / 정합된 사실화 : 수행(본 결과) |
| 정면·위쪽 축과 해부학적 위치 | 위쪽 축 = 기존 reference의 시선 방향, 앞쪽 축 = 기존 reference 이미지의 아래 방향(앞니 쪽). 위쪽 90°는 기존 reference와 같은 방향으로 놓임(화면 회전 0.2°). 정면에서 앞니 31·32·41·42는 51\~58%, 어금니 36·37·46·47은 7\~26% 보임 |
| 축의 한계 | 기존 시선 방향이 실제 교합면 수직과 12.9° 어긋남(앞뒤 12.0°, 옆 4.7°). 그래서 정면·사선·뒤쪽 그림이 옆으로 약 4.7° 기울어 보이고, 정면 카메라는 교합면보다 약 12° 아래에서 봄 |
| 동일 표면점 순서와 입력 정합 | 표면점 20만 개의 순서 고정. 매 실행 3D 토큰 순서와 초기 잡음이 같은지 키트가 검증함(불일치 0). 사실화 이미지는 렌더 알파를 그대로 쓰고, 치아·잇몸 경계를 그림과 색으로 확인함(치아 영역 화소의 92\~97%가 치아 색, 잇몸 영역 화소의 90\~96%가 잇몸 색에 더 가까움) |
| 환자 식별 정보 | 그림과 표에는 스캔 형상 렌더와 사실화 이미지뿐이고 이름·ID·사진 없음. Gemini에는 부위 지도와 법선 지도만 보냄 |

**사진 방향별 보이는 치아 비율**

| 시점 | 치아 중 보이는 비율 | 앞니 31·32·41·42 | 어금니 36·37·46·47 |
| :-- | :-: | :-: | :-: |
| 정면 | 32% | 51\~58% | 7\~26% |
| 사선 | 64% | 55\~60% | 64\~72% |
| 위쪽 | 81% | 79\~86% | 74\~96% |

</details>
