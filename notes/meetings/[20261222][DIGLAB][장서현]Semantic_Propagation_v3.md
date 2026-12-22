# Semantic Propagation v3 : reference에서 안 보이는 치아까지 치아 외관이 가는가

이번 실험의 질문은 reference 한 장에서 보인 외관이 안 보이는 영역까지 의미 부위에 맞게 전달되는지임. 예를 들어 치아 앞면만 보이는 사진을 넣어도 앞니 뒷면과 어금니에 치아 외관이 일관되게 가고, 잇몸은 원래 외관을 유지해야 함. 지침서 순서대로 세 가지를 진행함 : 기존 결과를 보이는 면과 가려진 면으로 나눠 재평가, 시점만 바꾼 reference, 같은 사진에서 치아 정보를 단계적으로 가림. 시점·가림 실험은 Gemini로 사실화한 reference를 본 결과로 쓰고, 지침서 기본값인 단색 통제 reference 결과는 토글로 둠.

## 요약

1. **가려진 치아의 전달이 나아지는 조건 : ③을 쓸 때, 그리고 reference에 치아가 더 많이 보일 때** (1·2·3절)
   - ③은 모든 시점에서 가려진 치아를 0.05\~0.09 더 따라가게 함(기존 결과에서는 0.62 → 0.78)
   - 같은 사진에서 치아 패치를 75%만 남기면 지운 어금니 0.68, 10%만 남기면 0.41(인코딩 후 막기). 완전 입력은 0.80
   - 정면 reference에서는 가려진 치아(0.53)가 보이는 치아(0.51)만큼 따라감. 위쪽·사선에서 가려진 면이 덜 따라가는 차이는 대부분 잇몸 경계 근처에서 옴
2. **보호 부위(잇몸)가 유지되는 조건은 찾지 못함** (1·2·3절)
   - 치아를 바꾸면 잇몸이 반대 방향으로 −0.21\~−0.58 밀림. 보이는 잇몸과 가려진 잇몸에서 비슷하게 일어남
   - ③은 이를 0.05\~0.08 더 키움. 인코딩 후 치아 패치를 막아도 그대로이고, 인코딩 전에 지우면 0.04\~0.18만 줄어듦
3. **같은 표면점이 보이게 되어도 따로 더 따라가지는 않음** (2절)
   - 정면에서 가려지고 위에서 보이는 어금니 : 정면 0.55 → 위쪽 0.64. 두 시점 모두 보이는 어금니도 0.53 → 0.62로 똑같이 오름
   - 예외는 앞니 앞면 : 정면에서 보이고 위에서 가려지면 0.47 → 0.38로 내려감. 두 시점 모두 보이는 앞니는 0.54 → 0.55로 그대로
4. **반박 사례 : 앞니 앞면은 가려지면 덜 따라감, ③은 목표와 간섭을 함께 키움** (2절)
   - "보이는지 여부는 상관없음"에 대한 반례 : 정면에서 보이고 위쪽에서 가려지는 앞니 앞면이 0.47 → 0.38로 내려감
   - ③은 가려진 치아 전달을 늘리지만 잇몸 반대 이동도 늘려, 목표와 보호가 상충함
   - **다음 실험 하나** : 잇몸 반대 방향 이동이 어디서 생기는지 가르기. 치아 패치를 cross-attention에서 막아도 그대로이므로, 이미지 전역 특징과 3D 내부 혼합 중 어느 쪽을 거치는지 확인함
5. **모듈 학습은 보류가 맞다고 봄**
   - 잇몸 반대 방향 이동은 모든 조건에서 반복되고 ③과 패치 차단으로 해결되지 않아, 학습형 제어가 필요한 실패의 후보임
   - 다만 치아 모델 1개뿐이라, 지침서의 학습 시작 조건(여러 형상에서 같은 실패 반복)을 아직 채우지 못함

**공통 설정** : 치아 모델 하나(아래턱, 치아 번호 31\~47), seed 0·1·42 평균. 치아 또는 잇몸의 색조만 a*b* 약 7.2 바꾼 reference를 넣고(밝기는 그대로), 바꾼 부위(목표)와 바꾸지 않은 부위(보호)를 3D 표면점에서 잼. 표에서 "숫자 → 숫자"와 "숫자 / 숫자"는 TRELLIS.2 → ③ 또는 TRELLIS.2 / ③임

| 지표 | 뜻 | 좋은 방향 |
| :-- | :-- | :-: |
| **따라간 정도** | 입력에서 바꾼 색 방향으로 출력 부위의 평균 색이 움직인 비율(a*b*). 1이면 바꾼 만큼 따라간 것, 음수면 반대 방향 | 목표는 1, 보호는 0 |
| **반응 오차 차이** | 따라간 정도와 목표값(목표 1, 보호 0)의 차이가 ③에서 얼마나 변했는지. 음수면 ③이 나음 | 음수 |
| **색차 / 상위 95% 색차** | 점마다 색이 어느 방향으로든 달라진 정도의 평균과 상위 5% 경계(ΔE00, 밝기 포함) | 보호는 낮게 |
| **보이는 면 / 가려진 면** | reference 카메라에서 그 표면점이 직접 보이는지. 3D 표면점마다 가장 앞 삼각형 깊이로 판정 | |
| **경계 근처** | 다른 부위까지 거리가 물체 대각선의 1% 미만인 점 | |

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

## 1. 기존 치아 결과를 보이는 면과 가려진 면으로 나눠 재평가

- 새 생성 없이 12/22 치아 결과(seed 3개)를 다시 잼
- **기존 reference가 원래 카메라와 맞는지 먼저 확인함** : 같은 치아 모델을 사실화한 이미지라 윤곽이 CG 렌더와 완전히 같고, 원래 카메라로 투영한 표면점이 모두 윤곽 안에 들어옴
  - 치아·잇몸 경계도 그림으로 확인함(라벨 일치 99%). 그래서 보이는 면 / 가려진 면을 나눠 잴 수 있음
- 치아 표면점 중 36%가 reference에서 가려져 있음. 그중 38%가 잇몸 경계 근처임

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

- **가려진 치아는 보이는 치아보다 덜 따라감** : 차이는 0.17 / 0.13
  - 경계 근처를 빼면 0.73 / 0.90으로, 보이는 면과의 차이가 0.10 / 0.05로 줄어듦
  - 가려진 경계 근처 점이 0.45 / 0.58로 가장 낮음
  - 어금니 36·37·46·47만 보면 보이는 면 0.84 / 0.94, 가려진 면 0.64 / 0.79
- **보호 부위가 반대 방향으로 밀리는 정도는 보이는 면과 가려진 면이 비슷하거나, 오히려 보이는 면이 더 큼**
- **③은 목표를 더 따라가게 하면서 반대 방향 이동도 키움** : 모든 행에서 같은 방향
- **둘 다 바꾸면 각 부위가 따라가는 정도가 절반 아래로 줄어듦** : 치아 0.31\~0.36, 잇몸 0.32\~0.34(한쪽만 바꿀 때 0.62\~0.91, 0.61\~0.65)
  - 한 부위의 반대 방향 이동이 다른 부위 편집과 상쇄되기 때문임
  - 점별 상호작용(동시 편집 − 두 단일 편집의 합)은 치아 a*b* 2.3\~2.7, 잇몸 0.5\~0.6
- **잇몸만 바꾼 입력 → 치아만 바꾼 입력** : 치아 1.03 → 1.25(보이는 면), 0.71 → 0.99(가려진 면), 잇몸 0.86\~0.97. 두 부위의 대비가 ③에서 더 커짐
- 색조 이동을 3배로 키운 결과에서도 같음
  - 치아 목표 : 보이는 면 0.87 / 0.98, 가려진 면 0.72 / 0.85
  - 잇몸 보호 : −0.20 / −0.26, −0.18 / −0.24

## 2. 시점만 바꾼 치아 reference

- 같은 치아 모델을 정면(0°)·사선(45°)·위쪽(90°)에서 렌더한 부위 지도와 법선 지도를 Gemini에 넣어 사실화함(1절의 기존 reference와 같은 방법·프롬프트)
  - 위쪽 90°는 기존 reference와 같은 시선 방향과 화면 방향. 정면·사선은 그 축에서 앞니 쪽으로 숙인 것
  - 시점마다 원본·치아만 변경·잇몸만 변경·둘 다 변경 4장, 두 방법, seed 3개
  - 시점마다 따로 사실화했으므로 세 reference의 질감은 서로 다름

| 시점 | 치아 중 보이는 비율 | 앞니 31·32·41·42 | 어금니 36·37·46·47 |
| :-- | :-: | :-: | :-: |
| 정면 | 32% | 51\~58% | 7\~26% |
| 사선 | 64% | 55\~60% | 64\~72% |
| 위쪽 | 81% | 79\~86% | 74\~96% |

**세 시점 reference로 만든 결과 비교** (seed 42, 같은 조명의 PBR 렌더)

| reference | 출력 | 앞니 정면 | 뒤쪽 | 교합면 |
| :-: | :-: | :-: | :-: | :-: |
| **정면 0°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_front_D00.png" width="150" alt="정면 0° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_E0_labial.png" width="150" alt="정면 0° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_E0_lingual.png" width="150" alt="정면 0° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_E0_top.png" width="150" alt="정면 0° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_ON_labial.png" width="150" alt="정면 0° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_ON_lingual.png" width="150" alt="정면 0° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/front_D00_ON_top.png" width="150" alt="정면 0° reference, ③, 교합면"> |
| **사선 45°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_oblique_D00.png" width="150" alt="사선 45° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_E0_labial.png" width="150" alt="사선 45° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_E0_lingual.png" width="150" alt="사선 45° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_E0_top.png" width="150" alt="사선 45° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_ON_labial.png" width="150" alt="사선 45° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_ON_lingual.png" width="150" alt="사선 45° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/oblique_D00_ON_top.png" width="150" alt="사선 45° reference, ③, 교합면"> |
| **위쪽 90°**<br><img src="../../docs/assets/meetings/20261222/v3_img/ref_top_D00.png" width="150" alt="위쪽 90° reference"> | TRELLIS.2 | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_E0_labial.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_E0_lingual.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_E0_top.png" width="150" alt="위쪽 90° reference, TRELLIS.2, 교합면"> |
|  | ③ | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_ON_labial.png" width="150" alt="위쪽 90° reference, ③, 앞니 정면"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_ON_lingual.png" width="150" alt="위쪽 90° reference, ③, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/top_D00_ON_top.png" width="150" alt="위쪽 90° reference, ③, 교합면"> |

- 세 출력 모두 원본(편집 전) reference로 만든 것
- 앞니 정면은 약간 위에서 본 것, 뒤쪽은 혀 쪽 35° 위에서 본 것(앞니 뒷면·어금니 안쪽), 교합면은 위쪽 90° reference와 같은 방향
- 조명은 고정하고 보려는 면(교합면 포함)을 조명 쪽으로 돌려 찍어, 모든 칸이 같은 빛을 받음

회전 영상 : 카메라·조명은 고정하고 모델을 위쪽 축 기준으로 한 바퀴 돌림(35° 위, 앞니 정면에서 시작)

| reference | TRELLIS.2 | ③ |
| :-: | :-: | :-: |
| 정면 0° | <video src="../../docs/assets/meetings/20261222/v3_video/front_D00_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/front_D00_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |
| 사선 45° | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D00_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D00_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |
| 위쪽 90° | <video src="../../docs/assets/meetings/20261222/v3_video/top_D00_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/top_D00_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |

- **정면 reference에서 어금니가 거의 안 보였는데도 어금니 교합면·앞니 뒷면에 치아 외관이 감**. 잇몸 색이 치아로 넘어온 곳은 세 시점 모두 눈에 띄지 않음
- **위쪽 reference에서 어금니 교합면 홈의 갈색이 가장 진함**. reference를 시점마다 따로 사실화했으므로 reference 질감 차이가 섞여 있음
- 세 시점 모두 같은 어금니 한 개(교합면 그림 오른쪽 위 두 번째)가 갈색으로 나옴
- TRELLIS.2와 ③은 눈으로 거의 구분되지 않음. 수치상 차이(아래 표, 0.03\~0.09)도 작음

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
| 정면 0° | <video src="../../docs/assets/meetings/20261222/v3_video/front_D10_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/front_D10_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |
| 사선 45° | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |
| 위쪽 90° | <video src="../../docs/assets/meetings/20261222/v3_video/top_D10_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/top_D10_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |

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
| 정면 0° | <video src="../../docs/assets/meetings/20261222/v3_video/front_D01_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/front_D01_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |
| 사선 45° | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D01_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D01_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |
| 위쪽 90° | <video src="../../docs/assets/meetings/20261222/v3_video/top_D01_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/top_D01_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |

- 원본 결과와 눈으로는 거의 구분되지 않음. 잇몸은 수치상 0.81\~1.03 따라감(아래 표)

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
| 정면 0° | <video src="../../docs/assets/meetings/20261222/v3_video/front_D11_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/front_D11_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |
| 사선 45° | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D11_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D11_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |
| 위쪽 90° | <video src="../../docs/assets/meetings/20261222/v3_video/top_D11_E0_42.mp4" width="300" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/top_D11_ON_42.mp4" width="300" controls loop muted preload="metadata"></video> |

- 원본 결과와 눈으로는 거의 구분되지 않음. 두 부위 모두 한쪽만 바꿀 때보다 덜 따라감(아래 표)

</details>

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

- **정면 reference에서는 가려진 치아가 보이는 치아만큼 따라감** : 0.53 vs 0.51. 앞니 앞면만 보여도 앞니 뒷면과 어금니까지 같은 정도로 감
- **사선·위쪽에서는 가려진 면이 0.15\~0.20 덜 따라가지만, 대부분 경계 근처 점 때문임**
  - 경계를 뺀 가려진 면 : 사선 0.73 / 0.78, 위쪽 0.54 / 0.66. 보이는 면(경계 제외 0.80 / 0.83, 0.63 / 0.69)과 0.03\~0.09 차이
  - 가려진 경계 근처 점 : 정면 0.42 / 0.49, 사선 0.39 / 0.44, 위쪽 0.26 / 0.32
- **보호 잇몸은 모든 시점에서 반대 방향으로 밀림** : 보이는 면과 가려진 면의 차이는 0.03\~0.08
- **③은 모든 시점에서 목표를 0.03\~0.09 더 따라가게 하고, 잇몸 반대 이동을 0.05\~0.08 키움**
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

- 잇몸은 모든 시점에서 0.81\~1.03으로 잘 따라감. 잇몸은 어느 시점에서나 넓게 보이기 때문임
- 치아는 정면·위쪽에서 거의 안 움직이고(−0.15\~0.15), 사선에서 반대 방향으로 −0.21\~−0.30 밀림. ③에서 반대 방향으로 더 감

**둘 다 바꿨을 때, 잇몸만 바꾼 입력 → 치아만 바꾼 입력, 점별 상호작용**

- **둘 다 바꾸면 각 부위가 덜 따라감** : 치아 0.33\~0.39, 잇몸 0.38\~0.46(한쪽만 바꿀 때 치아 0.39\~0.76, 잇몸 0.81\~0.96). ③에서는 0.01\~0.03 더 낮음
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

- **어금니는 보이게 되어도 따로 더 따라가지 않음** : 정면에서 가려졌다 위에서 보이는 점(+0.09)과 두 시점 모두 보이는 점(+0.09)이 똑같이 오름. 시점에 따른 차이일 뿐 가시성 효과는 없음
- **앞니 앞면은 가려지면 덜 따라감** : 정면에서 보이고 위쪽에서 가려지는 점이 0.47 → 0.38(−0.09). 두 시점 모두 보이는 앞니는 그대로
- **두 시점 모두 가려진 어금니(경계 근처가 절반)가 가장 낮음**
- **잇몸 반대 이동은 관측 상태와 관계없이 −0.15\~−0.37** : 정면에서 보이다 위에서 가려지는 잇몸도 −0.31 / −0.29로 거의 같음

<details>
<summary><b>단색 통제 reference로 한 결과</b></summary>

- 같은 치아 모델을 정면(0°)·사선(45°)·위쪽(90°)에서 같은 조명으로 렌더한 단색 통제 reference. 시점마다 원본·치아만 변경·잇몸만 변경·둘 다 변경 4장, 두 방법, seed 3개
**치아만 바꿨을 때**

| 시점 | 치아 (목표) 보이는 면 | 치아 (목표) 가려진 면 | 잇몸 (보호) 보이는 면 | 잇몸 (보호) 가려진 면 |
| :-- | :-: | :-: | :-: | :-: |
| 정면 | 1.00 / 0.87 | 0.99 / 0.86 | −0.20 / −0.24 | −0.19 / −0.23 |
| 사선 | 1.36 / 1.18 | 1.34 / 1.16 | −0.35 / −0.41 | −0.32 / −0.38 |
| 위쪽 | 1.41 / 1.35 | 1.34 / 1.28 | −0.20 / −0.28 | −0.19 / −0.27 |

- **보이는 면과 가려진 면의 차이가 0.07 이하임** : 정면에서 70%가 가려졌는데도 가려진 치아가 그만큼 따라감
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

## 3. 같은 사진에서 치아 정보를 단계적으로 가림

- 2절의 사선 reference를 고정하고 치아 패치를 3D 앞쪽 순서로 남김. 어금니부터 지워지고 앞니가 남음
- 두 가지 방식으로 지움
  - **인코딩 후 막기** : 원본 전체를 인코딩한 뒤 지운 패치를 cross-attention에서 뺌
  - **인코딩 전 지우기** : 같은 위치를 회색으로 칠해 인코딩하고 같은 패치를 뺌
- 남긴 치아의 입력 색 이동량은 모든 비율에서 7.21\~7.22로 같음. 완전 입력의 치아 패치는 552개

| 남긴 비율 | 남긴 셀 / 지운 잇몸 섞인 셀 | 지운 치아 : 완전 / 지우기 / 막기 | 원래 가려진 치아 : 완전 / 지우기 / 막기 | 가려진 잇몸 (보호) 지우기 / 막기 | 잇몸 보호 색차 지우기 / 막기 | 해석 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-- |
| 75% | 414 / 34 | 0.82 / 0.69 / 0.68 | 0.66 / 0.57 / 0.54 | −0.50 / −0.56 | 2.20 / 2.40 | 어금니 일부만 지워도 치아 전체가 약 0.1 내려감 |
| 50% | 276 / 54 | 0.82 / 0.61 / 0.55 | 0.66 / 0.47 / 0.43 | −0.47 / −0.57 | 1.92 / 2.42 | 지울수록 계속 내려감. 지우기가 잇몸을 덜 밀어냄 |
| 25% | 138 / 86 | 0.80 / 0.47 / 0.47 | 0.66 / 0.39 / 0.36 | −0.54 / −0.55 | 2.35 / 2.43 | 앞니만 남으면 반 정도만 따라감 |
| 10% | 55 / 97 | 0.80 / 0.51 / 0.41 | 0.66 / 0.41 / 0.29 | −0.47 / −0.53 | 2.29 / 2.32 | 앞니 몇 개만 남아도 0.4 이상 따라감 |

모두 ③ 기준(가림 조건은 ③에 패치 제외를 추가한 것). "완전"은 같은 표면점의 완전 입력 값. 지운 치아는 원래 보이던 면 중 지운 패치에 속한 점. 완전 입력의 가려진 잇몸은 −0.54, 보호 색차 2.41

- **치아 패치를 지울수록 덜 따라감** : 지운 어금니 0.82 → 0.41(10%, 막기). 그래도 앞니 몇 개만으로 절반은 따라감
- **남긴 치아도 지운 치아와 비슷하게 내려감** : 남긴 치아 0.78 → 0.67(75%), 0.69 → 0.43(10%). 지운 영역만 약해지는 게 아니라 치아 전체 반응이 함께 내려감
- **잇몸 반대 이동은 인코딩 후 막기로는 그대로임** : −0.53\~−0.57(완전 입력 −0.54)
- **인코딩 전 지우기는 잇몸 반대 이동을 조금 줄임** : 지운 영역 잇몸에서 +0.04\~+0.18, 비율 4개 × seed 3개 12건 모두 같은 방향. 다만 크기가 작고 비율에 따라 일정하지 않음
- 치아 쪽 인코딩 전후 차이는 10·50%에서 지우기가 0.02\~0.15 높고(seed 3개 모두), 25·75%는 seed마다 부호가 바뀜
- 회색 칠하기 자체도 특징을 바꾸므로, 특정 층이 원인이라고 단정할 수는 없음

**남긴 비율별 결과 비교** (사선 사실적 reference, 치아만 바꾼 입력, seed 42, 렌더 방식은 2절과 같음)

| 남긴 비율 | 입력(회색 = 지운 패치) | 인코딩 후 막기 : 뒤쪽 | 인코딩 후 막기 : 교합면 | 인코딩 전 지우기 : 뒤쪽 | 인코딩 전 지우기 : 교합면 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| **100% (완전 입력)** | <img src="../../docs/assets/meetings/20261222/v3_img/c_input_100.png" width="150" alt="완전 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_FULL100_lingual.png" width="150" alt="완전 입력, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_FULL100_top.png" width="150" alt="완전 입력, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_FULL100_lingual.png" width="150" alt="완전 입력, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_FULL100_top.png" width="150" alt="완전 입력, 교합면"> |
| **75%** | <img src="../../docs/assets/meetings/20261222/v3_img/c_input_75.png" width="150" alt="75% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST75_lingual.png" width="150" alt="75% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST75_top.png" width="150" alt="75% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE75_lingual.png" width="150" alt="75% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE75_top.png" width="150" alt="75% 인코딩 전 지우기, 교합면"> |
| **50%** | <img src="../../docs/assets/meetings/20261222/v3_img/c_input_50.png" width="150" alt="50% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST50_lingual.png" width="150" alt="50% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST50_top.png" width="150" alt="50% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE50_lingual.png" width="150" alt="50% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE50_top.png" width="150" alt="50% 인코딩 전 지우기, 교합면"> |
| **25%** | <img src="../../docs/assets/meetings/20261222/v3_img/c_input_25.png" width="150" alt="25% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST25_lingual.png" width="150" alt="25% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST25_top.png" width="150" alt="25% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE25_lingual.png" width="150" alt="25% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE25_top.png" width="150" alt="25% 인코딩 전 지우기, 교합면"> |
| **10%** | <img src="../../docs/assets/meetings/20261222/v3_img/c_input_10.png" width="150" alt="10% 남긴 입력"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST10_lingual.png" width="150" alt="10% 인코딩 후 막기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_POST10_top.png" width="150" alt="10% 인코딩 후 막기, 교합면"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE10_lingual.png" width="150" alt="10% 인코딩 전 지우기, 뒤쪽"> | <img src="../../docs/assets/meetings/20261222/v3_img/c_oblique_D10_PRE10_top.png" width="150" alt="10% 인코딩 전 지우기, 교합면"> |

- 완전 입력은 가림이 없으므로 두 방식 칸에 같은 결과를 넣음
- 입력의 회색 칸은 인코딩 전 지우기에서 실제로 칠한 곳. 인코딩 후 막기는 원본 이미지를 그대로 인코딩하고 같은 위치의 패치만 cross-attention에서 뺌
- 어금니 패치를 다 지운 25·10%에서도 어금니 뒤쪽·교합면이 치아 색으로 나옴. 잇몸 색이 치아로 넘어온 곳은 눈에 띄지 않음
- 비율 사이, 두 방식 사이의 차이는 눈으로 거의 안 보임. 색조 이동이 작아 전달 차이는 위 표의 수치로 판단함

회전 영상 : 카메라·조명은 고정하고 모델을 한 바퀴 돌림

| 남긴 비율 | 인코딩 후 막기 | 인코딩 전 지우기 |
| :-: | :-: | :-: |
| 100% (완전 입력) | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_FULL100_42.mp4" width="260" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_FULL100_42.mp4" width="260" controls loop muted preload="metadata"></video> |
| 75% | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_POST75_42.mp4" width="260" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_PRE75_42.mp4" width="260" controls loop muted preload="metadata"></video> |
| 50% | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_POST50_42.mp4" width="260" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_PRE50_42.mp4" width="260" controls loop muted preload="metadata"></video> |
| 25% | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_POST25_42.mp4" width="260" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_PRE25_42.mp4" width="260" controls loop muted preload="metadata"></video> |
| 10% | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_POST10_42.mp4" width="260" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261222/v3_video/oblique_D10_PRE10_42.mp4" width="260" controls loop muted preload="metadata"></video> |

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

- **10%만 남겨도 지운 어금니가 치아 색을 따라감** : 0.99 / 1.02. 남긴 패치는 앞니 몇 개뿐임
- **지우면 남긴 치아도 지운 치아와 똑같이 덜 따라감** : 지운 영역만 약해지는 게 아니라 치아 전체 반응이 한꺼번에 내려감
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

## 4. 지침서 판단 기준에 대응

| 지침서의 관측 결과 | 이번 결과 |
| :-- | :-- |
| 가린 목표만 반응이 약하고 노출되면 회복 | 거의 해당 안 됨. 정면에서는 가려진 치아 ≈ 보이는 치아. 위쪽·사선의 차이는 주로 경계 근처. 같은 어금니가 보이게 되어도 따로 오르지 않음. 앞니 앞면만 가려지면 0.09 내려감 |
| 가시·비가시 영역 모두에서 보호 색차 증가 | 해당됨. 잇몸 반대 이동(−0.21\~−0.58)과 색차가 보이는 면과 가려진 면에서 비슷함 |
| ③에서 목표 반응과 보호 간섭이 함께 커짐 | 해당됨. 목표 +0.03\~0.16, 반대 방향 이동 −0.05\~0.13. 기존 결과·시점 3개 모두 같음 |
| 관측량을 줄였을 때 | 치아 패치가 줄면 치아 전체 반응이 함께 내려감. 잇몸 간섭은 패치를 막아도 그대로이고 인코딩 전 지우기로 조금만 줄어듦 |

- **약점 1 : 치아를 바꾸면 잇몸이 반대 방향으로 밀림** : 보이는 면·가려진 면 구분 없이 일어나고, cross-attention에서 치아 패치를 막아도 그대로임. ③도 이를 키움. 지침서상 "부위 전체의 외관 간섭 → 전역 특징·3D 내부 혼합 조사"에 해당
- **약점 2 : reference에 보이는 치아가 적으면 치아 전체 전달이 약해짐** : 안 보이는 점만의 문제가 아니라 부위 전체 반응의 크기 문제임
- **약점 3 : 잇몸 경계 근처의 가려진 치아는 덜 따라감**
