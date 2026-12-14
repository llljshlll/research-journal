추가실험

## block 16 + 28 동시 차단

12/13 노트 R1에서 하나씩 막았을 때 침범이 가장 낮은 16번과 치아 색 오차가 가장 낮은 28번을 함께 막음.

**설정** : 12/13 노트 R1과 같음 (AKHIE0CJ + 자기 레퍼런스, 1024³, 12 step, ③ + 지정한 block에서만 CLS 차단, seed 7개 = 42, 0, 1, 2, 3, 4, 5). 지표도 같고 모두 낮을수록 좋음.

7 seed 평균 (괄호 = seed 범위)

| 차단 block | 침범 면적 | 치아 색 오차 | 잇몸 색 오차 | 치아 얼룩 |
| :-- | :-: | :-: | :-: | :-: |
| ③ (차단 없음) | 14.3% (8.6~27.1) | 19.0 | 11.9 | 1.53 |
| 16번만 | 6.7% (4.0~9.1) | 19.0 | 13.0 | 1.21 |
| 28번만 | 11.2% (6.6~18.2) | 12.0 | 6.7 | 1.56 |
| **16 + 28** | **6.2%** (3.5~8.9) | **12.6** | 7.5 | 1.25 |
| 짝수 15개 | 7.1% (5.1~8.1) | 11.6 | 7.7 | **0.99** |

- **두 block의 장점이 함께 나타남** : 침범은 16번만 막은 수준, 치아 색은 28번만 막은 수준. ③과 비교하면 네 지표 모두 7 seed 전부에서 좋아짐
- **block 2개로 침범과 색은 짝수 15개와 비슷함** : 침범은 7 seed 중 6번 더 낮고, 치아 색 오차는 4번 더 낮음(평균은 짝수가 조금 좋음)
- **얼룩은 짝수 15개가 더 좋음** : 0.99 ↔ 1.25, 7 seed 중 5번

### 생성 결과 (seed 42)

수치도 seed 42 하나의 값이라 위 평균과 다름.

| | ③ (차단 없음) | 16번만 | 28번만 | **16 + 28** | 짝수 15개 |
| :-: | :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/e08825a9-e760-4b51-b54d-5e38432ba9bf" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/2ddc7e12-52cb-4fdd-b430-5f6321a5ed8e" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/77275bf5-e83d-4b1a-b031-eba5d720abe9" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/15be9fbc-923e-4f40-956e-e59bd32309ad" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/e2bcfaba-fdac-40e3-b1ab-de2826f7c473" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261211/cross_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_single_16_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R1_single_28_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261214/R1_pair_16_28_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R3_3plus_even_zoom.png" width="230"> |
| 침범 면적 / 치아 색 오차 / 치아 얼룩 | 27.1% / 24.9 / 1.25 | 7.1% / 24.6 / 0.88 | 18.2% / 18.3 / 1.35 | 6.6% / 18.2 / 0.97 | 8.0% / 18.6 / 0.88 |

## 전역 토큰 5개 중 무엇을 막아야 하는가

CLS 차단은 지금까지 전역 토큰 5개(CLS 1개 + register 4개)를 한꺼번에 막은 것. 짝수 block 15개에서만 막는 조건은 그대로 두고, 막는 토큰만 바꿔 비교함.

**설정** : 위 실험과 같음 (AKHIE0CJ, ③, seed 7개). 세 번째 토큰은 CLS 다음의 **두 번째 register**로, 12/13 노트 R1-4에서 attention을 가장 많이 받은 토큰(평균 58%). A는 ③, F는 ③+ 짝수와 같음.

7 seed 평균 (괄호 = seed 범위)

| | 차단 토큰 | 침범 면적 | 치아 색 오차 | 잇몸 색 오차 | 치아 얼룩 |
| :-: | :-- | :-: | :-: | :-: | :-: |
| A | 차단 없음 | 14.3% (8.6~27.1) | 19.0 | 11.9 | 1.53 |
| B | CLS만 | 11.6% (6.7~22.8) | 18.0 | 11.9 | 1.46 |
| C | register 4개만 | 10.3% (7.3~12.0) | 15.4 | 6.9 | **0.89** |
| **D** | **세 번째 토큰만** | **39.7%** (34.0~45.1) | 23.2 | 8.8 | **11.69** |
| E | 세 번째를 뺀 나머지 4개 | **7.2%** (4.5~9.7) | **11.8** | 8.6 | 1.86 |
| F | 5개 전체 | **7.1%** (5.1~8.1) | **11.6** | 7.7 | 0.99 |

- **D는 생성이 깨짐** : 7 seed 모두 표면 전체가 여러 색의 노이즈로 덮임. 침범과 색 오차도 이 노이즈를 잰 값이라 다른 조건과 비교하는 의미가 없음
- **침범과 치아 색은 세 번째 토큰을 막지 않아도 좋아짐** : E가 F와 거의 같음(7.2 ↔ 7.1%, 11.8 ↔ 11.6). attention을 가장 많이 받는 토큰이 침범의 주된 원인은 아님
- **얼룩은 세 번째 토큰까지 함께 막아야 줄어듦** : E는 7 seed 모두 A보다도 얼룩이 큼(1.86 ↔ 1.53). 세 번째까지 막은 F는 0.99
- **CLS만 막으면 효과가 작음** : B는 침범, 치아 색, 얼룩이 7 seed 모두 A보다 낫지만 차이가 작고(침범 14.3 → 11.6%), 잇몸 색은 그대로임. 다만 register만 막은 C(10.3%)보다 CLS까지 막은 F(7.1%)가 7 seed 모두 침범이 낮아서 CLS도 함께 막아야 함
- **결론 : 침범, 색, 얼룩이 모두 좋은 것은 5개를 다 막은 F.** 얼룩만 보면 C가 7 seed 모두 F보다 낮음
- D가 깨지는 이유는 아래 절에서 확인함. 세 번째를 막은 채로 **두 번째 토큰(첫 번째 register)**이 열려 있으면 깨짐
- 한계 : mesh 1개

### 생성 결과 (seed 42)

수치도 seed 42 하나의 값이라 위 평균과 다름.

|  | A. 차단 없음 | B. CLS만 | C. register 4개만 | **D. 세 번째만** | E. 세 번째 제외 4개 | F. 5개 전체 |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/e08825a9-e760-4b51-b54d-5e38432ba9bf" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/18aeba3c-8dc5-48ba-8a9b-9b23090d331a" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/583ff61f-0faa-416d-b1b5-d05e361004fe" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/eaa5f501-5494-4d3b-8ba9-a1c6523a5007" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/72110cd2-95c9-480a-94f4-8ffbae2fc772" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/e2bcfaba-fdac-40e3-b1ab-de2826f7c473" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261211/cross_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261214/R1_even_cls_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261214/R1_even_reg_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261214/R1_even_tok3_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261214/R1_even_except3_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R3_3plus_even_zoom.png" width="230"> |
| 침범 면적 / 치아 색 오차 / 치아 얼룩 | 27.1% / 24.9 / 1.25 | 22.8% / 24.3 / 1.22 | 11.5% / 20.8 / 0.79 | 43.9% / 26.7 / 11.33 | 9.5% / 17.7 / 1.53 | 8.0% / 18.6 / 0.88 |

## 세 번째 토큰만 막으면 왜 깨지는가

세 번째 토큰을 똑같이 막은 C와 F는 깨지지 않으므로, 세 번째 토큰이 attention을 많이 받는 것만으로는 설명되지 않음. 그래서 세 번째와 함께 다른 토큰을 하나씩 더 막아 봄.

**설정** : 위 실험과 같음 (AKHIE0CJ, ③, 짝수 block 15개, seed 7개). 전역 토큰 순서 : 첫 번째 = CLS, 두 번째~다섯 번째 = register 4개.

7 seed 평균 (괄호 = seed 범위)

| 차단 토큰 | 결과 | 침범 면적 | 치아 색 오차 | 잇몸 색 오차 | 치아 얼룩 |
| :-- | :-: | :-: | :-: | :-: | :-: |
| 세 번째만 (D) | 깨짐 | 39.7% (34.0~45.1) | 23.2 | 8.8 | 11.69 |
| 세 번째 + 첫 번째(CLS) | 깨짐 | 40.3% (34.7~45.3) | 22.0 | 8.8 | 13.11 |
| **세 번째 + 두 번째** | **정상** | **8.4%** (6.2~10.8) | **14.8** | **5.8** | **0.98** |
| 세 번째 + 네 번째 | 깨짐 | 39.3% (34.1~44.0) | 23.8 | 9.3 | 11.49 |
| 세 번째 + 다섯 번째 | 깨짐 | 39.7% (34.2~45.1) | 23.4 | 9.0 | 11.73 |
| 5개 전체 (F) | 정상 | 7.1% (5.1~8.1) | 11.6 | 7.7 | 0.99 |

- **세 번째를 막고 두 번째가 열려 있을 때만 깨짐.** 두 번째까지 막으면 7 seed 모두 정상. C와 F가 정상인 것도 두 번째를 함께 막았기 때문. 세 번째가 열려 있으면 두 번째가 열려 있어도 깨지지 않음 (A, B)
- **세 번째 + 두 번째만 막아도 F와 가까움** : 얼룩은 같은 수준(0.98 ↔ 0.99)이고 잇몸 색은 7 seed 모두 F보다 좋음. 침범(8.4 ↔ 7.1%)과 치아 색(14.8 ↔ 11.6)은 7 seed 모두 F가 더 좋음

**attention이 어디로 옮겨 가는가** (같은 입력에서 비교, 짝수 block 평균, seed 42, 4개 step)

| | 세 번째 토큰 | 두 번째 토큰 | 네 번째 토큰 | 이미지 patch |
| :-- | :-: | :-: | :-: | :-: |
| 받는 attention : 차단 없음 (A) | **55.6%** | 1.2% | 2.3% | 39.7% (합) |
| 받는 attention : 세 번째만 차단 (D) | 0% | **5.3%** | 5.8% | 82.5% (합) |
| 내보내는 값(value)의 크기 | **5.1** (가장 작음) | **20.0** (가장 큼) | 14.9 | 7.9 (평균) |

- 세 번째 토큰은 attention을 많이 받지만 내보내는 값이 작음. 막으면 그 attention이 나머지 토큰으로 나뉘고 cross-attention 출력이 약 3배로 커짐. 다만 C와 F에서도 약 3배라서 이것만으로는 깨지지 않음
- 해석 (추정) : 평소 거의 쓰이지 않던 두 번째 토큰의 큰 값이 섞여 들어가면서 노이즈가 생김. 네 번째 토큰도 값이 크고 비슷한 비율을 받지만 막아도 고쳐지지 않으므로, 값의 크기 말고 두 번째 토큰만의 다른 특성이 있을 수 있음
- 한계 : mesh 1개. attention 측정은 seed 1개

### 생성 결과 (seed 42)

수치도 seed 42 하나의 값이라 위 평균과 다름.

|  | 세 번째만 (D) | 세 번째 + 첫 번째(CLS) | **세 번째 + 두 번째** | 세 번째 + 네 번째 | 세 번째 + 다섯 번째 | 5개 전체 (F) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| PBR 영상 | <video src="https://github.com/user-attachments/assets/eaa5f501-5494-4d3b-8ba9-a1c6523a5007" width="230" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261214/R1_even_tok13.mp4" width="230" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261214/R1_even_tok23.mp4" width="230" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261214/R1_even_tok34.mp4" width="230" controls loop muted preload="metadata"></video> | <video src="../../docs/assets/meetings/20261214/R1_even_tok35.mp4" width="230" controls loop muted preload="metadata"></video> | <video src="https://github.com/user-attachments/assets/e2bcfaba-fdac-40e3-b1ab-de2826f7c473" width="230" controls loop muted preload="metadata"></video> |
| 경계 확대<br>(albedo) | <img src="../../docs/assets/meetings/20261214/R1_even_tok3_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261214/R1_even_tok13_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261214/R1_even_tok23_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261214/R1_even_tok34_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261214/R1_even_tok35_zoom.png" width="230"> | <img src="../../docs/assets/meetings/20261213/R3_3plus_even_zoom.png" width="230"> |
| 침범 면적 / 치아 색 오차 / 치아 얼룩 | 43.9% / 26.7 / 11.33 | 45.3% / 25.4 / 13.06 | 8.7% / 19.2 / 0.85 | 43.3% / 27.1 / 11.20 | 44.1% / 26.8 / 11.34 | 8.0% / 18.6 / 0.88 |
