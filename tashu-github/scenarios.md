# 타슈 발표 후 추가 검증 (14차)
2026-12-16. 보고서 작성 전 검증 자료. 기존 13차 ZIP에서 14일 평가 및 14일 검증 예측값, 대여소 좌표, 초기재고 배분 코드와 3차 제약조건 모델을 재사용했다.

## 실험
- run_final.py: 2026-10-18~31, 적재량 10/15/20, 재고·작업시간 가중치 비교 (8 x 14일).
- run_validation.py: 동일 8개 시나리오를 2026-10-04~17에 적용 (8 x 14일). 이 기간은 기존 검증 및 초기재고 배분에 사용되어 독립 검증 아님.
- run_operational.py: 2026-10-18~31, 7대/5대/10대, 초기재고 70/80/90/100%, 추가방문 지연 페널티 0/0.1/0.2 (8 x 14일). 중복 기준 시나리오 포함 총 336개 일별 실행.
- 공통: 대여 우선, 매일 초기 재고 재설정, 기준 차량 7대, 적재 15대, 초기 80%, 상하차 각각 60초, 혼잡/일반 20/30km/h, 우회 1.3, 3km, 재고 2~7대. 각 실험은 표시한 파라미터 외 유지. rent_only는 재고·일반 작업시간 가중치 0, 추가방문 지연 페널티 0.1 유지.
- 평가 점수는 모든 시나리오에 동일한 Z=S+0.25R+0.05T를 적용. 탐색 가중치와 사후 평가 가중치를 구분. R은 대·시간, T는 분. 기존 route_sim.COLS의 overflow15_bike_hours/shortfall5_bike_hours 이름은 레거시이며 capacity_model에서는 실제로 7대 초과/2대 미만을 집계. own_overflow/own_shortfall은 설정 범위 집계.
- 각 실행에서 대여·반납 입력 합계, 총량 보존 및 적재량, 비음수 재고, 교대 복귀 등 코드 내 assertion 통과. 부분 회수는 실제 회수 가능량으로 줄인 건수로, 물리 제약 위반과 다름. 독립 현장검증 아님.
- new_results/summary_28d.csv는 2개 기간의 일별 결과 합산. period_comparison.csv는 기존 13차 28일 일별 자료(period_daily_28d.csv)에서 동일 정책의 최근 14/21/28일을 집계. 21/28일은 검증 구간과 중복. 새로운 모델 재학습 없음.
- 15대·0.25·0.05는 발표 기준의 비교 가능성을 유지하기 위한 대표값이지 최적값이 아님. 10대 적재, 재고 가중치 0.5, 추가방문 페널티 0.2 등의 대안은 평가기간에 반복 검토했으므로 신규 최종 모델로 채택했다고 주장하지 않음.

## 근거 자료
- 대전광역시(2026-11-20), 하루 2만 4천 번, 대전의 일상을 달리다: 6058대, 1380개소. 11월 공표치로 10월 실측 재고는 아님. https://daejeon.go.kr/drh/drhStoryDaejeonView.do?boardId=blog_0001&categorySeq=292&menuSeq=1627&ntatcSeq=1527177468&pageIndex=1
- 월간토마토(2021), 지금 만나러 갑니다 '타슈~': 1톤 차량 7대, 3교대 과거 인터뷰. 현재 차량 대수 확인 아님. https://mtomating.tistory.com/159
- 서울시설공단(2020), 현장의 사람들 공공자전거운영처 김의준 반장: 주요 배송차량 적재 15대. https://www.sisul.or.kr/open_content/publicity/bbs/bbsMsgDetail.do?bcd=community&msg_seq=532&pgno=6
- 고정윤 외(2026), 대한산업공학회지 52(3), 208–230. 7절 Qmax=15, 작업시간 파라미터 0.5분, 평균 서비스 시간 5분, 가중치 alpha=0.001 및 0/100 비교. 3시프트 3대/시프트 실험. 본 연구와 산식·단위 달라 가중치 직접 차용 불가. https://doi.org/10.7232/JKIIE.2026.52.3.208
- Schuijbroek et al. (2017), Inventory rebalancing and vehicle routing in bike sharing systems, EJOR 257(3), 992–1004. 서비스수준 기반 재고 범위 및 경로 결합. https://www.sciencedirect.com/science/article/pii/S0377221716306658
- Vehicle routing on road networks: How good is Euclidean approximation? (2021), Computers & Operations Research 129, 105197. 12도시, 96문제에 직선거리 x1.3 근사. 대전 전용 실측계수 아님. https://doi.org/10.1016/j.cor.2020.105197
- 국가지표체계 광역시별 승용차 및 시내버스 평균 통행속도, 대전 2025 승용차 27.2, 버스 21.6 km/h. 트럭 실측 아님. https://www.index.go.kr/unity/potal/eNara/sub/showStblGams3.do?freq=Y&idx_cd=5079&period=N&stts_cd=507901
