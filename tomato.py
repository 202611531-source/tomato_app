import streamlit as st
import numpy as np
import joblib

# --- 페이지 기본 설정 (상단 탭 아이콘 및 타이틀) ---
st.set_page_config(
    page_title="스마트팜 열매수 예측",
    page_icon="🍅",
    layout="centered"
)

# --- 스타일링 및 타이틀 ---
st.title("🍅 AI 스마트팜 생육 예측 시스템")
st.markdown("---")

# --- 모델 및 스케일러 로드 ---
@st.cache_resource
def load_resources():
    model = joblib.load("tomato_model.pkl")
    # 스케일러가 없다면 주석 처리하거나 빼셔도 됩니다.
    # scaler = joblib.load("tomato_scaler.pkl") 
    return model

model = load_resources()

# --- 사이드바: 입력 제어 ---
st.sidebar.header("⚙️ 실시간 환경 변수 설정")
st.sidebar.markdown("현재 온실의 환경 데이터를 조절하세요.")

flower = st.sidebar.slider("🌸 개화군 (상태)", 1.0, 10.0, 3.0, step=0.5)
temp = st.sidebar.slider("🌡️ 내부온도 (°C)", 15.0, 35.0, 24.0, step=0.1)
humidity = st.sidebar.slider("💧 내부습도 (%)", 30.0, 99.0, 65.0, step=1.0)
soil_temp = st.sidebar.slider("🌱 지온 (°C)", 10.0, 30.0, 18.0, step=0.1)


# --- 메인 화면 레이아웃 (탭 분할) ---
tab1, tab2 = st.tabs(["📊 예측 결과", "ℹ️ 입력 데이터 정보"])

with tab1:
    st.subheader("🎯 실시간 예측 대시보드")
    st.caption("사이드바의 수치를 변경하면 결과가 실시간으로 반영됩니다.")
    st.write("")

    # 입력 데이터 배열화
    X = np.array([[flower, temp, humidity, soil_temp]])
    
    # 예측 연산 수행
    prediction = model.predict(X)
    final_pred = max(0.0, prediction[0]) # 음수 방지

    # 큼직하고 보기 좋은 메트릭 카드로 출력
    st.metric(
        label="예상 열매수 / 착과율",
        value=f"{final_pred:.1f} 개 (또는 %)"
    )
    st.write("")

    # 예측 수치에 따른 스마트 팜 관리 가이드 제공 (꾸미기 포인트!)
    if final_pred > 20:
        st.success("✨ **최적의 생육 상태입니다!** 현재 환경이 방울토마토 성장에 아주 이상적입니다.")
    elif final_pred > 10:
        st.info("👍 **안정적인 생육 상태입니다.** 무난한 수확량이 예상됩니다.")
    else:
        st.warning("⚠️ **생육 환경 개선이 필요합니다!** 온/습도 및 지온 조건을 다시 점검해 주세요.")

with tab2:
    st.subheader("📋 입력된 환경 변수 요약")
    
    # 사용자가 입력한 값을 표(Table) 형태로 깔끔하게 정리
    input_summary = {
        "환경 항목": ["개화군", "내부온도", "내부습도", "지온"],
        "설정값": [f"{flower} 군", f"{temp} °C", f"{humidity} %", f"{soil_temp} °C"]
    }
    st.table(input_summary)

# --- 하단 카피라이트 ---
st.markdown("---")
st.caption("© 2026 AI SmartFarm Predictive Analytics. All rights reserved.")