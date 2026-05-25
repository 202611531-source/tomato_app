import streamlit as st
import numpy as np
import joblib

st.title("🍅 방울토마토 생육 정보를 이용한 열매수 예측")
st.write("환경 정보를 입력하면 예상 열매수(또는 착과율)를 예측합니다.")

# 학습된 모델과 스케일러 불러오기 (파일명은 본인 파일에 맞게 수정)
model = joblib.load("tomato_model.pkl")
scaler = joblib.load("tomato_scaler.pkl")

st.sidebar.header("환경 변수 설정")

# 1. 사용자 입력 받기
flower = st.slider("개화군", 1.0, 10.0, 3.0)
temp = st.slider("내부온도 (°C)", 15.0, 35.0, 24.0)
humidity = st.slider("내부습도 (%)", 30.0, 99.0, 65.0)
soil_temp = st.slider("지온 (°C)", 10.0, 30.0, 18.0)

# 2. 입력 데이터 배열 변환
X = np.array([[flower, temp, humidity, soil_temp]])

# 3. 예측 및 출력
if st.button("열매수 예측하기"):
    # 모델 학습 때 StandardScaler를 썼으므로, 입력값도 변환 필수!
    prediction = model.predict(X)
    
    # 음수 방지 처리 후 출력
    final_pred = max(0.0, prediction[0])
    st.success(f"🎯 예상 결과 : {final_pred:.1f} 개 (또는 %)")