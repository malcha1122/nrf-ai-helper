
import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import time

# 1. UI 디자인 고도화
st.set_page_config(page_title="NRF AI 진단 서비스", layout="wide")
st.markdown("<style>.stApp { background-color: #f8f9fa; }</style>", unsafe_allow_html=True)

@st.cache_resource
def load_all():
    model = SentenceTransformer('jhgan/ko-sroberta-multitask')
    data = [
        {"title": "AI 미세먼지 예측", "abstract": "딥러닝으로 미세먼지를 예측합니다.", "category": "정보통신", "keywords": "AI, 환경"},
        {"title": "스마트팜 제어", "abstract": "IoT로 농장을 관리합니다.", "category": "농림수산", "keywords": "IoT, 농업"}
    ]
    return model, pd.DataFrame(data)

model, df = load_all()

if 'page' not in st.session_state: st.session_state.page = 'HOME'

# --- [페이지 1: HOME] ---
if st.session_state.page == 'HOME':
    st.title("🎓 NRF 연구지원 AI 진단")
    st.image("https://www.nrf.re.kr/site/main/images/common/logo.png", width=200)
    if st.button("🚀 진단 시작하기", use_container_width=True):
        st.session_state.page = 'INPUT'; st.rerun()

# --- [페이지 2: INPUT & 춤추는 캐릭터 로딩] ---
elif st.session_state.page == 'INPUT':
    st.title("📝 초록 입력")
    user_abstract = st.text_area("내용을 입력하세요.", height=300)
    if st.button("분석 시작"):
        with st.status("캐릭터가 춤추며 분석 중입니다...", expanded=True):
            # 춤추는 캐릭터 GIF 이미지
            st.image("https://media.giphy.com/media/v1.Y2lkPTc5MGI3NjExNHJidWJycXRxN2R6ZWZqbmh6NnR6ZWZqbmh6NnR6ZWZqbmh6NnR6JmVwPXYxX2ludGVybmFsX2dpZl9ieV9pZCZjdD1n/3o7TKMGpxVfUuT0UHC/giphy.gif", width=200)
            user_emb = model.encode(user_abstract)
            ref_embs = model.encode(df['abstract'].tolist())
            st.session_state.scores = util.pytorch_cos_sim(user_emb, ref_embs)[0]
            time.sleep(2)
        st.session_state.page = 'RESULT'; st.rerun()

# --- [페이지 3: RESULT & CONTACT] ---
elif st.session_state.page == 'RESULT':
    st.title("📊 진단 결과")
    # ... 결과 출력 로직 ...
    if st.button("📧 전문가 상세 문의 (새 페이지)"):
        st.session_state.page = 'CONTACT'; st.rerun()

elif st.session_state.page == 'CONTACT':
    st.title("📧 전문가 문의")
    with st.form("contact"):
        st.text_input("수신", "consult@nrf.go.kr", disabled=True)
        st.text_area("내용")
        if st.form_submit_button("전송"): st.success("전송 완료!")
    if st.button("처음으로"): st.session_state.page = 'HOME'; st.rerun()
