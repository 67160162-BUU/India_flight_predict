import streamlit as st
import pandas as pd
import joblib
import json
import os
import matplotlib.pyplot as plt
import seaborn as plt_sns
import logging
import time
import matplotlib.font_manager as fm

# ==========================================
# ตั้งค่าฟอนต์ภาษาไทยสำหรับ Matplotlib
# ==========================================
font_path = "Sarabun-Regular.ttf"  # เปลี่ยนชื่อให้ตรงกับไฟล์ฟอนต์ที่คุณโหลดมาใส่ในโฟลเดอร์

try:
    # เพิ่มฟอนต์เข้าไปในระบบของ Matplotlib
    fm.fontManager.addfont(font_path)
    # ดึงชื่อฟอนต์และตั้งค่าเป็นฟอนต์หลัก
    font_name = fm.FontProperties(fname=font_path).get_name()
    plt.rc('font', family=font_name)
    
    # แก้ปัญหาสระลอย/เครื่องหมายลบ (ถ้ามี)
    plt.rcParams['axes.unicode_minus'] = False 
except Exception as e:
    st.warning(f"ไม่พบไฟล์ฟอนต์ภาษาไทย กรุณาตรวจสอบไฟล์ {font_path}")

# ==========================================
# 1. ตั้งค่าหน้าเว็บและ Logging
# ==========================================
st.set_page_config(page_title="India Flight Price Predictor", page_icon="✈️", layout="wide")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ==========================================
# 2. โหลด Model Artifacts (โหลดแค่ครั้งเดียว)
# ==========================================
@st.cache_resource
def load_artifacts():
    pipeline = joblib.load("model_artifacts/flight_price_pipeline.pkl")
    with open("model_artifacts/feature_names.json", "r", encoding="utf-8") as f:
        feature_names = json.load(f)
    with open("model_artifacts/model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return pipeline, feature_names, metadata

try:
    pipeline, feature_names, metadata = load_artifacts()
except Exception as e:
    st.error(f"เกิดข้อผิดพลาดในการโหลดโมเดล: {e}")
    st.stop()

# ==========================================
# 3. ส่วนแสดงผล UI (User Interface)
# ==========================================
st.title("✈️ ระบบพยากรณ์ราคาตั๋วเครื่องบินใน india (India Flight Price Predictor)")
st.markdown(f"**โมเดลที่ใช้:** {metadata['model_type']} (ความแม่นยำ $R^2$: {metadata['r2_score']})")
st.divider()

# สร้าง Layout แบ่งเป็น 2 คอลัมน์ (ซ้าย=กรอกข้อมูล, ขวา=ผลลัพธ์)
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📝 กรอกข้อมูลการเดินทาง")
    
    # ตัวเลือกตามข้อมูลจริงใน Dataset
    airline = st.selectbox("สายการบิน (Airline)", ['Vistara', 'Air_India', 'Indigo', 'GO_FIRST', 'AirAsia', 'SpiceJet'])
    source_city = st.selectbox("เมืองต้นทาง (Source)", ['Delhi', 'Mumbai', 'Bangalore', 'Kolkata', 'Hyderabad', 'Chennai'])
    destination_city = st.selectbox("เมืองปลายทาง (Destination)", ['Mumbai', 'Delhi', 'Bangalore', 'Kolkata', 'Hyderabad', 'Chennai'])
    
    col_a, col_b = st.columns(2)
    with col_a:
        departure_time = st.selectbox("เวลาออกเดินทาง", ['Early_Morning', 'Morning', 'Afternoon', 'Evening', 'Night', 'Late_Night'])
        stops = st.selectbox("จุดแวะพัก", ['zero', 'one', 'two_or_more'])
    with col_b:
        arrival_time = st.selectbox("เวลาถึงปลายทาง", ['Early_Morning', 'Morning', 'Afternoon', 'Evening', 'Night', 'Late_Night'])
        flight_class = st.selectbox("ชั้นที่นั่ง (Class)", ['Economy', 'Business'])
        
    duration = st.slider("ระยะเวลาบินโดยประมาณ (ชั่วโมง)", min_value=1.0, max_value=30.0, value=2.5, step=0.5)
    days_left = st.slider("จำนวนวันที่จองล่วงหน้า (Days Left)", min_value=1, max_value=50, value=15)
    
    predict_btn = st.button("🔍 พยากรณ์ราคา", type="primary", use_container_width=True)

# ==========================================
# 4. เมื่อกดปุ่มทำนาย และ ส่วนแสดงกราฟ (Bonus 2 แต้ม)
# ==========================================
with col2:
    if predict_btn:
        start_time = time.time()
        
        if source_city == destination_city:
            st.error("🚨 เมืองต้นทางและปลายทางต้องไม่เป็นเมืองเดียวกันครับ!")
        else:
            # 4.1 สร้างข้อมูล Input เพื่อส่งให้โมเดล
            input_dict = {
                "airline": airline, "source_city": source_city, "departure_time": departure_time,
                "stops": stops, "arrival_time": arrival_time, "destination_city": destination_city,
                "class": flight_class, "duration": duration, "days_left": days_left
            }
            input_df = pd.DataFrame([input_dict])
            
            # ทำนายราคา
            predicted_price_inr = pipeline.predict(input_df)[0]
            predicted_price_thb = predicted_price_inr * 0.42 # แปลงเป็นเงินบาทคร่าวๆ
            
            elapsed_time = time.time() - start_time
            logger.info(f"Predicted: {predicted_price_inr:.2f} INR | Time: {elapsed_time:.3f}s")
            
            # แสดงผลลัพธ์แบบสวยงาม
            st.subheader("🎯 ผลการพยากรณ์")
            st.success(f"**ราคาตั๋วโดยประมาณ:** {predicted_price_inr:,.2f} รูปี (≈ {predicted_price_thb:,.2f} บาท)")
            st.caption(f"⏱️ ใช้เวลาประมวลผล: {elapsed_time:.3f} วินาที")
            
            # ==========================================
            # ⭐ BONUS FEATURE: Interactive Trend Graph
            # จำลองข้อมูลตั้งแต่วันนี้ถึง 50 วันข้างหน้า เพื่อพล็อตแนวโน้มราคา
            # ==========================================
            st.divider()
            st.subheader("📈 แนวโน้มราคาตั๋วหากเปลี่ยนวันจอง (Dynamic Pricing Trend)")
            st.markdown("กราฟนี้ช่วยให้คุณตัดสินใจได้ว่า **'ควรจองวันนี้ หรือรอไปก่อนดี?'**")
            
            with st.spinner('กำลังคำนวณแนวโน้มราคา...'):
                trend_data = []
                for d in range(1, 51):
                    temp_dict = input_dict.copy()
                    temp_dict['days_left'] = d
                    trend_data.append(temp_dict)
                
                trend_df = pd.DataFrame(trend_data)
                trend_prices = pipeline.predict(trend_df)
                
                # วาดกราฟ
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot(range(1, 51), trend_prices, color='#1f77b4', linewidth=2)
                ax.axvline(x=days_left, color='red', linestyle='--', label=f'วันที่คุณเลือก ({days_left} วัน)')
                ax.scatter(days_left, predicted_price_inr, color='red', s=100, zorder=5)
                
                # ตกแต่งกราฟ
                ax.set_xlabel('จำนวนวันที่จองล่วงหน้า (Days Left)')
                ax.set_ylabel('ราคาตั๋วพยากรณ์ (INR)')
                ax.invert_xaxis() # ใกล้วันบิน (เลขน้อย) ให้อยู่ทางขวา
                ax.grid(True, linestyle='--', alpha=0.6)
                ax.legend()
                
                st.pyplot(fig)
                
                st.info("💡 **Insight:** จะสังเกตเห็นว่าโดยปกติแล้ว ยิ่งใกล้วันเดินทาง (กราฟฝั่งขวามือ) ราคาตั๋วจะพุ่งสูงขึ้นอย่างรวดเร็ว (Exponential Growth)!")
    else:
        st.info("👈 กรอกข้อมูลทางด้านซ้าย แล้วกดปุ่ม **'พยากรณ์ราคา'** เพื่อดูผลลัพธ์และกราฟแนวโน้มครับ")