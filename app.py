import streamlit as st
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import tempfile

# 设置页面
st.set_page_config(
    page_title="支气管炎风险检测系统",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 支气管炎风险检测系统")
st.markdown("上传音频文件分析支气管炎风险")

# 加载模型
@st.cache_resource
def load_models():
    try:
        model = load_model("models/bronchitis_model.h5")
        label_encoder = np.load("models/label_encoder.npy", allow_pickle=True)
        st.success("✅ 模型加载成功")
        return model, label_encoder
    except Exception as e:
        st.error(f"❌ 模型加载失败: {str(e)}")
        return None, None

class BronchitisPredictor:
    def __init__(self):
        self.model, self.label_encoder = load_models()
        self.max_pad_len = 174

    def extract_features(self, file_buffer):
        try:
            # 保存临时文件
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                tmp_file.write(file_buffer.getvalue())
                temp_path = tmp_file.name
            
            audio, sample_rate = librosa.load(temp_path, sr=22050, duration=3.0)
            mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
            
            # 清理临时文件
            os.unlink(temp_path)
            
            pad_width = self.max_pad_len - mfccs.shape[1]
            if pad_width < 0:
                mfccs = mfccs[:, :self.max_pad_len]
            else:
                mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
            return mfccs
        except Exception as e:
            st.error(f"音频处理失败: {str(e)}")
            return None

    def predict(self, file_buffer):
        if self.model is None:
            return "系统错误: 模型未加载", 0.0
            
        features = self.extract_features(file_buffer)
        if features is None:
            return "无法处理音频文件", 0.0

        try:
            features = features[np.newaxis, ..., np.newaxis]
            prediction = self.model.predict(features, verbose=0)
            predicted_index = np.argmax(prediction)
            predicted_label = self.label_encoder[predicted_index]
            confidence = np.max(prediction)

            # 计算风险概率
            bronchitis_prob = 0.0
            if predicted_label == "bronchitis":
                bronchitis_prob = confidence
            elif predicted_label == "healthy_breath":
                bronchitis_prob = 1 - confidence
            elif predicted_label == "healthy_voice":
                bronchitis_idx = np.where(self.label_encoder == "bronchitis")[0][0]
                bronchitis_prob = prediction[0][bronchitis_idx]

            return predicted_label, bronchitis_prob
        except Exception as e:
            st.error(f"预测错误: {str(e)}")
            return "分析失败", 0.0

def main():
    st.sidebar.title("导航")
    app_mode = st.sidebar.radio("选择功能", ["上传分析", "系统信息"])
    
    if app_mode == "上传分析":
        st.header("📁 上传音频分析")
        
        uploaded_file = st.file_uploader(
            "选择音频文件 (WAV, MP3, M4A, FLAC)", 
            type=['wav', 'mp3', 'm4a', 'flac']
        )
        
        if uploaded_file is not None:
            # 显示文件信息
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**文件名:** {uploaded_file.name}")
            with col2:
                st.write(f"**文件大小:** {uploaded_file.size / 1024:.1f} KB")
            
            # 播放音频
            st.audio(uploaded_file.getvalue(), format="audio/wav")
            
            if st.button("开始分析", type="primary"):
                with st.spinner("分析中，请稍候..."):
                    predictor = BronchitisPredictor()
                    label, risk = predictor.predict(uploaded_file)
                    
                    # 显示结果
                    st.subheader("📊 分析结果")
                    st.markdown("---")
                    
                    result_col1, result_col2 = st.columns(2)
                    with result_col1:
                        st.metric("检测类型", label.replace('_', ' ').title())
                    with result_col2:
                        st.metric("风险概率", f"{risk:.2%}")
                    
                    # 风险评估
                    st.subheader("🏥 医疗建议")
                    if risk > 0.7:
                        st.error("**高风险** - 建议立即咨询呼吸科医生")
                        st.info("请尽快进行专业医疗检查")
                    elif risk > 0.4:
                        st.warning("**中度风险** - 建议安排医疗咨询")
                        st.info("请关注症状变化并及时就医")
                    else:
                        st.success("**低风险** - 保持健康监测")
                        st.info("目前未发现明显风险，建议定期检查")
    
    elif app_mode == "系统信息":
        st.header("ℹ️ 系统信息")
        st.markdown("""
        ### 关于系统
        
        **技术架构:**
        - 深度学习 + 音频特征分析
        - 基于TensorFlow的卷积神经网络
        - MFCC音频特征提取
        
        **使用方法:**
        1. 上传清晰的呼吸声或语音录音
        2. 系统自动分析音频特征
        3. 获取风险评估报告
        
        **注意事项:**
        ⚠️ 本系统为辅助筛查工具，不能替代专业医疗诊断
        ⚠️ 高风险结果请及时就医
        ⚠️ 确保音频质量清晰，录制环境安静
        """)

if __name__ == "__main__":
    main()