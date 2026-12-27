import os
import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
from hybrid_engine import HybridFundraisingSystem

st.set_page_config(page_title="PetFinder.my Smart Fundraising", page_icon="🐾", layout="wide")

# دالة التهيئة التلقائية: تنشئ البيانات وتدرب النموذج إذا لم تكن الملفات موجودة
def initialize_system_files():
    if not (os.path.exists('pets_data.csv') and os.path.exists('bandit_arms.csv') and os.path.exists('petfinder_lgbm_model.pkl')):
        with st.spinner("⏳ جاري تهيئة النظام وتدريب نموذج الذكاء الاصطناعي لأول مرة (ثانيتان فقط)..."):
            np.random.seed(42)
            num_pets = 500
            pets_df = pd.DataFrame({
                'pet_id': range(1, num_pets + 1),
                'type': np.random.choice(['Cat', 'Dog', 'Wildlife'], size=num_pets, p=[0.5, 0.4, 0.1]),
                'age_months': np.random.randint(1, 144, size=num_pets),
                'health_status': np.random.choice(['Healthy', 'Minor_Injury', 'Critical'], size=num_pets, p=[0.6, 0.25, 0.15]),
                'days_in_shelter': np.random.randint(1, 730, size=num_pets),
                'target_amount': np.random.choice([50, 100, 250, 500], size=num_pets, p=[0.4, 0.3, 0.2, 0.1]),
            })
            pets_df['is_marginalized'] = np.where((pets_df['age_months'] > 84) | (pets_df['health_status'] == 'Critical') | (pets_df['days_in_shelter'] > 365), 1, 0)
            pets_df['conservation_priority'] = np.where(pets_df['type'] == 'Wildlife', 3, np.random.choice([1, 2], size=num_pets, p=[0.8, 0.2]))
            pets_df['collected_amount'] = (pets_df['target_amount'] * np.random.uniform(0, 0.85, size=num_pets)).round(2)

            num_sessions = 2000
            sessions_df = pd.DataFrame({
                'session_id': range(1, num_sessions + 1),
                'preferred_type': np.random.choice(['Cat', 'Dog', 'Wildlife'], size=num_sessions, p=[0.5, 0.4, 0.1]),
                'avg_dwell_time': np.random.exponential(scale=45, size=num_sessions).round(1) + 5,
                'pages_viewed': np.random.randint(1, 15, size=num_sessions),
                'device_type': np.random.choice(['Mobile', 'Desktop'], size=num_sessions, p=[0.75, 0.25]),
                'hour_of_day': np.random.randint(0, 24, size=num_sessions)
            })

            num_interactions = 5000
            session_sample = sessions_df.sample(n=num_interactions, replace=True).reset_index(drop=True)
            pet_sample = pets_df.sample(n=num_interactions, replace=True).reset_index(drop=True)
            interactions_df = pd.DataFrame({
                'interaction_id': range(1, num_interactions + 1),
                'session_id': session_sample['session_id'],
                'pet_id': pet_sample['pet_id'],
                'suggested_amount': np.random.choice([3, 5, 10, 20], size=num_interactions, p=[0.4, 0.35, 0.15, 0.1])
            })

            type_match = (session_sample['preferred_type'] == pet_sample['type']).astype(int)
            prob = np.clip(0.05 + (0.15 * type_match) + (0.002 * np.minimum(session_sample['avg_dwell_time'], 120)) + (0.10 * pet_sample['is_marginalized'] * (session_sample['avg_dwell_time'] > 50)) + (0.08 * (pet_sample['conservation_priority'] == 3)) - (0.01 * interactions_df['suggested_amount']), 0.01, 0.90)
            interactions_df['donated'] = np.random.binomial(1, prob)

            bandit_arms_df = pd.DataFrame({
                'arm_id':,
                'strategy_name': ['Progress_Bar_Urgency', 'Tangible_Micro_Item', 'Marginalized_Hero_Appeal', 'Rare_Species_Protection'],
                'alpha':,
                'beta': [1, 1, 1, 1]
            })

            pets_df.to_csv('pets_data.csv', index=False)
            bandit_arms_df.to_csv('bandit_arms.csv', index=False)

            data = interactions_df.merge(sessions_df, on='session_id', how='left').merge(pets_df, on='pet_id', how='left')
            data['type_match'] = (data['preferred_type'] == data['type']).astype(int)
            data['funding_progress'] = data['collected_amount'] / data['target_amount']
            data['remaining_amount'] = data['target_amount'] - data['collected_amount']
            data['empathy_marginalized_fit'] = ((data['avg_dwell_time'] > 50) & (data['is_marginalized'] == 1)).astype(int)

            categorical_cols = ['preferred_type', 'device_type', 'type', 'health_status']
            for col in categorical_cols:
                data[col] = data[col].astype('category')

            features = ['preferred_type', 'avg_dwell_time', 'pages_viewed', 'device_type', 'hour_of_day', 'type', 'age_months', 'health_status', 'days_in_shelter', 'target_amount', 'is_marginalized', 'conservation_priority', 'suggested_amount', 'type_match', 'funding_progress', 'remaining_amount', 'empathy_marginalized_fit']
            model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=15, random_state=42, verbose=-1)
            model.fit(data[features], data['donated'])
            joblib.dump({'model': model, 'features': features, 'categorical_cols': categorical_cols}, 'petfinder_lgbm_model.pkl', compress=3)

# تشغيل التهيئة التلقائية قبل تحميل النظام
initialize_system_files()

if 'engine' not in st.session_state:
    st.session_state.engine = HybridFundraisingSystem()
    st.session_state.pets_df = pd.read_csv('pets_data.csv')
    st.session_state.current_pitch = None
    st.session_state.total_raised = 0

engine = st.session_state.engine
pets_df = st.session_state.pets_df

st.title("🐾 نظام التبرع الذكي منخفض التكلفة (PetFinder.my)")
st.markdown("نظام هجين يجمع بين **LightGBM** لتحديد احتمالية التبرع و **Thompson Sampling** للتعلم اللحظي بأقل تكلفة تشغيل.")
st.divider()

col_sim, col_ui = st.columns([1, 1.5], gap="large")

with col_sim:
    st.subheader("1️⃣ محاكاة سلوك الزائر الحالي")
    pref_type = st.selectbox("النوع المفضل للزائر:", ['Cat', 'Dog', 'Wildlife'], format_func=lambda x: {'Cat': 'قطط 🐱', 'Dog': 'كلاب 🐶', 'Wildlife': 'حياة برية نادرة 🦉'}[x])
    dwell_time = st.slider("متوسط مدة القراءة (ثانية):", 5, 120, 65)
    pages_viewed = st.slider("عدد الصفحات المتصفحة:", 1, 15, 5)
    device = st.radio("نوع الجهاز:", ['Mobile', 'Desktop'], horizontal=True)
    hour = st.slider("ساعة الزيارة (0 - 23):", 0, 23, 20)
    
    if st.button("🔄 توليد عرض تبرع مخصص الآن", type="primary", use_container_width=True):
        visitor_session = {'preferred_type': pref_type, 'avg_dwell_time': float(dwell_time), 'pages_viewed': pages_viewed, 'device_type': device, 'hour_of_day': hour}
        st.session_state.current_pitch = engine.get_personalized_pitch(visitor_session, pets_df)

with col_ui:
    st.subheader("2️⃣ بطاقة العرض التفاعلية (ما يراه الزائر)")
    if st.session_state.current_pitch is None:
        st.info("👈 اضغطي على زر **توليد عرض تبرع مخصص** لمشاهدة قرار النظام الهجين.")
    else:
        pitch = st.session_state.current_pitch
        pet_info = pets_df[pets_df['pet_id'] == pitch['pet_id']].iloc[0]
        messages = {
            'Progress_Bar_Urgency': f"⏳ **اقتربنا من الهدف!** تبقى القليل لإكمال علاج هذا الحيوان. ساهم بـ **${pitch['suggested_amount']}** لإغلاق الحالة اليوم.",
            'Tangible_Micro_Item': f"🍲 **تبرع ملموس:** مبلغ **${pitch['suggested_amount']}** فقط يوفر وجبات صحية متكاملة لهذا الحيوان طوال الأسبوع.",
            'Marginalized_Hero_Appeal': f"❤️ **كن بطله الوحيد:** هذا الحيوان ينتظر فرصة منذ {pet_info['days_in_shelter']} يوماً. دعمك بـ **${pitch['suggested_amount']}** يصنع الفارق.",
            'Rare_Species_Protection': f"🌍 **حماية التنوع البيئي:** ساهم بـ **${pitch['suggested_amount']}** لحماية هذه الفصيلة النادرة وتوفير الرعاية البيطرية لها."
        }
        with st.container(border=True):
            badge = "🌟 حالة مهمشة / أولوية قصوى" if pitch['is_marginalized'] == 1 else "🐾 حالة إنقاذ"
            st.caption(f"رقم الحالة: #{pitch['pet_id']} | التصنيف: {badge}")
            st.markdown(f"### {messages[pitch['strategy_name']]}")
            progress = min(float(pet_info['collected_amount'] / pet_info['target_amount']), 1.0)
            st.progress(progress, text=f"تم جمع ${pet_info['collected_amount']} من أصل ${pet_info['target_amount']}")
            
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if st.button(f"✅ تبرع الآن (${pitch['suggested_amount']})", type="primary", use_container_width=True):
                    engine.update_bandit_feedback(arm_id=pitch['arm_id'], donated=1)
                    st.session_state.pets_df.loc[pets_df['pet_id'] == pitch['pet_id'], 'collected_amount'] += pitch['suggested_amount']
                    st.session_state.total_raised += pitch['suggested_amount']
                    st.success("شكراً لتبرعك! تم تحديث نموذج Thompson Sampling فوراً.")
                    st.rerun()
            with btn_col2:
                if st.button("❌ تخطي العرض", use_container_width=True):
                    engine.update_bandit_feedback(arm_id=pitch['arm_id'], donated=0)
                    st.warning("تم تسجيل التخطي وتحديث احتمالات الرسالة في الخلفية.")
                    st.rerun()

st.divider()
st.subheader("3️⃣ لوحة مراقبة النظام الهجين")
m1, m2, m3 = st.columns(3)
m1.metric("إجمالي التبرعات في الجلسة", f"${st.session_state.total_raised}")
if st.session_state.current_pitch:
    m2.metric("احتمالية التبرع المتوقعة (LightGBM)", f"{st.session_state.current_pitch['predicted_prob']*100:.1f}%")
    m3.metric("الاستراتيجية المختارة (Thompson Sampling)", st.session_state.current_pitch['strategy_name'])

bandit_display = engine.bandit_df.copy()
bandit_display['نسبة النجاح التقديرية'] = (bandit_display['alpha'] / (bandit_display['alpha'] + bandit_display['beta']) * 100).round(1).astype(str) + '%'
st.dataframe(bandit_display, use_container_width=True, hide_index=True)
