import numpy as np
import pandas as pd
import joblib

class HybridFundraisingSystem:
    def __init__(self, model_path='petfinder_lgbm_model.pkl', bandit_path='bandit_arms.csv'):
        # 1. تحميل حزمة نموذج LightGBM الخفيف
        bundle = joblib.load(model_path)
        self.model = bundle['model']
        self.features = bundle['features']
        self.categorical_cols = bundle['categorical_cols']
        
        # 2. تحميل جدول أذرع الاختبار اللحظي (Thompson Sampling)
        self.bandit_df = pd.read_csv(bandit_path)
        self.bandit_path = bandit_path

    def recommend_pet_and_amount(self, user_session, candidate_pets):
        """المرحلة الأولى: استخدام LightGBM لاختيار أفضل (حيوان + مبلغ) للزائر"""
        amounts = [3, 5, 10, 20]
        
        # إنشاء جميع التركيبات الممكنة بين الحيوانات المتاحة والمبالغ المقترحة
        candidates = candidate_pets.assign(key=1).merge(
            pd.DataFrame({'suggested_amount': amounts, 'key': 1}), on='key'
        ).drop('key', axis=1)
        
        # إضافة بيانات جلسة الزائر الحالية لكل صف
        for col, val in user_session.items():
            candidates[col] = val
            
        # حساب الميزات التفاعلية (نفس خطوات التدريب)
        candidates['type_match'] = (candidates['preferred_type'] == candidates['type']).astype(int)
        candidates['funding_progress'] = candidates['collected_amount'] / candidates['target_amount']
        candidates['remaining_amount'] = candidates['target_amount'] - candidates['collected_amount']
        candidates['empathy_marginalized_fit'] = (
            (candidates['avg_dwell_time'] > 50) & (candidates['is_marginalized'] == 1)
        ).astype(int)
        
        # تحويل الأعمدة الفئوية
        for col in self.categorical_cols:
            candidates[col] = candidates[col].astype('category')
            
        # التنبؤ باحتمالية التبرع في أجزاء من الثانية
        X_pred = candidates[self.features]
        candidates['donation_prob'] = self.model.predict_proba(X_pred)[:, 1]
        
        # حساب العائد المتوقع (الاحتمالية × المبلغ) لاختيار العرض الأعلى جدوى
        candidates['expected_value'] = candidates['donation_prob'] * candidates['suggested_amount']
        
        # اختيار أفضل عرض (أعلى عائد متوقع)
        best_offer = candidates.loc[candidates['expected_value'].idxmax()]
        return best_offer

    def select_message_strategy(self, best_offer):
        """المرحلة الثانية: استخدام Thompson Sampling لاختيار أفضل رسالة إقناع"""
        # سحب عينة عشوائية من توزيع بيتا (Beta Distribution) لكل رسالة
        samples = np.random.beta(self.bandit_df['alpha'], self.bandit_df['beta'])
        
        # تعزيز ذكي: إعطاء دفعة بسيطة لرسائل التهميش والندرة إذا كان الحيوان المختار كذلك
        if best_offer['is_marginalized'] == 1:
            samples[self.bandit_df['strategy_name'] == 'Marginalized_Hero_Appeal'] *= 1.15
        if best_offer['conservation_priority'] == 3:
            samples[self.bandit_df['strategy_name'] == 'Rare_Species_Protection'] *= 1.15
            
        best_arm_idx = np.argmax(samples)
        return self.bandit_df.iloc[best_arm_idx]

    def get_personalized_pitch(self, user_session, pets_df):
        """الدالة الرئيسية التي تستدعيها واجهة الموقع عند دخول الزائر"""
        # اختيار عينة من 30 حيواناً متاحاً لتسريع المعالجة وتقليل التكلفة
        sample_pets = pets_df[pets_df['collected_amount'] < pets_df['target_amount']].sample(min(30, len(pets_df)))
        
        best_offer = self.recommend_pet_and_amount(user_session, sample_pets)
        best_strategy = self.select_message_strategy(best_offer)
        
        return {
            'pet_id': int(best_offer['pet_id']),
            'pet_type': best_offer['type'],
            'is_marginalized': int(best_offer['is_marginalized']),
            'suggested_amount': int(best_offer['suggested_amount']),
            'predicted_prob': round(float(best_offer['donation_prob']), 3),
            'arm_id': int(best_strategy['arm_id']),
            'strategy_name': best_strategy['strategy_name']
        }

    def update_bandit_feedback(self, arm_id, donated):
        """المرحلة الثالثة: التحديث اللحظي للنظام بعد قرار الزائر (بدون إعادة تدريب ثقيلة)"""
        idx = self.bandit_df.index[self.bandit_df['arm_id'] == arm_id][0]
        if donated == 1:
            self.bandit_df.at[idx, 'alpha'] += 1
        else:
            self.bandit_df.at[idx, 'beta'] += 1
            
        # حفظ التحديث الخفيف
        self.bandit_df.to_csv(self.bandit_path, index=False)

# ==========================================
# تجربة حية للنظام الهجين عند دخول زائر جديد
# ==========================================
if __name__ == "__main__":
    pets_df = pd.read_csv('pets_data.csv')
    engine = HybridFundraisingSystem()
    
    # محاكاة زائر جديد يتصفح القطط وطال بقاؤه في القراءة (متعاطف)
    new_visitor = {
        'preferred_type': 'Cat',
        'avg_dwell_time': 75.0,
        'pages_viewed': 6,
        'device_type': 'Mobile',
        'hour_of_day': 21
    }
    
    # 1. النظام يولد العرض المخصص في أجزاء من الثانية
    recommendation = engine.get_personalized_pitch(new_visitor, pets_df)
    print("--- العرض المولد للزائر ---")
    print(recommendation)
    
    # 2. محاكاة استجابة الزائر (قام بالتبرع = 1) وتحديث Thompson Sampling فوراً
    engine.update_bandit_feedback(arm_id=recommendation['arm_id'], donated=1)
    print("\n--- تم تحديث ذاكرة Thompson Sampling بنجاح ---")
    print(engine.bandit_df[['strategy_name', 'alpha', 'beta']])
