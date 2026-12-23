# نبض | Heart Disease Project

مشروع تعليمي لتصنيف مرض القلب المبلّغ عنه في بيانات BRFSS 2020.

## ملفات التسليم

- `heart_disease_4_models.ipynb` النوتبوك النهائية. تقارن Logistic Regression وRandom Forest وHistGradientBoosting وXGBoost.
- `heart_2020_cleaned.csv` البيانات.
- `index.html` الموقع العربي والإنجليزي، بالوضعين الفاتح والداكن.
- `model.json` أشجار XGBoost وتجهيز البيانات المصدّرة من النموذج المختار.
- `artifacts/` النماذج وملفات التجهيز ونتائج المقارنة الناتجة من التدريب.
- `features.py` تجهيز الخصائص المستخدم في النوتبوك.
- `requirements.txt` مكتبات Python.
- `export_pages.py` و`pages-model.js` لتصدير XGBoost إلى الموقع بعد إعادة التدريب.

اختير XGBoost بناءً على ROC-AUC للتحقق المتقاطع في التشغيل الحالي. أُعيد تدريب النماذج وحُفظت نتائجها في `artifacts`. قورنت نتائج الموقع بنتائج XGBoost في Python على 30 صفًا، وكان أكبر فرق أقل من 0.000001.

## التشغيل

افتحي `index.html` مباشرة في المتصفح. للمشروع على GitHub Pages ارفعي `index.html` إلى جذر المستودع وفعّلي Settings → Pages → Deploy from a branch → main / root.

لتشغيل النوتبوك ثبتي مكتبات `requirements.txt` في بيئة Python 3.12 ثم افتحي النوتبوك وشغّلي الخلايا بالترتيب. بعد التدريب يمكن تشغيل `python export_pages.py` لتحديث الموقع إذا ظل XGBoost هو النموذج المختار.

النوتبوك القديمة `heart_disease_full_pipeline.ipynb` نسخة سابقة محفوظة للرجوع إليها، ولا تدخل في التسليم النهائي.

## حدود الاستخدام

درجة النموذج تعليمية وتعتمد على بيانات استبيان وأوزان للفئات. لا تمثل احتمالًا طبيًا معايرًا أو تشخيصًا أو خطر إصابة مستقبلية.
