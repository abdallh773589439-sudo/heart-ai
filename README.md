# مشروع الذكاء الاصطناعي للتنبؤ بمخاطر فشل القلب (المحاضرات 2–8)

## محتويات المجلد
- `index.html`: واجهة المشروع التفاعلية الكاملة (تعمل مباشرة في أي متصفح بدون سيرفر).
- `heart_ai_project.py`: كود بايثون لتدريب النماذج الثلاثة (`LogisticRegression` و `MLPClassifier` و `KMeans`) وحفظها بـ `joblib`.
- `heart_failure_clinical_records_dataset.csv`: مجموعة البيانات السريرية (299 مريضاً).

## تشغيل كود بايثون محلياً
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
python heart_ai_project.py
```

## نشر المشروع والحصول على رابط مباشر مجاناً (Netlify Drop)
1. فك ضغط ملف `heart_ai_project_complete.zip`.
2. افتح موقع: https://app.netlify.com/drop
3. اسحب مجلد المشروع (الذي يحتوي على `index.html`) وأفلته في الصفحة.
4. سيعطيك الموقع فوراً رابطاً عاماً بصيغة `https://...netlify.app` يمكنك فتحه من جوالك أو مشاركته مع الدكتور.

## نشر دائم عبر GitHub Pages
1. أنشئ مستودعاً جديداً (Public Repository) على GitHub.
2. ارفع الملفات (أهمها `index.html`).
3. من الإعدادات **Settings → Pages** اختر الفرع `main` ثم اضغط **Save**، وسيعمل الرابط خلال دقيقة.
