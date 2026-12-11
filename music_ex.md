# Music Genre Classification — شرح البوستر للفريق

> Machine Learning Project | CNN & Mel Spectrograms
>
> الهدف من الملف إن كل واحد بالفريق يفهم المصطلحات الموجودة بالبوستر، ويقدر يشرحها بطريقته أثناء المناقشة. الشرح باللهجة الأردنية، والمصطلحات التقنية بالإنجليزي زي ما هي.

## محتويات الملف

- [01 — Introduction](#01--introduction)
- [02 — Dataset](#02--dataset)
- [03 — Audio Preprocessing and Feature Extraction](#03--audio-preprocessing-and-feature-extraction)
- [04 — CNN Architecture](#04--cnn-architecture)
- [05 — Model Training](#05--model-training)
- [06 — Song-Level Prediction](#06--song-level-prediction)
- [07 — Experimental Results](#07--experimental-results)
- [08 — Discussion and Limitations](#08--discussion-and-limitations)
- [09 — Real-World Applications](#09--real-world-applications)
- [10 — أسئلة متوقعة بالمناقشة](#10--أسئلة-متوقعة-بالمناقشة)

---

## 01 — Introduction

**Music Genre Classification :** يعني تصنيف نوع الموسيقى بشكل تلقائي. بنعطي الموديل ملف صوتي، وهو بحاول يعرف إذا نوعه Rock أو Jazz أو Metal أو غيره، بدون ما نحكيله النوع وقت التنبؤ.

**Music Genre :** نوع أو تصنيف الموسيقى. بمشروعنا عنا 10 أنواع مختلفة، وكل نوع عبارة عن Class.

**Machine Learning (ML) :** مجال بخلي الكمبيوتر يتعلم أنماط من البيانات والأمثلة بدل ما نكتبله قواعد ثابتة لكل حالة. بمشروعنا بنتعلم من أغاني معروف نوعها مسبقاً.

**Deep Learning (DL) :** جزء من Machine Learning بستخدم Neural Networks فيها طبقات متعددة، عشان تتعلم أنماط وFeatures معقدة بشكل تلقائي.

**Supervised Learning :** طريقة تدريب بنعطي فيها الموديل الـ Input ومعه الإجابة الصح (Label). يعني بنعطيه الـ Mel Spectrogram ونوع الموسيقى الحقيقي، وهو بتعلم العلاقة بينهم.

**Classification :** مهمة هدفها اختيار فئة من مجموعة فئات معروفة مسبقاً. عنا 10 فئات، والموديل بختار واحدة منها لكل أغنية.

**Convolutional Neural Network (CNN) :** نوع من الشبكات العصبية ممتاز بالتعامل مع البيانات اللي فيها ترتيب مكاني، زي الصور. إحنا حولنا الصوت لـ Mel Spectrogram على شكل مصفوفة ثنائية الأبعاد، واستخدمنا CNN عشان يتعلم الأنماط الموجودة فيها، مثل توزيع الطاقة على الترددات وتغيرها مع الزمن.

**Model :** الشبكة اللي بندربها على البيانات. بعد التدريب بتقدر تستقبل Spectrogram جديد وتطلع احتمالات الأنواع العشرة.

**Feature :** معلومة أو صفة مفيدة للموديل تساعده يميز بين الأنواع. مثلاً نمط الطاقة بترددات معينة أو تغيرها مع الوقت. الـ CNN بتتعلم Features داخلية من الـ Mel Spectrogram.

**Research Objective :** هدف مشروعنا مش بس تصنيف الأغاني، كمان نجرب إذا تجميع توقعات عشرة أجزاء من الأغنية بيعطينا نتيجة أحسن من تصنيف كل جزء لحاله.

---

## 02 — Dataset

**Dataset :** مجموعة البيانات اللي بنستخدمها بالتدريب والتقييم. بمشروعنا هي ملفات أغاني ومع كل ملف نوع الموسيقى تبعه.

**GTZAN Dataset :** Dataset معروفة بتصنيف أنواع الموسيقى، فيها بالأصل 1000 تسجيل صوتي موزعة على 10 أنواع. حذفنا الملف `jazz.00054.wav` لأنه ملف تالف، فصار العدد 999.

**Audio Recording / Audio File :** التسجيل الصوتي الأصلي. كل تسجيل بالمشروع بنجهزه بطول 30 ثانية، وبنتعامل معاه بصيغة WAV.

**WAV :** صيغة ملفات صوتية بتخزن الإشارة الصوتية. ملفات GTZAN اللي استخدمناها امتدادها `.wav`.

**Corrupted Audio File :** ملف صوتي تالف أو ما بنقدر نقرأه بشكل صحيح. حذفنا ملف Jazz واحد عشان ما يوقف معالجة البيانات.

**Class :** الفئة اللي الموديل ممكن يتوقعها. مثلاً Metal عبارة عن Class.

**Label :** النوع الحقيقي للملف الصوتي، يعني الإجابة الصح اللي بنستخدمها أثناء التدريب والتقييم.

**Label Encoding :** تحويل أسماء الأنواع لأرقام عشان الموديل يتعامل معها. استخدمنا `LabelEncoder` من Scikit-learn.

| Label | Genre |
|---:|---|
| 0 | Blues |
| 1 | Classical |
| 2 | Country |
| 3 | Disco |
| 4 | Hip-Hop |
| 5 | Jazz |
| 6 | Metal |
| 7 | Pop |
| 8 | Reggae |
| 9 | Rock |

### Dataset Split

**Training Set :** البيانات اللي الموديل بتعلم منها وبحدث الـ Weights بناءً عليها. عنا 699 أغنية، يعني 6990 Segment.

**Validation Set :** بيانات بنقيس عليها أداء الموديل خلال التدريب، وبنستخدمها بقرارات زي Early Stopping. الموديل ما بحدث الـ Weights مباشرة باستخدامها. عنا 150 أغنية، يعني 1500 Segment.

**Testing Set :** بيانات منفصلة بنستخدمها لتقييم الموديل النهائي على أمثلة ما تدرب عليها. عنا 150 أغنية، يعني 1500 Segment.

| Split | النسبة التقريبية | Songs | Segments |
|---|---:|---:|---:|
| Training | 70% | 699 | 6,990 |
| Validation | 15% | 150 | 1,500 |
| Testing | 15% | 150 | 1,500 |
| Total | 100% | 999 | 9,990 |

**Stratified Split :** تقسيم البيانات بطريقة بتحافظ تقريباً على نسب الأنواع الموسيقية بكل مجموعة. استخدمنا `stratify` عشان ما يصير نوع معين موجود بكثرة بمجموعة وقليل بمجموعة ثانية.

**Random Seed :** رقم بثبت العشوائية قدر الإمكان عشان نقدر نعيد التجربة بنفس طريقة تقسيم البيانات. استخدمنا 42.

**Data Leakage :** لما توصل للموديل أثناء التدريب معلومات من بيانات المفروض تكون منفصلة للتقييم. مثلاً لو قسمنا أغنية لعشرة أجزاء وبعدين وزعنا أجزاءها بين Training وTesting، ممكن الموديل يتعرف على نفس الأغنية اللي تدرب عليها، ويطلع Accuracy مضللة. إحنا قسمنا الملفات الأصلية أول، وبعدها عملنا Segmentation، وتأكدنا إنه ما في تداخل بين أسماء الملفات بالمجموعات.

> ملاحظة: الفصل حسب الملف بمنع تسريب أجزاء نفس الملف بين المجموعات، لكنه لحاله ما بضمن عدم وجود تسجيلات متشابهة أو أغاني من نفس الفنان بالداتا.

---

## 03 — Audio Preprocessing and Feature Extraction

**Audio Preprocessing :** تجهيز الصوت قبل ما ندخله للموديل. بمشروعنا بنوحد عدد القنوات، Sampling Rate، وطول التسجيل، وبعدين بنقسمه لأجزاء وبنحسب الـ Mel Spectrogram.

**Audio Signal :** الصوت لما يتحول لبيانات رقمية بصير سلسلة أرقام بتمثل تغير الإشارة مع الزمن.

**Waveform :** رسم بوضح شكل الإشارة الصوتية مع الزمن. المحور الأفقي هو Time، والمحور العمودي هو Amplitude. بساعدنا نشوف تغير شدة الإشارة، بس ما بعطينا توزيع الترددات بشكل مباشر.

**Amplitude :** قيمة الإشارة الصوتية بلحظة معينة. كل ما زاد مقدارها عادةً زادت قوة الإشارة، لكن الإحساس بعلو الصوت بعتمد على عوامل ثانية كمان.

**Mono Audio :** صوت بقناة واحدة بدل قناتين Stereo. حولنا كل الملفات لـ Mono باستخدام `librosa.load(..., mono=True)` عشان المدخلات تكون موحدة وأبسط.

**Sample :** قراءة رقمية واحدة لقيمة الإشارة الصوتية بلحظة زمنية معينة.

**Sampling Rate :** عدد الـ Samples بالثانية الواحدة. بمشروعنا استخدمنا 22,050 Hz، يعني 22,050 قراءة صوتية بكل ثانية.

**Hz (Hertz) :** وحدة قياس بتعني عدد المرات بالثانية. لما نحكي عن Sampling Rate فهي عدد القراءات بالثانية، ولما نحكي عن Frequency فهي عدد دورات الاهتزاز بالثانية.

**Resampling :** تغيير Sampling Rate للصوت لمعدل موحد. استخدمنا 22,050 Hz لكل الملفات عشان كل تسجيل يكون بنفس المقياس الزمني.

**Audio Duration :** مدة التسجيل. ثبتناها على 30 ثانية. إذا الملف أقصر بنضيف قيم صفرية، وإذا أطول بناخذ أول 30 ثانية ضمن طريقة التحميل والتجهيز بالكود.

**Segmentation :** تقسيم التسجيل إلى أجزاء أصغر. كل أغنية مدتها 30 ثانية قسمناها لـ 10 أجزاء، طول كل واحد 3 ثواني بدون تداخل. هيك بقدر الموديل يتعلم من أجزاء مختلفة من الأغنية.

**Segment :** جزء صوتي مدته 3 ثواني. كل Segment فيه `22050 × 3 = 66150` Sample.

**Feature Extraction :** تحويل البيانات الخام لشكل فيه معلومات مفيدة للموديل. إحنا استخرجنا Mel Spectrogram من كل Segment بدل ما ندخل موجة الصوت الخام للـ CNN.

**Frequency :** عدد اهتزازات الموجة بالثانية. الترددات المنخفضة بتمثل أصوات غليظة مثل الـ Bass، والترددات العالية بتمثل أصوات أحدّ، مثل بعض تفاصيل الـ Cymbals.

**FFT (Fast Fourier Transform) :** خوارزمية سريعة بتحول نافذة من الإشارة الصوتية من تمثيلها بالزمن لتمثيلها بالترددات. بتساعدنا نعرف مكونات التردد الموجودة بهالجزء من الصوت.

**STFT (Short-Time Fourier Transform) :** بنقسم الصوت لنوافذ قصيرة متداخلة وبنطبق Fourier Transform على كل نافذة. هيك بنعرف الترددات كيف بتتغير مع الوقت، مش بس شو الترددات الموجودة بالتسجيل ككل. هاي العملية جزء من حساب الـ Mel Spectrogram.

**FFT Size (`n_fft`) :** عدد النقاط المستخدمة بتحليل كل نافذة. بمشروعنا 2048، يعني النافذة الافتراضية تقريباً 92.9 milliseconds عند Sampling Rate = 22,050 Hz. حجم النافذة بأثر على دقة التردد والزمن.

**Hop Length :** عدد الـ Samples اللي بنتحركها بين نافذة والثانية. استخدمنا 512، يعني تقريباً 23.2 milliseconds. بما إنه أصغر من FFT Size، النوافذ بتتداخل.

**Spectrogram :** تمثيل ثنائي الأبعاد بوضح توزيع قوة الترددات مع الزمن. المحور الأفقي Time، العمودي Frequency، واللون بوضح قوة التردد بهديك اللحظة.

**Power Spectrogram :** Spectrogram بتمثل فيه القيم قدرة مكونات التردد، واللي بنحسبها عادةً من مربع مقدار ناتج الـ Fourier Transform.

**Mel Scale :** مقياس للترددات مصمم عشان يقرب من طريقة إدراك الأذن البشرية لفرق حدة الأصوات. بعطي تفاصيل أدق نسبياً للترددات المنخفضة مقارنة بالعالية.

**Mel Spectrogram :** Spectrogram محولة لمجموعة نطاقات تردد حسب Mel Scale. الناتج مصفوفة تشبه الصورة، وهاي هي المدخلات الفعلية للـ CNN بمشروعنا.

**Mel Bands (`n_mels`) :** عدد نطاقات التردد على Mel Scale. اخترنا 64، عشان هيك ارتفاع الـ Spectrogram هو 64.

**Decibel (dB) :** وحدة لوغاريتمية بتستخدم لتمثيل النسب بين مستويات الإشارة أو الطاقة. بالكود حولنا الـ Power Spectrogram لـ dB مقارنة بأعلى قيمة بكل Segment، وحصرنا المجال تقريباً بين −80 dB و0 dB. الـ 0 هون معناها أعلى قيمة بالـ Segment، مش بالضرورة مستوى الصوت المطلق.

**Normalization :** تعديل مدى القيم لشكل موحد. حولنا قيم الـ Mel Spectrogram من المجال `[-80, 0]` للمجال `[0, 1]` باستخدام `(mel_db + 80) / 80`، وبعدها استخدمنا `clip` للتأكد من الحدود. هاد بسهل عملية التدريب.

**Input Shape :** شكل البيانات اللي بتدخل للموديل. عنا `64 × 130 × 1`:

- `64` : عدد Mel Bands (نطاقات التردد).
- `130` : عدد Time Frames الناتجة عن تحليل الـ Segment.
- `1` : قناة واحدة للمصفوفة، زي صورة Grayscale من ناحية شكل المدخل.

مع إعدادات Librosa الافتراضية المستخدمة بالكود، عدد الـ Time Frames لجزء فيه 66,150 Sample هو `1 + floor(66150 / 512) = 130` بسبب الـ Center Padding.

**Librosa :** مكتبة Python لمعالجة وتحليل الصوت، استخدمناها لقراءة الملفات، Resampling، حساب Mel Spectrogram وعرض الموجة الصوتية.

### تسلسل الشغل بالمشروع

```mermaid
flowchart TD
    A[Audio file] --> B[Mono + Resampling]
    B --> C[30-second recording]
    C --> D[10 x 3-second segments]
    D --> E[Mel spectrogram]
    E --> F[Decibel conversion]
    F --> G[Normalization]
    G --> H[CNN input: 64 x 130 x 1]
```

---

## 04 — CNN Architecture

**Architecture :** تصميم الموديل وترتيب الطبقات اللي فيه. بمشروعنا عنا Data Augmentation، بعدها 4 Convolution Blocks، وبعدها Classification Layers.

**Neural Network :** مجموعة طبقات بتعمل عمليات حسابية على البيانات باستخدام Weights قابلة للتعلم. خلال التدريب بتعدل هاي الأوزان عشان تحسن التوقعات.

**Data Augmentation :** بنعمل تغييرات بسيطة على بيانات التدريب حتى الموديل يشوف أشكال متنوعة من نفس المثال ويتعلم أنماط أكثر عمومية. بمشروعنا طبقنا Random Translation وGaussian Noise داخل الموديل، وهاي الطبقات بتشتغل أثناء التدريب فقط بالوضع الطبيعي لـ Keras.

**Random Translation :** إزاحة عشوائية للـ Mel Spectrogram باتجاه الزمن. استخدمنا `width_factor=0.1` و`height_factor=0.0`، يعني ممكن نزيح المحتوى أفقياً لحدود 10% من العرض، بدون تغيير موقعه على محور التردد. الهدف إنه الموديل ما يعتمد على توقيت ثابت لظهور النمط.

**Gaussian Noise :** إضافة ضوضاء عشوائية صغيرة موزعة توزيع طبيعي للمدخلات أثناء التدريب. استخدمنا Standard Deviation بقيمة 0.02، عشان الموديل يصير أقل حساسية للتغييرات الصغيرة.

**Convolution :** عملية بيمر فيها Filter صغير على المدخلات. بكل مكان بنضرب قيم الـ Filter بالقيم المقابلة من المدخل ونجمعها. هاي العملية بتساعد الموديل يكتشف الأنماط المحلية.

**Conv2D :** طبقة Convolution بتشتغل على بعدين، عنا الزمن والتردد. بتتعلم Filters تلتقط أنماط من الـ Spectrogram.

**Filter / Kernel :** مجموعة Weights صغيرة بتتحرك على المدخل. كل Filter بتعلم يكتشف نمط معين. استخدمنا حجم `3 × 3` بكل Convolution Layers.

**Number of Filters :** عدد الـ Filters اللي بتتعلمها الطبقة. أول Block فيه 32، الثاني 64، والثالث والرابع 128. كل Filter بطلع Feature Map واحدة، فعدد الـ Filters بحدد عدد قنوات الخرج.

**Feature Map :** مصفوفة خرج من تطبيق Filter على المدخل، بتوضح وين النمط اللي تعلمه الـ Filter ظاهر وبأي قوة.

**Padding = Same :** إضافة Padding للمدخل عشان أبعاد الزمن والتردد تضل نفسها بعد الـ Convolution إذا كان Stride = 1. بمشروعنا بنصغر الأبعاد بعدين باستخدام Max Pooling.

**Stride :** عدد الخطوات اللي بتحركها العملية على المدخل بكل مرة. بالـ Conv2D عنا القيمة الافتراضية 1، وبـ Max Pooling حجم 2 × 2 الخطوة الافتراضية 2.

**Convolution Block :** مجموعة طبقات بنكررها عشان نتعلم Features بشكل تدريجي. كل Block عنا فيه Conv2D وBatch Normalization وReLU وMax Pooling، وبعض الـ Blocks فيها Dropout كمان.

**Batch Normalization :** طبقة بتنظم توزيع القيم الداخلية أثناء التدريب اعتماداً على إحصائيات الـ Batch، ومعها قيم قابلة للتعلم للتحجيم والإزاحة. بتساعد على استقرار التدريب. وقت التقييم بتستخدم الإحصائيات المتحركة اللي تعلمتها أثناء التدريب.

**Activation Function :** دالة بتضيف Non-linearity للموديل عشان يقدر يتعلم علاقات معقدة، مش بس عمليات خطية.

**ReLU (Rectified Linear Unit) :** دالة Activation بترجع صفر إذا الرقم سالب، وبترجع الرقم نفسه إذا موجب. معادلتها `ReLU(x) = max(0, x)`. استخدمناها بعد Batch Normalization.

**Max Pooling :** عملية بتقلل الأبعاد عن طريق أخذ أكبر قيمة بكل منطقة. استخدمنا نافذة `2 × 2`، فمثلاً حجم `64 × 130` بصير `32 × 65`. بتخفف الحسابات وبتحتفظ بأقوى استجابة محلية بكل منطقة.

**Dropout :** أثناء التدريب بنعطل نسبة عشوائية من الـ Activations بكل خطوة، عشان الموديل ما يعتمد على مجموعة محددة منها بشكل زائد. عنا 0.15 و0.20 و0.40 بمواقع مختلفة. وقت التنبؤ العادي ما بنعطل هاي القيم.

### طبقات الموديل حسب ترتيبها

| Layer / Block | العمليات | Output Shape (بدون Batch) |
|---|---|---|
| Input | Mel Spectrogram | 64 × 130 × 1 |
| Augmentation | Translation + Noise | 64 × 130 × 1 |
| Block 1 | 32 filters + BN + ReLU + Max Pooling | 32 × 65 × 32 |
| Block 2 | 64 filters + BN + ReLU + Max Pooling + Dropout 0.15 | 16 × 32 × 64 |
| Block 3 | 128 filters + BN + ReLU + Max Pooling + Dropout 0.20 | 8 × 16 × 128 |
| Block 4 | 128 filters + BN + ReLU + Max Pooling | 4 × 8 × 128 |
| Average Pooling | 1 × 8 | 4 × 1 × 128 |
| Flatten | تحويل لمتجه | 512 |
| Dense | 128 neurons + BN + ReLU + Dropout 0.40 | 128 |
| Output | Dense + Softmax | 10 |

**Average Pooling :** بدل ما ناخذ أكبر قيمة زي Max Pooling، بناخذ متوسط القيم داخل النافذة. استخدمنا `1 × 8` بعد آخر Block، يعني بنلخص البعد الزمني المتبقي (عرضه 8) مع الاحتفاظ بالأربع مواقع على محور التردد والـ 128 قناة. الحجم بصير `4 × 1 × 128`.

**Flatten :** بتحول المصفوفة متعددة الأبعاد لمتجه واحد بدون ما تتعلم Weights. عنا `4 × 1 × 128 = 512` قيمة.

**Dense / Fully Connected Layer :** طبقة كل Neuron فيها متصل بكل قيم الطبقة السابقة. استخدمنا Dense فيها 128 Neurons عشان تجمع الـ Features قبل التصنيف.

**Neuron :** وحدة حسابية بالشبكة بتجمع المدخلات بعد ضربها بالأوزان وإضافة Bias، وممكن تطبق Activation على النتيجة.

**Weights :** الأرقام اللي الموديل بتعلمها من التدريب وبتحدد تأثير المدخلات على الخرج.

**Bias :** قيمة إضافية قابلة للتعلم بتنضاف للناتج الحسابي ببعض الطبقات.

**Classification Layers :** الطبقات الأخيرة اللي بتجمع الـ Features اللي تعلمها الـ CNN وتحولها لتوقعات للأنواع العشرة.

**Output Layer :** آخر طبقة بالموديل، فيها 10 Neurons لأن عنا 10 Genres.

**Softmax :** دالة بتحول مخرجات آخر طبقة لاحتمالات مجموعها 1. مثلاً ممكن تعطي Rock = 0.70 وMetal = 0.20 وباقي الأنواع مجموعها 0.10. الموديل بختار النوع اللي احتماله أعلى.

**Model Parameters :** القيم المخزنة بالموديل، مثل الـ Weights والـ Bias وبعض قيم Batch Normalization. العدد الكلي بمشروعنا 309,130، منها 308,170 قابلة للتعلم و960 غير قابلة للتعلم المباشر بالـ Gradient (إحصائيات Batch Normalization المتحركة).

**Trainable Parameters :** القيم اللي الـ Optimizer بحدثها أثناء التدريب.

**Non-trainable Parameters :** قيم جزء من الموديل لكنها ما بتتحدث مباشرة بالـ Optimizer. بمشروعنا هي الإحصائيات المتحركة للـ Batch Normalization.

---

## 05 — Model Training

**Model Training :** عملية بنمرر فيها بيانات التدريب للموديل، وبنقارن توقعاته مع الـ Labels الصح، وبنعدل الـ Weights تدريجياً عشان نقلل الـ Loss.

**TensorFlow :** Framework للـ Machine Learning والـ Deep Learning بيساعدنا نبني الشبكات العصبية وندربها.

**Keras :** واجهة برمجية لبناء وتدريب الـ Neural Networks. استخدمنا Keras مع TensorFlow لتعريف طبقات الـ CNN والـ Training.

**Sequential Model :** طريقة بناء موديل بترتيب الطبقات ورا بعض، بحيث خرج كل طبقة يدخل للطبقة اللي بعدها. استخدمنا `Sequential` بمشروعنا.

**Forward Propagation :** تمرير البيانات من أول طبقة لآخر طبقة عشان الموديل يطلع Prediction.

**Backpropagation :** حساب كيف كل Weight ساهم بالخطأ، عن طريق حساب الـ Gradients من آخر الشبكة باتجاه أولها. الـ Optimizer بستخدم هاي المعلومات عشان يحدث الأوزان.

**Optimizer :** الخوارزمية اللي بتحدد طريقة تحديث الـ Weights بهدف تقليل الـ Loss.

**Adam Optimizer :** Optimizer بستخدم تقديرات متحركة للـ Gradients ومربعاتها عشان يكيف التحديث لكل Parameter. استخدمناه بمشروعنا لأنه عملي وشائع بتدريب الشبكات العصبية.

**Learning Rate :** مقدار خطوة التحديث أثناء التدريب. بدأنا بـ 0.001. لو كبير كثير ممكن التدريب يصير غير مستقر، ولو صغير كثير ممكن التعلم يصير بطيء.

**Loss Function :** دالة بتقيس قديش توقع الموديل بعيد عن الإجابة الصح. هدف التدريب تقليلها، ومش لازم تكون نفس الـ Accuracy.

**Sparse Categorical Crossentropy :** Loss Function لتصنيف أكثر من Class لما تكون الـ Labels أرقام صحيحة مثل 0 إلى 9. بشكل مبسط، إذا الموديل أعطى النوع الصح احتمال عالي، الـ Loss بتكون أقل. استخدمناها لأن الـ Labels عنا مرمزة بأرقام مش One-Hot Vectors.

**Batch :** مجموعة صغيرة من الأمثلة بنمررها للموديل مع بعض خلال خطوة تدريب.

**Batch Size :** عدد الأمثلة بالـ Batch. استخدمنا 32 Segment بكل Batch (وآخر Batch ممكن تكون أصغر). بعد حساب الـ Loss والـ Gradients للـ Batch، الـ Optimizer بحدث الأوزان.

**Epoch :** مرور كامل على بيانات التدريب مرة واحدة. حددنا Maximum Epochs = 100، مش شرط الموديل يكملهم كلهم.

**Callback :** إجراء Keras بتشغله خلال التدريب حسب أحداث أو شروط معينة. استخدمنا EarlyStopping وReduceLROnPlateau.

**Early Stopping :** إيقاف التدريب إذا الـ Validation Loss ما تحسنت بشكل كافي لفترة معينة. استخدمنا `patience=15` و`min_delta=0.0005` و`restore_best_weights=True` عشان نرجع لأفضل Weights حسب المعيار اللي بنراقبه، بدل ما نضل ندرب بدون تحسن.

**ReduceLROnPlateau :** Callback بخفض الـ Learning Rate لما الـ Validation Loss توقف عن التحسن. عنا `factor=0.5` يعني بخفضه للنص بعد `patience=5` حسب شروطه، والحد الأدنى `0.000001`.

**Regularization :** مجموعة طرق بتساعدنا نقلل اعتماد الموديل المبالغ فيه على بيانات التدريب، ونحسن قدرته على التعامل مع بيانات جديدة.

**L2 Regularization :** بنضيف عقوبة للـ Loss على الأوزان الكبيرة، حتى نشجع الموديل على حلول أقل مبالغة بقيم الأوزان. استخدمنا `l2(0.0001)` بطبقات الـ Conv2D والـ Dense ذات 128 Neuron.

**Training Accuracy :** نسبة توقعات الموديل الصح على Training Set.

**Validation Accuracy :** نسبة توقعات الموديل الصح على Validation Set. بنراقبها أثناء التدريب عشان نفهم أداءه على بيانات خارج التدريب.

**Training Loss :** قيمة الـ Loss على بيانات التدريب.

**Validation Loss :** قيمة الـ Loss على بيانات الـ Validation. ممكن تزيد حتى لو الـ Accuracy ثابتة، مثلاً إذا الموديل صار واثق بشكل كبير بتوقعات غلط. بالمشروع هي المعيار اللي راقبناه بالـ Callbacks.

**Learning Curve :** رسم بوضح كيف الـ Accuracy أو Loss بتتغير مع الـ Epochs. بالبوستر في رسم للـ Training/Validation Accuracy ورسم للـ Training/Validation Loss، وبنستخدمهم لفهم التحسن والاستقرار والـ Overfitting.

**Best Epoch :** الـ Epoch اللي سجلت أقل Validation Loss بالتجربة كانت 16، وكانت الـ Validation Accuracy عندها 79.00%. أعلى Validation Accuracy مسجلة بأي Epoch كانت 81.47%، مش بالضرورة بنفس الـ Epoch. النتائج النهائية بتعتمد على الموديل بعد استرجاع أفضل الأوزان حسب الـ Callback.

---

## 06 — Song-Level Prediction

**Prediction / Inference :** تشغيل الموديل على Input حتى يطلع توقع، بدون تحديث الأوزان. بعد التدريب بنستخدمه لتصنيف صوت جديد.

**Segment-Level Prediction :** كل جزء من الأغنية مدته 3 ثواني بيدخل للـ CNN لحاله، وبطلع 10 احتمالات، وبنقدر نختار النوع المتوقع لهالجزء.

**Song-Level Prediction :** بنجمع توقعات الأجزاء العشرة التابعة لنفس الأغنية حتى نطلع نوع واحد للأغنية كاملة.

**Class Probabilities :** الاحتمالات اللي بطلعها الـ Softmax لكل Class. كل Segment عنده 10 احتمالات مجموعها 1 تقريباً.

**Probability Averaging :** بنحسب متوسط احتمال كل Genre عبر كل الـ Segments العشرة. يعني بنجمع احتمالات Rock من كل الأجزاء ونقسمها على 10، وبنعمل نفس الشي لباقي الأنواع.

**Aggregation :** دمج عدة نتائج للحصول على نتيجة وحدة. بمشروعنا الـ Aggregation هي متوسط الـ Probabilities، مش مجرد تصويت على أسماء الأنواع.

**Argmax :** عملية بتعطينا موقع أكبر قيمة. بعد ما نحسب المتوسطات، بنستخدم `np.argmax` حتى نطلع رقم الـ Genre اللي احتماله أعلى.

مثال مبسط للتوضيح (مش نتيجة حقيقية من الـ Notebook): لو عندنا 3 أجزاء و3 أنواع بدل 10:

| Segment | Rock | Metal | Jazz |
|---|---:|---:|---:|
| 1 | 0.60 | 0.30 | 0.10 |
| 2 | 0.30 | 0.60 | 0.10 |
| 3 | 0.80 | 0.10 | 0.10 |
| Average | 0.567 | 0.333 | 0.100 |

النتيجة النهائية Rock لأنه متوسط احتماله هو الأعلى. بنفس الطريقة مشروعنا بستخدم 10 أجزاء و10 أنواع. هاي الطريقة بتخفف تأثير جزء واحد مش واضح أو توقعه غلط.

```mermaid
flowchart TD
    A[30-second song] --> B[10 segments]
    B --> C[10 Mel spectrograms]
    C --> D[CNN: 10 probabilities per segment]
    D --> E[Average probabilities across segments]
    E --> F[Argmax]
    F --> G[Final genre]
```

---

## 07 — Experimental Results

**Accuracy :** نسبة التوقعات الصح من كل التوقعات. إذا الموديل صنف 128 أغنية صح من 150، الـ Accuracy بتكون `128 / 150 = 85.33%`.

**True Positive (TP) :** مثال الموديل توقع إنه من Genre معين، وهو فعلاً من هاد الـ Genre.

**False Positive (FP) :** الموديل توقع Genre معين بس النوع الحقيقي مختلف.

**False Negative (FN) :** المثال من Genre معين فعلاً، بس الموديل توقع نوع ثاني.

**Precision :** من كل الأغاني اللي الموديل توقع إنها من Genre معين، قديش منها فعلاً من هاد النوع؟ المعادلة `TP / (TP + FP)`.

**Recall :** من كل الأغاني اللي فعلاً من Genre معين، قديش الموديل قدر يتعرف عليها صح؟ المعادلة `TP / (TP + FN)`.

**F1-Score :** مقياس بوازن بين Precision وRecall باستخدام المتوسط التوافقي: `2 × Precision × Recall / (Precision + Recall)`. مفيد لما بدنا نعرف جودة التصنيف من الناحيتين مع بعض.

**Macro Precision / Macro Recall / Macro F1-Score :** بنحسب المقياس لكل Genre لحاله، وبعدين بناخذ المتوسط العادي للأنواع العشرة. كل Genre إله نفس الوزن مهما كان عدد أمثلته. الـ Macro F1 هو متوسط قيم F1 لكل نوع، مش بالضرورة F1 محسوب من متوسط Precision وRecall.

**Classification Report :** تقرير بوضح Precision وRecall وF1-Score وSupport لكل Class، وبعطينا فكرة عن الأنواع اللي الموديل ممتاز فيها والأنواع اللي بغلط فيها.

**Support :** عدد الأمثلة الحقيقية لكل Class ببيانات التقييم. بالتقرير النهائي عنا 15 أغنية لكل Genre ضمن الـ Test Set.

**Confusion Matrix :** جدول بوضح أي أنواع انخلطت ببعض. الصفوف عادةً بتكون الـ Actual Classes والأعمدة Predicted Classes. مثال: ممكن أغنية Rock تتصنف Metal. هاد المقياس مفيد للتفسير، لكن البوستر الحالي بعرض نتائج F1 ومقارنة الـ Accuracy، مش مصفوفة Confusion Matrix فعلية.

### النتائج الفعلية من الـ Notebook

| Evaluation | Training | Validation | Testing |
|---|---:|---:|---:|
| Segment Level | 98.47% | 79.00% | 79.73% |
| Song Level | 99.86% | 85.33% | 85.33% |

| Song-Level Test Metric | Result |
|---|---:|
| Macro Precision | 85.11% |
| Macro Recall | 85.33% |
| Macro F1-Score | 84.68% |

**Percentage Points :** الفرق المباشر بين نسبتين مئويتين. لما نقارن 85.33% و79.73%، الفرق `85.33 − 79.73 = 5.60` Percentage Points. هاد مش نفس مفهوم نسبة التحسن النسبية (اللي بتكون حوالي 7.02% هون).

**Main Result :** لما جمعنا احتمالات الأجزاء، الـ Test Accuracy على مستوى الأغنية كانت 85.33%، مقابل 79.73% على مستوى الأجزاء. هاي أهم مقارنة بالبوستر، مع الانتباه إن وحدة التقييم اختلفت من Segment لأغنية.

### Class-Level F1-Score

| Genre | F1-Score |
|---|---:|
| Blues | 0.87 |
| Classical | 0.94 |
| Country | 0.80 |
| Disco | 0.67 |
| Hip-Hop | 0.85 |
| Jazz | 0.94 |
| Metal | 1.00 |
| Pop | 0.88 |
| Reggae | 0.90 |
| Rock | 0.64 |

**Class-Level Performance :** أداء الموديل لكل نوع لحاله. أفضل F1-Score عنا Metal بقيمة 1.00، وبعده Classical وJazz بقيمة 0.94. أقل نتائج كانت Rock وDisco. نتيجة Metal الممتازة هون مبنية على 15 أغنية اختبار، ومش معناها إنه الموديل مستحيل يغلط بأي أغنية Metal جديدة.

---

## 08 — Discussion and Limitations

**Discussion :** تفسير النتائج، مش بس قراءتها. مثلاً بنحكي ليش تجميع توقعات الأجزاء ممكن يكون مفيد، وشو بنستنتج من فرق التدريب والاختبار.

**Overfitting :** لما الموديل يتعلم تفاصيل بيانات التدريب بشكل زائد، فيصير ممتاز عليها بس أداؤه أقل على بيانات جديدة. عنا Song-Level Training Accuracy = 99.86% مقابل Testing Accuracy = 85.33%، يعني فرق فعلي حوالي 14.52 Percentage Points. هاد مؤشر إنه لسه في Overfitting رغم استخدام Regularization.

**Underfitting :** لما الموديل ما يتعلم الأنماط المطلوبة بشكل كافي، ويكون أداؤه ضعيف حتى على بيانات التدريب. النتائج عنا ما بتشير إنه هاي المشكلة الرئيسية.

**Generalization :** قدرة الموديل يتعامل مع أغاني جديدة ما تدرب عليها. هدفنا يكون أداؤه جيد على بيانات غير مرئية، مش بس على Training Set.

**Generalization Gap :** الفرق بين أداء التدريب وأداء Validation أو Testing. بالمشروع الفرق على مستوى الأغنية حوالي 14.52 Percentage Points حسب القيم الأصلية قبل التقريب.

**Genre Overlap :** بعض الأنواع الموسيقية بتتشابه بالإيقاع والآلات والترددات، وهذا ممكن يصعب التصنيف. تشابه Rock وMetal مثلاً تفسير محتمل، لكن ما بنقدر نجزم إنه سبب أخطاء معينة بدون تحليل التوقعات ومصفوفة الالتباس.

**Dataset Size :** حجم البيانات. 999 أغنية عدد محدود نسبياً بالنسبة لمجال الموسيقى الواسع، فممكن الموديل ما يشوف كل التنوع الموجود بالعالم الحقيقي.

**Hyperparameters :** إعدادات إحنا بنحددها قبل أو خلال تصميم التدريب، مثل Learning Rate، Batch Size، عدد Filters، Dropout Rate وحجم الـ Kernel. هاي مش نفس الـ Weights اللي الموديل بتعلمها تلقائياً.

**Hyperparameter Tuning :** تجربة قيم مختلفة للـ Hyperparameters ومقارنة النتائج على الـ Validation Set لاختيار إعدادات أحسن. مقترح لتطوير المشروع مستقبلاً، مش تجربة بحث منظمة مثبتة بالـ Notebook الحالي.

**Future Improvements :** ممكن نحسن المشروع باستخدام بيانات أكبر وأكثر تنوعاً، وتجربة Augmentation أقوى، وتعديل الـ Hyperparameters، وتقييم الموديل على Dataset ثانية للتأكد من الـ Generalization.

---

## 09 — Real-World Applications

**Music Recommendation Systems :** أنظمة بتقترح أغاني للمستخدم حسب ذوقه. تصنيف النوع ممكن يكون واحد من المدخلات اللي بتساعد نظام التوصيات، لكنه مش كافي لحاله.

**Automatic Playlist Generation :** إنشاء Playlists بشكل تلقائي حسب نوع الموسيقى، مثلاً Playlist للـ Jazz أو Rock.

**Music Library Organization :** ترتيب وتصنيف مكتبة موسيقية كبيرة بدون ما نضطر نحدد نوع كل أغنية بشكل يدوي.

**Audio Tagging :** إضافة Labels أو Tags تلقائية للملفات الصوتية، مثل Genre = Metal.

**Audio Search :** تسهيل البحث عن ملفات صوتية باستخدام معلومات مستخرجة منها، مثل البحث عن كل الأغاني المصنفة Classical.

**Music Streaming Platforms :** منصات تشغيل الموسيقى مثل Spotify وغيرها. تصنيف الأنواع ممكن يساعد بخدمات التنظيم والبحث والتوصيات. هاي أمثلة على تطبيقات ممكنة، مش معناها إن مشروعنا مرتبط فعلياً بأي منصة.

---

## 10 — أسئلة متوقعة بالمناقشة

**Q1: Why did you use a CNN for audio classification?**

لأنه حولنا الصوت لـ Mel Spectrogram، وهي مصفوفة ثنائية الأبعاد بتمثل الزمن والتردد. الـ CNN مناسب لتعلم الأنماط المحلية منها بشكل تلقائي.

**Q2: Why not feed raw audio directly into the model?**

ممكن نستخدم الصوت الخام بموديلات مناسبة، بس اخترنا Mel Spectrogram لأنه بعطينا تمثيل منظم ومفيد للترددات مع الزمن، ومناسب للـ Conv2D.

**Q3: Why use 3-second segments?**

عشان نطلع 10 أمثلة من كل أغنية ونحلل أجزاء مختلفة منها، وبعدين نجمع التوقعات على مستوى الأغنية. اخترنا 3 ثواني بالمشروع، وما بنقدر نحكي إنها أفضل مدة بشكل مطلق بدون تجارب مقارنة.

**Q4: Why split the dataset before segmentation?**

عشان ما تتوزع أجزاء نفس الأغنية بين التدريب والاختبار ويصير Data Leakage. كل أجزاء الأغنية بتضل بنفس المجموعة.

**Q5: What is the difference between a waveform and a spectrogram?**

الـ Waveform بوضح قيمة الإشارة مع الزمن. الـ Spectrogram بوضح قوة الترددات المختلفة وكيف بتتغير مع الزمن.

**Q6: Why did you use Mel Spectrograms?**

عشان نمثل الطاقة بالترددات مع الزمن على مقياس أقرب لطريقة إدراك الأذن البشرية، ونحول الصوت لمصفوفة مناسبة للـ CNN.

**Q7: What is the difference between Max Pooling and Average Pooling?**

Max Pooling بناخذ أكبر قيمة من كل منطقة، بينما Average Pooling بناخذ المتوسط. استخدمنا Max Pooling لتقليل الأبعاد بين الـ Blocks، وAverage Pooling لتلخيص الزمن قبل الـ Flatten.

**Q8: Why are there 10 neurons in the output layer?**

لأنه عنا 10 Genres، وكل Neuron بيمثل واحد منها بعد الـ Softmax.

**Q9: Why did you use Softmax and Sparse Categorical Crossentropy?**

Softmax بتعطينا احتمالات لكل الأنواع العشرة، وSparse Categorical Crossentropy بتقيس الخطأ باستخدام الـ Labels المرمزة كأرقام صحيحة.

**Q10: Does Dropout work during testing?**

لا بالوضع الطبيعي للتنبؤ بـ Keras. هو بنعطل Activations عشوائياً أثناء التدريب فقط عشان يقلل Overfitting.

**Q11: What is the difference between an epoch and a batch?**

Batch مجموعة أمثلة صغيرة (عنا 32)، وEpoch مرور كامل على كل Training Set مرة واحدة.

**Q12: What is the difference between accuracy and loss?**

Accuracy بتحسب نسبة التوقعات الصح، بينما Loss بتقيس جودة التوقعات بطريقة بتاخذ الاحتمالات بعين الاعتبار وبتساعدنا ندرب الموديل.

**Q13: Why do we need both validation and testing data?**

Validation بنستخدمها لمراقبة التدريب واتخاذ قرارات عنه، بينما Testing بنستخدمها لتقييم الموديل النهائي على بيانات منفصلة.

**Q14: How do you calculate song-level predictions?**

بنعمل Prediction لكل واحد من الأجزاء العشرة، وبناخذ متوسط احتمال كل نوع عبر الأجزاء، وبنختار أعلى متوسط باستخدام Argmax.

**Q15: Is 85.33% the accuracy of each audio segment?**

لا، هاي الـ Testing Accuracy على مستوى الأغنية الكاملة. أما الـ Segment-Level Testing Accuracy فهي 79.73%.

**Q16: Does the model suffer from overfitting?**

في مؤشر واضح على Overfitting لأنه أداء التدريب أعلى من الاختبار. استخدمنا Dropout وL2 Regularization وData Augmentation وEarly Stopping، بس المشكلة ما اختفت بالكامل.

**Q17: Why is macro F1 useful?**

لأنه بعطي كل Genre نفس الوزن لما نحسب الأداء الإجمالي، وبوازن Precision وRecall لكل نوع.

**Q18: How can you improve the model?**

نجمع بيانات أكثر، نجرب أنواع Augmentation مختلفة، نعمل Hyperparameter Tuning، ونجرب تقييم مستقل على أغاني أو Dataset ثانية.

**Q19: Did you use MFCC or SVM in this final experiment?**

لا، الـ Notebook النهائي اللي مبني عليه هاد البوستر بستخدم Mel Spectrograms مع CNN. ما بننسبله نتائج SVM أو Features مثل MFCC وChroma من تجارب ثانية.

**Q20: What is the most important conclusion of the project?**

الـ CNN قدر يتعلم أنماط من Mel Spectrograms، وتجميع احتمالات أجزاء الأغنية أعطانا Song-Level Testing Accuracy وصلت 85.33%. ومع هيك لسه عنا مجال لتحسين Generalization وتقليل Overfitting.

---

## شرح مختصر للمشروع بدقيقة

> مشروعنا هو Music Genre Classification. استخدمنا GTZAN Dataset، وبعد حذف ملف تالف صار عنا 999 أغنية موزعة على 10 Genres. قسمنا البيانات على مستوى الأغاني قبل المعالجة عشان نتجنب Data Leakage. بعدين وحدنا الصوت على 22,050 Hz وقسمنا كل أغنية لعشرة أجزاء، كل جزء ثلاث ثواني. حولنا كل جزء لـ Mel Spectrogram بحجم 64 × 130، ودربنا CNN فيه أربع Convolution Blocks. الموديل بطلع احتمالات للأنواع العشرة لكل Segment، وبناخذ متوسط الاحتمالات عشان نحدد نوع الأغنية كاملة. حققنا 79.73% Testing Accuracy على مستوى الأجزاء و85.33% على مستوى الأغاني. لسه في فرق بين التدريب والاختبار، فممكن نحسن الموديل مستقبلاً باستخدام بيانات أكثر وتطوير إعدادات التدريب.

---

## Team Members

| Name | Student ID |
|---|---|
| Zain Allateef | 202311433 |
| Laith Jaradat | 202312587 |
| Zaid Shadfan | 202311755 |
| Abdullah Abutaleb | 202313684 |

## Project Sources

- `code(1).ipynb` — الكود ونتائج التنفيذ الفعلية: Dataset split، preprocessing، model summary، training curves، classification report، ونتائج التقييم.
- `music_genre_classification_research_poster.png` — البوستر النهائي وأقسامه.
- `Music_Genre_Classification_Poster(2).pdf` — البوستر الأصلي كمرجع للتصميم والمحتوى العام.

ملاحظة: الشروحات والأمثلة التعليمية هون للتوضيح. الأرقام الخاصة بالمشروع مأخوذة من نتائج الـ Notebook، أما الأمثلة المبسطة مثل Probability Averaging فهي أمثلة افتراضية، مش نتائج تجارب إضافية. إذا في اختلاف بين رسومات البوستر المولدة بصرياً ونتائج الـ Notebook، اعتمدوا على الـ Notebook كمصدر للأرقام والمنحنيات الحقيقية.
