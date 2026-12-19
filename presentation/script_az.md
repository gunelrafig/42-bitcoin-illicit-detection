# Müdafiə ssenarisi (Azərbaycanca): "Does the Network Matter?"

Komanda 42: Afandiyeva, Zhala · Burziyeva, Nazrin · Garayzada, Gunel · Gorchuyeva, Kheyransa
Çıxış: 15 dəqiqə, 4 nəfər. Sonra 10 dəqiqə fərdi suallar.
Slaydlar ingiliscədir: `presentation/presentation.pdf` (17 slayd + 2 ehtiyat slayd).
Bu fayl hazırlıq üçündür: məzmun ingilis ssenarisi (`script_en.md`) ilə eynidir.

| Natiq | Slaydlar | Mövzu | Vaxt |
|---|---|---|---|
| Gunel | 1–4 | Motivasiya, data, balanssızlıq, protokol | 3:30 |
| Kheyransa | 5–8 | Feature-lər, modellər, əsas nəticə, edge təcrübəsi | 3:45 |
| Zhala | 9–12 | RF-ə qraf sütunları, train/val/test, overfitting, kalibrasiya | 3:45 |
| Nazrin | 13–17 | Step 43, drift, yenidən öyrətmə, müzakirə, istifadə yerləri, nəticə | 3:50 |

Hər natiq üçün qayda: rəqəm deyəndə həmişə **hansı model, hansı feature-lər, hansı edge-lər və hansı split**
olduğunu da deyin. Bu ssenaridəki hər rəqəm slaydlarda, hesabatda və ya `study/tables/` qovluğundadır.

---

## Gunel (slayd 1–4, 3:30)

**Slayd 1: Başlıq (0:20)**
Sabahınız xeyir. Biz 42-ci komandayıq. Sualımız başlıqdadır: tranzaksiya şəbəkəsi qanunsuz Bitcoin
tranzaksiyalarını tapmağa həqiqətən kömək edirmi, əgər modeli bankın istifadə etdiyi kimi, gələcək üzərində yoxlasaq?

**Slayd 2: Motivasiya (0:50)**
Çirkli pulların yuyulmasına qarşı analitiklər hər tranzaksiyanı yoxlaya bilmir, ona görə model düzgün halları
siyahının başına qoymalıdır. Şəkil qrafın niyə kömək etməli olduğunu göstərir. Train step 29-da 4,275
tranzaksiya var, onlardan 329-u illicit-dir. 224 ödəniş bir illicit tranzaksiyadan digərinə gedir, və onları
izləyəndə 183 illicit tranzaksiya bir zəncir əmələ gətirir: hər biri növbətisinə ödəyir. Bu zəncir soldadır. Sağda
eyni 183 tranzaksiya edge-lər qarışdırıldıqdan sonra: hər birinin edge sayı eyni qalır, amma tərəf-müqabilləri
təsadüfidir. Cəmi 16 illicit-illicit ödəniş qalır və ən uzun parça 3 tranzaksiyadır. Bütün train step-lərində belə
ödənişlər 634-ə qarşı 102-dir. Deməli illicit pul birlikdə hərəkət edir və qraf neyron şəbəkəsi qalib gəlməlidir.
Sualımız: sonrakı həftələrdə bu doğrudurmu? Cavab bank və kripto birjaların compliance komandaları, Mərkəzi Bank və
nəzarət orqanları, və maliyyə kəşfiyyatı analitikləri üçün önəmlidir.

**Slayd 3: Data (1:00)**
Weber və həmkarlarının 2019-cu il Elliptic datasından istifadə edirik. 203,769 tranzaksiya və 234,355 pul axını
edge-i var, 49 time step-də, hər biri təxminən iki həftə. Heç bir edge time step-lər arasında keçmir və edge-lərin
feature-i yoxdur. Tranzaksiyaların yalnız 23 %-i etiketlidir: 4,545 qanunsuz (illicit) və 42,019 qanuni (licit).
Qalan 157,205-i naməlumdur. Naməlum node-ları qrafda saxlayırıq, çünki onlar mesaj ötürür, amma loss-a heç nə
əlavə etmirlər. Balanssızlıq güclüdür: illicit etiketlilərin 9.8 %-i, bütün tranzaksiyaların 2.2 %-idir. Zamanla
da çox dəyişir: step 46-da 0.3 %, step 13-də 36 %. Nöqtəli xətt step 43-dür, dark market-in bağlanması. Data
lisenziyası CC BY-NC-ND-dir, ona görə data repozitoriyamızda yoxdur.

**Slayd 4: Protokol (1:05)**
Zamana görə bölürük: step 1–29 train, 30–34 validation, 35–49 test. Cədvəl sayları göstərir. Son sətirə baxın:
bağlanmadan sonra testdə cəmi 169 illicit hal var, etiketlilərin 2.5 %-i. Modellər induktivdir: yalnız train
alt-qrafında öyrənirlər. Illicit nadir olduğu üçün loss bir illicit halı bir licit haldan 8.2 dəfə çox sayır.
Qərar həddi (threshold) bir dəfə, validation-da illicit F1-i maksimum edən dəyər kimi seçilir və testdə
dəyişmədən istifadə olunur. Hər rəqəm üç seed-in ortasıdır: 42, 43 və 44. Hər seçim (training recipe, edge
görünüşü, feature dəsti) validation-da edilib. Test yalnız bir dəfə, sonda qiymətləndirilib. Illicit precision,
recall və F1, PR-AUC, ilk 100-də precision (təsadüfi sıralama 0.065 verir), Brier score və kalibrasiya xətasını
göstəririk. İndi Kheyransa feature-ləri və modelləri izah edəcək.

---

## Kheyransa (slayd 5–8, 3:45)

**Slayd 5: Feature-lər (1:10)**
Hər tranzaksiyanın 93 local feature-i var: öz məbləğləri, komissiyası, giriş və çıxış sayı, anonimləşdirilmiş.
Faylda 94-dür; time step-i çıxardıq, çünki test step-ləri train-də heç vaxt görünmür, time step yalnız ID kimi
işləyərdi. Data həm də 72 aggregate feature verir: bir hop qonşuların maksimum, minimum, orta və standart
kənarlaşması. Local və aggregate birlikdə "all" adlandırdığımız 165 sütundur.
Aggregate-ləri silməmişik. Hər modeli onlarla və onlarsız işlətdik. Səbəb: aggregate-lər artıq əl ilə hazırlanmış
bir hop qraf xülasəsidir. Əgər GNN yalnız onlar olmayanda kömək edirsə, sadəcə onları yenidən öyrənir.
Üç növ qraf sütunu da qurduq: dərəcə və PageRank kimi 5 structure sütunu; 372 "chain" sütunu, yəni ödəyənlərin,
alanların, ödəyənlərin ödəyənlərinin və alanların alanlarının orta local feature-ləri, iki hop; və 64 rəqəmlik
GNN embedding.

**Slayd 6: Modellər və edge görünüşləri (1:00)**
Logistic regression xətti minimumdur. Random forest bu datada ən güclü dərc olunmuş baseline-dır. MLP elə
edge-siz GNN-dir, ona görə ədalətli "qrafsız" kontrolumuzdur. GCN, GraphSAGE və GAT qonşu məlumatını
qarışdırmağın üç standart yoludur. Bütün neyron modellərin iki qatı var, yəni iki hop görürlər, 64 gizli vahidlə.
Hybrid model feature-lər üstəgəl GNN embedding üzərində random forest-dir, Weber-in məqaləsindəki kimi.
Sağda altı edge görünüşü var. İkisi kontroldur: edge-siz, və shuffled, burada hər node-un dərəcəsini saxlayıb onu
eyni step-də təsadüfi node-lara bağlayırıq. Digər dördü real qrafdır, istiqamətsiz və ya istiqamətli. Recipe və
edge görünüşü validation PR-AUC ilə seçilib. Cəmi 885 run etdik.

**Slayd 7: Əsas nəticə (1:00)**
Bu test nəticəsidir, step 35–49, 1,083 illicit hal. Birinci sualın cavabı aydındır: heç bir GNN random forest-i
keçmir. Ən yaxşı GNN, local feature-lər və reversed edge-lərlə GAT, illicit F1 0.610 alır, seed-lər arasında böyük
fərqlə. Local feature-lərlə random forest 0.762 alır və ilk 100-ü hamısı illicit-dir. Səbəb precision sütunundadır:
GNN-lər illicit halların oxşar hissəsini tutur, recall 0.54–0.73, amma precision-ları cəmi 0.39–0.56-dır. Çox daha
çox yalançı həyəcan verirlər. Ən yaxşı sətirlər qraf sütunlu random forest-dir, təxminən 0.79. Zhala bu artımın
real olub-olmadığına baxacaq.

**Slayd 8: Edge təcrübəsi (0:50)**
GNN daxilində qraf kömək edirmi? Hər sütun altı model-feature cütünün ortasıdır. Shuffled edge-lər altı cütün
hamısında həm real edge-lərdən, həm də edge-siz variantdan aşağıdır. Deməli modellər edge-lərdən istifadə edir və
səhv edge-lər zərər verir. Amma real istiqamətsiz edge-lər, 0.509, edge-siz variantdan, 0.544, aşağıdır. Hər cüt
üçün ən yaxşı real görünüş altıdan beşində edge-siz variantı keçir, amma validation-da seçdiyimiz görünüş testdə
yalnız altıdan ikisində keçir. Bizim oxunuşumuz: struktur siqnal daşıyır, amma bu feature-lər üzərində GNN eyni
şəbəkənin edge-siz versiyasını keçmir.

---

## Zhala (slayd 9–12, 3:45)

**Slayd 9: Random forest-də qraf məlumatı (1:10)**
Burada hər sətir eyni random forest-dir: eyni parametrlər, seed-lər və threshold qaydası. Yalnız sütunlar dəyişir.
Əvvəl local və all: 0.762 və 0.759. 72 aggregate forest üçün heç nə əlavə etmir. Chain sütunları local F1-i
0.762-dən 0.789-a qaldırır və üç seed-in hamısı artır. Shuffled qrafla eyni sütunlar 0.758 verir, yəni artım real
qraf tələb edir. GNN embedding all F1-i 0.759-dan 0.787-yə qaldırır, amma edge-siz öyrədilmiş şəbəkənin
embedding-i artıq 0.771 verir, yəni artımın təxminən yarısı edge-lərdən deyil. Eyni konfiqurasiyanı eyni seed-lərlə
yenidən işlədəndə GPU bir az fərqli embedding verdi və forest cəmi 0.764 aldı. Ona görə embedding artımına
güvənmirik. Chain artımı isə dəqiqdir: forest və chain sütunları deterministikdir. Chain artımı precision-dandır:
yalançı həyəcanlar orta hesabla 170-dən 105-ə düşür, tutulan illicit hallar isə 1,083-dən 772 qalır. Qırmızı ilə
iki xəbərdarlıq: hər artım yalnız bir feature dəstində görünür və validation-da hər iki artım təxminən sıfırdır.
Deməli bu variantları əvvəlcədən seçə bilməzdik.

**Slayd 10: Train, validation, test (0:50)**
Hər model üçün göy train, narıncı validation, boz test, hamısı illicit F1. Train-dən validation-a əksər modellər
bir az itirir: forest 1.00-dan 0.96-ya, GraphSAGE 0.996-dan 0.894-ə. Logistic regression underfit edir:
validation-da train-dən yaxşıdır. Validation-dan test-ə hər model çox itirir: forest 0.96-dan 0.76-ya, GNN-lər
0.49–0.61-ə. Deməli iki problem var: modellər train step-lərini overfit edir və test step-ləri fərqli datadır.

**Slayd 11: Niyə overfitting (1:10)**
Beş səbəb görürük. Bir: çox feature, az pozitiv. 165 sütun, qraf sütunları ilə 606-ya qədər, amma cəmi 2,871
illicit train halı, və bir çox sütun təkrarlanır. İki: yüksək tutum. Forest-in dərinliyi məhdud deyil və train
F1 1.000-a çatır; GNN-lər train loss-u sıfıra yaxın endirir. Üç: pozitivlər cəmlənib: illicit train hallarının
yarısı 29 step-dən 6-sındandır. Dörd: recipe, görünüş və variantları 591 illicit validation halında seçirik, ona
görə validation optimistdir. Beş: validation step-ləri train-ə zamanca yaxındır və sürüşməni gizlədir. Əyrilər
bunu göstərir: validation loss train loss-dan 3–42 dəfə yüksək qalır. Dərinliyi məhdud forest fərqi azaldır, amma validation F1-i
yaxşılaşdırmır.

**Slayd 12: Kalibrasiya (0:50)**
Analitik skoru ehtimal kimi oxuya bilərmi? Birbaşa yox. Diaqonal üzərindəki model mükəmməl olardı. Logistic
regression, MLP və GraphSAGE çox yüksək illicit skorlar verir; bunun bir hissəsi dizayna görə class weight-lərdən
gəlir. Forest-in Brier score-u ən yaxşıdır, 0.034, və yaxşı sıralayır, amma orta skorları, 0.4–0.6 ətrafında,
real ehtimal deyil. Praktikada analitik sıralamadan istifadə etməli, və ya skorlar yeni etiketli data üzərində
yenidən kalibrasiya olunmalıdır. İndi Nazrin zamanla nə baş verdiyini göstərəcək.

---

## Nazrin (slayd 13–17, 3:50)

**Slayd 13: İki test dövrü (0:55)**
Test dəsti iki fərqli dövrdən ibarətdir. Burada eyni proqnozları, eyni validation threshold ilə, step 43-də
bölürük. Bağlanmadan əvvəl random forest güclüdür. Sonra hər model uğursuz olur. Hər modelin recall-u düşür;
modellərin öyrəndiyi nümunələr artıq görünmür. Bu rəqəmlər dondurulmuş modellərin yenidən
işlədilməsindəndir; GPU qraf modelləri bir az fərqlənir, ona görə həmin sətirlər işarələnib.
Local feature-li random forest-ə baxın: bağlanmadan əvvəl precision 0.89, recall 0.84, F1 0.87. Sonra precision
0.03, recall 0.02, F1 0.02: 169 illicit haldan təxminən 3-nü tapır. GCN heç birini tapmır.

**Slayd 14: Niyə step 43-dən sonra, və yenidən öyrətmə (1:00)**
Üç növ sürüşmə tapırıq. Feature drift: sadə klassifikator train tranzaksiyalarını step 43–49-dan ROC-AUC 0.990 ilə
ayırır, və bu hər sinif daxilində də doğrudur. Label shift: illicit payı 9.2 %-dən 2.5 %-ə düşür və cəmi 169
illicit hal var. Və sıralamanın özü işləmir: forest-in hər step-də ilk 20-si step 43-dən əvvəl tamamilə
illicit-dir, sonra isə 2.6 %, yəni təsadüfi səviyyə.
Rolling retraining kömək edir, amma həll etmir. Step t-ni qiymətləndirmək üçün t−6-ya qədər step-lərdə öyrədirik
və threshold-u t-dən əvvəlki beş step-də seçirik. All feature-li forest üçün bağlanmadan sonrakı F1 0.029-dan
0.186-ya qalxır.

**Slayd 15: Müzakirə (0:55)**
Bəs şəbəkə önəmlidirmi? Önəmli olduğuna sübut: shuffled edge-lər hər GNN parametrində zərər verir; iki hop chain
sütunları forest-ə üç seed-in hamısında kömək edir, shuffled kontrol isə etmir; və bu artım yalançı həyəcanların
üçdə birindən çoxunu aradan qaldırır. Az önəmli olduğuna sübut: heç bir GNN forest-i keçmir; seçilmiş edge-li GNN
edge-siz versiyanı altıdan yalnız ikisində keçir; forest artımları validation-da görünmür və yalnız bir feature
dəstində görünür; və step 43-dən sonra hər şey uğursuz olur. Cavabımız: qraf real məlumat daşıyır, amma onun
çoxu artıq tranzaksiya feature-lərinin içindədir. Əlavə dəyəri kiçikdir, chain sütunlarından təxminən 0.03 F1, və
zamanın təsirindən çox kiçikdir. Modelin nə qədər tez-tez yenidən öyrədilməsi onun GNN olub-olmamasından daha önəmlidir.

**Slayd 16: Harada istifadə oluna bilər, və məhdudiyyətlər (0:40)**
Qurumlar bundan nə götürə bilər? Bank və kripto birjaların compliance komandaları belə modeli analitiklər üçün
alert-ləri sıralamaq üçün istifadə edə bilər, ödənişləri avtomatik bloklamaq üçün yox: forest-in ən yüksək skorlu
100 test tranzaksiyasının hamısı illicit idi. Sadə qonşu sütunları yalançı həyəcanları 38 % azaldır. Mərkəzi Bank
və nəzarət orqanları üçün dərs drift-dir: bir dəfə yoxlanmış model bir bazar dəyişikliyindən sonra uğursuz oldu,
ona görə monitorinq və mütəmadi yenidən öyrətmə tələb olunmalıdır. Məhdudiyyətlər: anonim feature-li bir Bitcoin
datası, bağlanmadan sonra cəmi 169 illicit hal, üç seed və açıqladığımız bir erkən test qiymətləndirməsi. Bank
datası öz yoxlamasını tələb edir.

**Slayd 17: Nəticə (0:20)**
Yekun: random forest hər GNN-i keçir; qraf kiçik siqnal daşıyır və əsasən yalançı həyəcanları azaldır; zaman
sürüşməsi hər şeydən güclüdür. Bütün nəticələr 885 izlənən run-dan gəlir və hər seçim validation-da edilib.
Təşəkkür edirik, suallarınızı gözləyirik.

---

## Suallar və cavablar

Hər üzv istənilən suala cavab verə bilməlidir. Mötərizədə təklif olunan ilk cavabverən.
Qısa cavab verin: əvvəl fakt, sonra səbəb, sonra məhdudiyyət.

### Data və protokol

**S1. Niyə təsadüfi deyil, zamana görə bölmə? [Gunel]**
Bank keçmişdə öyrədir, gələcəyi qiymətləndirir. Təsadüfi bölmə eyni iki həftəlik step-dən tranzaksiyaları həm
train-ə, həm test-ə qoyardı; qonşular oxşar olduğu üçün nəticələr şişərdi. Weber və həmkarları da zaman
bölməsindən istifadə edir (train 1–34, test 35–49).

**S2. Niyə train 1–29, validation 30–34, test 35–49? [Gunel]**
35–49 standart Elliptic test aralığıdır, ədəbiyyatla müqayisə üçün. Early stopping və threshold üçün train-dən
sonra, test-dən əvvəl validation bloku lazım idi, ona görə train-in son 5 step-ini götürdük.

**S3. Etiketlərin 77 %-i naməlumdur. Onlarla nə etdiniz? [Gunel]**
Qrafda node və edge kimi qalırlar, GNN-lər onların üzərindən mesaj ötürə bilir, amma loss-ları yoxdur və heç vaxt
qiymətləndirilmirlər. Precision@k yalnız etiketli test node-larını sıralayır.

**S4. Balanssızlığı necə həll etdiniz? Oversampling və ya SMOTE sınadınızmı? [Gunel]**
Neyron modellər üçün class-weighted loss (illicit 4.594, licit 0.561), LR və RF üçün `class_weight="balanced"`.
SMOTE sınamadıq: süni node-ların edge-i olmur, qraf modelinə uyğun deyil, weighting isə loss-a eyni təsiri verir.
Həmçinin threshold-u 0.5 əvəzinə validation-da seçirik.

**S5. Threshold-u validation-da seçmək tənzimləmə deyilmi? [Gunel]**
Bəli, tənzimləmədir və harasa edilməlidir. Biz validation-da edirik, hər modelə eyni qaydanı tətbiq edirik və
testdə dəyişmədən istifadə edirik. Test-də seçmək sızma (leakage) olardı.

**S6. Modelləri seçməzdən əvvəl test-ə heç baxmısınızmı? [Nazrin]**
Bəli, bir dəfə, və bunu açıqlayırıq. 13 dekabrda serverdə job 135 default parametrlərlə testi qiymətləndirdi; bu
tədqiqat hələ dizayn olunmamışdı. Sonra tədqiqat bütün recipe, edge görünüşü və feature variantlarını validation-da
seçdi və final test fazasından (dab6080) əvvəl Git commit-də (29f92ad) dondurdu. Erkən baxışın heç nəyə təsir
etmədiyini sübut edə bilmərik, ona görə hesabatda yazmışıq.

**S7. Neçə run, hansı avadanlıqda? [Gunel]**
885 run: recipe 120, edge 114, feature 144, final 282, rolling 225. Bir RTX 4060 noutbuk GPU-da 3.34 GPU-saat. Hər
run qovluğunda config.json, metrics.json və per_timestep.csv var.

### Feature-lər

**S8. Niyə 94 deyil, 93 local feature? [Kheyransa]**
94-cü sütun time step-dir. Test step-ləri (35–49) train-də heç vaxt görünmür, ona görə time step ümumiləşə bilməz;
modelə yalnız step-ləri əzbərləməyə imkan verərdi.

**S9. Niyə aggregate feature-ləri atdınız? [Kheyransa]**
Atmamışıq. Hər model iki dəfə işləyir: local (93) və all (165). Məqsəd GNN-in yalnız 72 aggregate-in artıq verdiyini
yenidən öyrəndiyinə görə kömək edib-etmədiyini yoxlamaqdır. Forest üçün local və all eynidir (0.762 və 0.759).

**S10. "Chain" nədir, neçə hop? [Kheyransa]**
Hər tranzaksiya üçün ödəyənlərinin, alanlarının, ödəyənlərin ödəyənlərinin və alanların alanlarının 93 local
feature-inin ortasını alırıq. 4 × 93 = 372 sütun, hər istiqamətdə iki hop.

**S11. Hybrid üçün GNN embedding-də sızmanın qarşısını necə alırsınız? [Kheyransa]**
Train node-ları out-of-fold embedding alır: train step-ləri 5 ardıcıl bloka bölünür və hər blok digər dördündə
öyrədilmiş GNN ilə embed olunur. Validation və test node-ları bütün train step-lərində öyrədilmiş GNN ilə embed
olunur. Sonra forest [feature-lər ; embedding] üzərində öyrədilir.

**S12. Bu qədər feature problem yarada bilərmi? [Zhala]**
Bəli. 606 sütun və 2,871 illicit train halı ilə model səs-küyü öyrənə bilər. Çox sütun təkrarlanır: aggregate-lər
local-ları, chain sütunları qonşuları xülasə edir. Logistic regression-da bu birbaşa görünür: chain sütunları
validation F1-i 0.701-dən 0.811-ə qaldırır, amma test F1-i 0.387-dən 0.292-yə endirir. Forest daha davamlıdır,
çünki hər ağac feature-lərdən seçmə edir.

### Modellər

**S13. Niyə bu modellər? Niyə EvolveGCN kimi zaman GNN-i yox? [Kheyransa]**
LR minimum, RF ən güclü məlum baseline, MLP GNN-lər üçün dəqiq qrafsız kontrol, GCN, GraphSAGE və GAT qonşuları
birləşdirməyin üç standart yoludur. Zaman GNN-ləri gələcək işdir. Elliptic-də heç bir edge step-lər arasında
keçmir, ona görə zaman GNN-i burada zaman üzrə edge-lərdən istifadə edə bilməz, yalnız çəkilərini dəyişə bilər.

**S14. Zamanla dəyişən data üçün statik modellər niyə məntiqlidir? [Nazrin]**
Bir step daxilində qraf statikdir, praktikada isə model vaxtaşırı yenidən öyrədilir. Statik modelləri əsas kimi
istifadə edib zaman təsirini birbaşa yoxlayırıq: step 43 analizi və rolling retraining.

**S15. Niyə GNN-də yalnız iki qat? [Kheyransa]**
İki qat iki hop deməkdir; chain sütunlarına uyğundur və bu modellər üçün adi dərinlikdir. Dərin GNN-lər
over-smoothing edir. Daha çox qat sınamadıq; bu məhdudiyyətdir.

**S16. Random forest-in dərinliyi niyə məhdud deyil? Overfitting deyilmi? [Zhala]**
Train-i mükəmməl öyrənir (F1 1.000). Dərinlik məhdudiyyətini validation-da yoxladıq: dərinlik 12, leaf 5
train–validation fərqini 0.028-dən 0.016-ya azaldır, amma validation F1 eyni qalır (0.970–0.973 və 0.971). Yəni
seçim etdiyimiz skoru yaxşılaşdırmadı, və Weber-in istifadə etdiyi standart parametri saxladıq.

**S17. Bütün modellərin hiperparametrlərini ədalətli tənzimlədinizmi? [Kheyransa]**
Neyron modellər: hər biri üçün 5 recipe (learning rate, weight decay, uzun öyrətmə), validation PR-AUC ilə seçilib.
RF və LR: standart parametrlər, üstəgəl regularizasiya yoxlaması. GNN-lər RF-dən çox tənzimləndi və yenə uduzur,
deməli nəticə GNN-lərin az tənzimlənməsindən deyil.

### Nəticələr

**S18. Fərqlər statistik olaraq əhəmiyyətlidirmi? [Zhala]**
Üç seed ilə əhəmiyyət testi iddia etmirik. Orta, standart kənarlaşma və hər seed-i göstəririk. RF ilə GNN arasındakı
fərq (0.762 və 0.610) seed yayılmasından dəfələrlə böyükdür. +0.03 RF artımları təxminən iki standart kənarlaşmadır
və yalnız bir feature dəstində görünür, ona görə kiçik və qeyri-müəyyən deyirik. Embedding artımı eyni seed-li
yenidən işlətmədə də qalmadı.

**S19. "RF" ilə "RF + GNN embedding" müqayisəsi ədalətlidirmi? [Zhala]**
Qurulma baxımından bəli: eyni forest, parametrlər, seed-lər və threshold qaydası; yalnız sütunlar fərqlidir. Eyni
sütun sayı ilə kontrollar da var: edge-siz şəbəkənin embedding-i (0.771) və shuffled qrafdan chain sütunları
(0.758). Məhdudiyyətlər: artım validation-da görünmür, yalnız bir feature dəstində görünür, və embedding artımının
yarısına edge lazım deyil. Həmçinin RF + embedding-i eyni seed-lərlə yenidən işlədəndə 0.787 əvəzinə 0.764 alındı,
çünki embedding GNN-i GPU-da bit səviyyəsində təkrarlanmır. Ona görə yalnız dəqiq olan chain artımını müdafiə edirik.

**S20. GraphSAGE train-də 0.996, validation-da 0.894. Bu overfitting-dirmi? [Zhala]**
Qismən bəli. Train loss sıfıra yaxınlaşır, validation loss isə 3–42 dəfə yüksək qalır. Amma validation F1 yüksək
qalır və böyük düşüş validation-dan test-ədir (0.568-ə), bu da yalnız əzbərləmə deyil, sürüşmədir.

**S21. Niyə MLP local P@100 = 0? [Zhala]**
Üç seed-in hamısında MLP-nin (local feature-lər) ən yüksək 100 skoru licit-dir. Model bəzi licit tranzaksiyaları
bütün illicit-lərdən yuxarı sıralayır. F1 (0.540) validation threshold-unda hesablanır və daha böyük proqnoz
dəstinə baxır, ona görə F1 və P@100 fərqli ola bilər.

**S22. Niyə GCN local feature-lər və real istiqamətsiz edge-lərlə zəifdir (0.359)? [Kheyransa]**
GCN qonşuları sabit normallaşdırılmış çəkilərlə ortalayır, node-un öz feature-ləri qonşular tərəfindən
seyrəldilir. GraphSAGE node-un öz feature-lərini ayrıca saxlayır, GAT isə çəkiləri öyrənir. GCN həm də öyrənmə
əyrilərində ən qeyri-stabil model idi.

**S23. Nəticələriniz Weber-in 0.796-sından aşağıdır. Niyə? [Nazrin]**
Weber step 1–34-də öyrədir; biz 1–29-da öyrədirik və 30–34-ü validation və threshold üçün saxlayırıq. Həmçinin
0.5 əvəzinə validation-da seçilmiş threshold istifadə edirik və üç seed-in ortasını veririk. Bizim RF nəticələri
(0.76–0.79) eyni aralıqdadır.

### Sürüşmə

**S24. Step 43-də nə oldu? [Nazrin]**
Böyük bir dark market bağlandı (Weber və həmkarları qeyd edir). Bundan sonra illicit tranzaksiyalar fərqli görünür.
Step 43-dən sonra hər model uğursuz olur, Weber-də də.

**S25. Bunun drift olduğunu, sadəcə az hal olmadığını haradan bilirsiniz? [Nazrin]**
İkisi də. Az hal: step 43–49-da cəmi 169 illicit. Drift: klassifikator train tranzaksiyalarını bu step-lərdən ROC-AUC
0.990 ilə ayırır, illicit-ə qarşı illicit 0.996 verir, yəni illicit hallar özü dəyişib. RF sıralaması da təsadüfi
səviyyəyə düşür (P@20 0.026, təsadüfi 0.025).

**S26. Rolling retraining gələcək etiketləri sızdırırmı? [Nazrin]**
Xeyr. Step t üçün 1-dən t−6-ya qədər öyrədirik, threshold-u t−5…t−1-də seçirik və t-ni bir dəfə qiymətləndiririk.
Heç bir step öz etiketləri ilə öyrədilmir, early stop edilmir və ya threshold seçilmir. Etiketlərin beş step gec
gəldiyini fərz edir; bunu məhdudiyyət kimi yazırıq.

**S27. Niyə rolling nəticələri ayrı cədvəldədir? [Nazrin]**
Rolling fərqli protokoldur (sonrakı step-lər üçün daha çox train datası), statik nəticə ilə qarışdırmaq ədalətsiz
müqayisə olardı.

### Praktika

**S28. Bunu istifadəyə verərdinizmi? [Nazrin]**
Avtomatik bloklama kimi yox. Triage kimi kömək edə bilər: forest-in ən yüksək skorlu 100 test tranzaksiyası hamısı
illicit idi. Amma drift monitorinqi və mütəmadi yenidən öyrətmə lazımdır; step 43-dən sonra eyni model faydasız oldu.

**S29. Niyə accuracy yox? [Gunel]**
Etiketli test tranzaksiyalarının təxminən 93 %-i licit-dir, hər şeyə "licit" deyən model 93 % accuracy alır və heç
nə tutmur. Illicit F1, precision, recall, PR-AUC və P@k nadir sinfə fokuslanır.

**S36. Bank və ya Mərkəzi Bank bunu sabah istifadə edə bilərmi? [Nazrin]**
Birbaşa yox. Anonim feature-li Bitcoin datasında yoxladıq. Ötürülən metod və dərslərdir: bloklamaq əvəzinə
alert-ləri analitik üçün sıralamaq, sadə qonşu feature-ləri əlavə etmək, sonrakı dövrlərdə yoxlamaq, drift-i izləmək
və yenidən öyrətmək. Bank bu yoxlamanı öz tranzaksiya datasında təkrarlamalıdır.

**S37. "Ən böyük qrup 183" nə deməkdir? [Gunel]**
Step 29-da 4,275 tranzaksiya var: 329 illicit, 845 licit, 3,101 unknown, və aralarında 4,541 ödəniş. Bu
ödənişlərdən 224-ü bir illicit tranzaksiyadan digərinə gedir. Yalnız bu ödənişləri izləsəniz, bir-birinə çata
bildiyiniz illicit tranzaksiyalar bir qrup təşkil edir. 24 qrup var; ən böyüyündə 183 üzv var, və 81 illicit
tranzaksiyanın heç bir illicit tərəf-müqabili yoxdur. Qarışdırandan sonra (eyni tranzaksiyalar, hər birinin eyni
sayda ödənişi, təsadüfi tərəf-müqabillər) belə ödənişlərdən cəmi 18-i qalır, ən böyük qrupda 3 üzv olur, və 294
illicit tranzaksiyanın illicit tərəf-müqabili olmur. Xam edge siyahısından `scripts/slide_figures.py` ilə
hesablanır; eyni şəkil `notebooks/01_eda.ipynb`-də də var.

**S38. 183-lük zəncirin içində licit və ya unknown tranzaksiya varmı? 16 və 3 nədir? [Gunel]**
Xeyr. Zəncir yalnız hər iki tərəfi illicit olan ödənişlərdən qurulur: 183-ün hər biri tam bir əvvəlki üzvdən alır
və tam bir sonrakı üzvə ödəyir (182 ödəniş, budaq yoxdur). Mavi və boz nöqtələr zəncirin həmçinin ödədiyi licit və
ya unknown tranzaksiyalardır; onlar kənarda qalır. Qarışdırandan sonra sağdakı şəkildə 16 illicit-illicit ödəniş
var: 8-i 183-ün ikisi arasında, 8-i isə 183-dən biri ilə step-in başqa bir illicit tranzaksiyası arasında. Bütün step-də 18-dir: qalan 2-si zəncirdən kənar iki illicit arasındadır, ona görə çəkilməyib. Ən uzun
parça 3 tranzaksiyadır, bütün step üçün olduğu kimi.

**S39. Niyə step 29? Bu step 1-29-un cəmidirmi? [Gunel]**
Xeyr, bu bir time step-dir. Onu seçdik, çünki sonuncu train step-idir (validation və ya test datası yoxdur) və
train step-ləri arasında ən çox illicit tranzaksiya ondadır (329; növbəti step 13-dür, 291 ilə). Bu ən güclü
nümunədir, tipik deyil: növbəti ən böyük qruplar 51 (step 24) və 23-dür (step 20). Ona görə slayd bütün train
step-lərinin cəmini də verir: real 634 illicit-illicit ödəniş, qarışdırılmış 102. 29 step-in 21-ində real daha
çoxdur; 7 step-də belə ödəniş heç yoxdur, bir step-də (25) qarışdırılmış bir dənə çoxdur (13-ə qarşı 12).

**S40. Step 28-dəki tranzaksiya step 29-dakına ödəyə bilər. Bu edge-i atırsınızmı? [Kheyransa]**
Xeyr, o datada yoxdur. Elliptic-də iki time step arasında heç bir edge yoxdur: yoxladıq, 234,355-dən 0. Hər time
step bir neçə saat ərzində görünən tranzaksiyaların ayrıca şəklidir, təxminən iki həftədən bir götürülüb. Bu
temporal split-i təmiz saxlayır (test step-lərindən qraf vasitəsilə train-ə məlumat axmır), amma qraf yalnız qısa
məsafəli pul axınlarını göstərir. Uzaq əlaqələri olan tam blockchain qrafı qrafa bizim tapdığımızdan daha çox dəyər
verə bilərdi; bunu məhdudiyyət kimi qeyd edirik.

**S30. Növbəti bir addım nə olardı? [Nazrin]**
Yenidən öyrətməni işə salan drift monitoru, yeni etiketli data üzərində yenidən kalibrasiya ilə, çünki zaman
sürüşməsi hər hansı model seçiminin verdiyindən çox daha çox itki verdi.

**S35. Eyni seed ilə yenidən işlətmə niyə fərqli nəticə verdi? [Kheyransa]**
GPU-da qraf qatları çoxlu ədədi paralel toplayır və toplama sırası hər dəfə dəyişir. Kəsr ədədlərin toplanması dəqiq
assosiativ deyil, ona görə kiçik fərqlər yaranır və öyrənmə zamanı böyüyür. Seed-lər bizim seçdiyimiz təsadüfiliyi
(ilkin çəkilər, dropout) idarə edir, bunu yox. Forest, LR və MLP dəqiq təkrarlandı.

### Tələ suallar

**S31. "Deməli GNN-lər faydasızdır?"**
Xeyr. Bu datada, bu feature-lərlə random forest-i keçmirlər. Shuffled edge nəticəsi qrafda siqnal olduğunu
göstərir. Zəngin əl ilə hazırlanmış feature-ləri olmayan datada və ya etiketlərdən istifadə edən feature-lərlə
fərqli ola bilər.

**S32. "Testdə ən yaxşı işləyən variantı seçmisiniz."**
Xeyr. Bütün variantlar göstərilir, pis nəticə verənlər də (all feature-lərdə chain: 0.749). Validation seçimi test
qiymətləndirməsindən əvvəl edilib və 29f92ad commit-dədir. RF artımlarının validation-da görünmədiyini açıq deyirik.

**S33. "Step 43-dən sonra threshold-unuz səhvdir, F1 ədalətsizdir."**
Ona görə threshold tələb etməyən PR-AUC və P@k da veririk. Onlar da çökür (RF P@20 step üzrə 1.000-dan 0.026-ya).

**S34. "Dövr cədvəli üçün yenidən işlədilmiş rəqəmlərə niyə inanaq?"**
Forest (chain sütunları ilə və ya onlarsız), logistic regression və MLP saxlanmış test F1-i dəqiq təkrarlayır. GPU
qraf modelləri fərqlənir, çünki cəmləmələri bit səviyyəsində təkrarlanmır: bir GAT seed-i üçün 0.065 F1-ə qədər,
RF + embedding ortası isə 0.787-dən 0.764-ə dəyişdi. Slayd bunu deyir. Skript `scripts/period_breakdown.py`-dir və
bu rəqəmlərlə heç nə seçilməyib.
