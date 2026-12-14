# Tüm Vücut Kontrolü (WBC): Adım Adım Türetme

Bu not `main_wbc.py`, `controllers/wbc.py` ve `controllers/qp_solver.py`
dosyalarındaki yöntemi anlatır. Her bölüm önce formülü adım adım türetir,
ardından GO2B robotunun gerçek sayılarıyla küçük bir sayısal örnek verir.

Robotun bu notta kullanılan sayıları (hepsi `main_wbc.py` çıktısından):

| Büyüklük | Değer |
|---|---|
| Kütle m | 2.987 kg |
| Ağırlık mg | 2.987 × 9.81 = 29.3 N |
| Gövde kütle merkezi (CoM) yüksekliği z_c | 0.1906 m |
| LIPM doğal frekansı ω = √(g / z_c) | √(9.81 / 0.1906) = 7.17 rad/s |
| Eklem sayısı | 12 (bacak başına 6) |
| Motor tork sınırları | ±8 … ±15 Nm (`robot_walk.xml` içindeki forcerange) |
| Taban ayak ölçüsü (bilek eklemine göre) | ileri −30 … +78 mm, yana ±46 mm |

---

## 1. Neden tüm vücut kontrolü?

`main.py` yürüyüşü şöyle çalışır: ZMP önizleme denetleyicisi bir CoM yolu
üretir, analitik ters kinematik (IK) bu yolu 12 eklem açısına çevirir ve
MuJoCo içindeki konum motorları bu açıları izler. Bu yapı sağlamdır ama iki
varsayım içerir:

1. Planlayıcı CoM'u **kalça noktası** gibi düşünür. Gerçek CoM, bacakların
   kütlesi yüzünden kalçadan farklı yerdedir.
2. Motorlar **açı** izler. Hangi torkun gerektiğini ve ayakların zemine hangi
   kuvveti uyguladığını kimse hesaplamaz.

Tüm vücut kontrolü (whole-body control, WBC) bu iki varsayımı kaldırır.
Her milisaniyede robotun tam dinamik modelini kullanarak şu soruyu çözer:

> "Gerçek CoM planlanan yolu izlesin, salınan ayak hedefine gitsin, gövde dik
> kalsın. Bunu fiziksel olarak mümkün kılan eklem ivmeleri, zemin kuvvetleri
> ve motor torkları nedir?"

Cevap bir **karesel program (QP)** ile bulunur ve motorlara doğrudan tork
olarak gönderilir.

---

## 2. Hareket denklemi

### 2.1 Serbest gövdeli (floating-base) robot

Bir bacaklı robotun gövdesi zemine vidalı değildir. Bu yüzden genelleştirilmiş
hız vektörü iki parçadan oluşur:

```
v = [ v_taban (6) ; q̇_eklem (12) ]      → toplam 18 serbestlik derecesi
```

İlk 6 bileşen gövdenin doğrusal ve açısal hızıdır. Bu 6 bileşeni hiçbir motor
doğrudan itemez; onları yalnızca zemin kuvvetleri değiştirebilir.

Lagrange mekaniğinden gelen hareket denklemi:

```
M(q) v̇ + h(q, v) = Sᵀ τ + J_cᵀ f
```

- `M` (18×18): kütle matrisi
- `h` (18): Coriolis, merkezkaç ve yerçekimi terimleri (MuJoCo'da `qfrc_bias`)
- `S = [0₁₂ₓ₆  I₁₂]`: torkun yalnızca eklemlere etki ettiğini söyleyen seçim matrisi
- `τ` (12): motor torkları
- `J_c`: temas noktalarının Jacobian'ı, `f`: temas kuvvetleri

### 2.2 Denklemi ikiye bölmek

Satırları "taban" (ilk 6, alt simge u = unactuated) ve "eklem" (son 12, alt
simge a = actuated) olarak ayıralım. `Sᵀτ` ilk 6 satırda sıfır olduğu için:

```
(1)  M_u v̇ + h_u = J_{c,u}ᵀ f                (tork yok!)
(2)  M_a v̇ + h_a = τ + J_{c,a}ᵀ f
```

(1) numaralı denklem **Newton–Euler** denklemidir: gövdenin hareketi yalnızca
zemin kuvvetleriyle değişebilir. (2) numaralı denklem ise torku verir:

```
τ = M_a v̇ + h_a − J_{c,a}ᵀ f
```

**Fikir:** QP'de bilinmeyen olarak τ'yu değil, `v̇` ve `f`'yi alırız. (1)
kısıt olur, τ ise çözümden sonra (2) ile hesaplanır. Böylece karar vektörü
küçülür ve τ'nun sınırları da `v̇` ve `f` cinsinden doğrusal kısıt olarak
yazılabilir.

### 2.3 Sayısal örnek: ayakta duran robot

Robot iki ayağı üzerinde hareketsiz duruyor: `v̇ = 0`. (1) numaralı denklemin
dikey satırı yalnızca yerçekimini içerir:

```
h_u,z = m g = 29.3 N
```

Her ayakta 4 köşe var, toplam 8 köşe. Ağırlık eşit paylaşılırsa:

```
f_z (her köşe) = 29.3 / 8 = 3.66 N
```

Kodda bu "eşit dağılım" tercihi `w_force_reg` ağırlığıyla küçük bir ceza
olarak eklenir (bkz. `compute`, adım 5).

---

## 3. Karar vektörü

```
x = [ v̇ (18) ; f_köşe (her basan ayak için 4 köşe × 3 bileşen) ]
```

| Durum | Boyut |
|---|---|
| Tek ayak yerde | 18 + 12 = 30 |
| İki ayak yerde | 18 + 24 = 42 |

Ayak tabanı 4 köşe noktasıyla modellenir. Her köşenin kuvveti yalnızca itebilir
(`f_z ≥ 0`). Kuvvetin ayak tabanındaki ağırlıklı ortalaması **basınç
merkezini (CoP / ZMP)** verir:

```
p = Σ f_z,k · r_k / Σ f_z,k
```

Böylece "ZMP ayak tabanının içinde kalmalı" koşulu, ayrı bir kısıt yazmadan
kendiliğinden sağlanır: pozitif ağırlıklarla alınan ortalama her zaman köşelerin
dışbükey zarfının içindedir.

---

## 4. Görevler ve QP maliyeti

### 4.1 Bir görev nedir?

Her görev, robotun bir noktasının istenen ivmesidir. Örneğin CoM:

```
c̈ = J_c v̇ + J̇_c v         (CoM ivmesi, hızın türevinden)
```

İstenen ivme `a*` bir geri besleme yasasıyla bulunur (PD veya DCM, bkz.
Bölüm 6). Görev hatası:

```
e = J v̇ − (a* − J̇ v) = J v̇ − b
```

Bu hatanın karesini küçültmek istiyoruz:

```
min  ‖J v̇ − b‖²_W         (W = köşegen ağırlık matrisi)
```

### 4.2 Kareyi açıp QP biçimine getirmek

```
‖J v̇ − b‖²_W = v̇ᵀ (Jᵀ W J) v̇ − 2 bᵀ W J v̇ + bᵀ W b
```

Son terim sabittir, atılır. QP'nin standart biçimi:

```
min  ½ xᵀ P x + qᵀ x
```

İki ifadeyi karşılaştırırsak:

```
P += 2 Jᵀ W J
q += −2 Jᵀ W b
```

Kodda `add_task` fonksiyonu tam olarak bunu yapar.

### 4.3 Kullanılan görevler

| Görev | Ne ister? | Ağırlık (`WBCConfig`) |
|---|---|---|
| CoM | Gerçek CoM, plan yolunu izlesin | `w_com = 100` |
| Gövde yönelimi | Gövde dik kalsın | `w_torso = 30` |
| Salınan ayak (konum) | Ayak, planlanan yoldan hedefe gitsin | `w_foot = 100` |
| Salınan ayak (yönelim) | Ayak tabanı yere paralel kalsın | `w_foot_rot = 30` |
| Duruş (posture) | Eklemler IK'nin verdiği açılara yakın kalsın | `w_posture = 0.01` |
| Düzenleme | Problem kesin dışbükey olsun | `w_qdd_reg = 1e-4`, `w_force_reg = 1e-3` |

### 4.4 Sayısal örnek: ağırlıkların ölçeği neden önemli?

Duruş görevinin ağırlığı ilk denemede 1.0 idi ve robot 2.5 saniyede düştü.
Sebebi birimlerin ölçeğidir:

- Örneğin CoM hatası 5 mm olsun: `com_kp = 100` ile istenen ivme
  `100 × 0.005 = 0.5 m/s²`. Karesi × ağırlık: `100 × 0.5² = 25`.
- Eklem açısı hatası da 0.1 rad olsun: `posture_kp = 50` ile
  `50 × 0.1 = 5 rad/s²`, 12 eklem için karesi × ağırlık:
  `1.0 × 12 × 5² = 300`.

Duruş görevi CoM görevinden 12 kat ağır basıyordu, yani robot "dengede
durmak" yerine "IK açılarına benzemeyi" seçiyordu. `w_posture = 0.01` ile bu
terim 3'e iner ve CoM görevi baskın hale gelir.

---

## 5. Kısıtlar

Kısıtlar `alt ≤ A x ≤ üst` biçimindedir. Eşitlikler için alt = üst.

### 5.1 Dinamik (Newton–Euler), 6 satır

Bölüm 2.2'deki (1) numaralı denklem:

```
M_u v̇ − J_{c,u}ᵀ f = −h_u
```

### 5.2 Basan ayak kaymaz, basan ayak başına 6 satır

Yerdeki ayağın doğrusal ve açısal ivmesi sıfır olmalıdır:

```
J_ayak v̇ + J̇_ayak v = 0
```

Sayısal hatalar yüzünden ayakta küçük bir hız birikebilir. Bunu söndürmek için
sağ tarafa bir sönüm terimi eklenir:

```
J_ayak v̇ = −J̇_ayak v − K_d · v_ayak        (K_d = contact_kd = 20)
```

### 5.3 Sürtünme piramidi, köşe başına 5 satır

Coulomb sürtünmesi `‖f_t‖ ≤ μ f_z` bir konidir. Koni doğrusal olmadığı için
4 düzlemle içten yaklaşık olarak yazılır:

```
 f_x − μ f_z ≤ 0
−f_x − μ f_z ≤ 0
 f_y − μ f_z ≤ 0
−f_y − μ f_z ≤ 0
 0 ≤ f_z ≤ f_z,maks
```

**Sayısal örnek:** μ = 0.7, köşede `f_z = 3.66 N` ise yatay kuvvet her eksende
en çok `0.7 × 3.66 = 2.56 N` olabilir. Tek ayakta duran robot için 4 köşenin
toplamı `0.7 × 29.3 = 20.5 N` yatay kuvvet eder; bu da CoM'a en çok
`20.5 / 2.987 = 6.9 m/s²` yatay ivme verebilir.

### 5.4 Tork sınırları, 12 satır

Bölüm 2.2'deki (2) numaralı denklem `v̇` ve `f`'ye göre doğrusaldır:

```
τ_min ≤ M_a v̇ + h_a − J_{c,a}ᵀ f ≤ τ_maks
→   τ_min − h_a ≤ [ M_a   −J_{c,a}ᵀ ] x ≤ τ_maks − h_a
```

Kod, motor sınırının %95'ini kullanır (`torque_margin = 0.95`). Kalan %5,
QP'nin tam yakınsamadığı adımlarda güvenlik payıdır.

---

## 6. CoM için DCM geri beslemesi

### 6.1 Basit PD neden yetmez?

En basit CoM yasası bir PD denetleyicidir:

```
a* = c̈_ref + K_p (c_ref − c) + K_d (ċ_ref − ċ)
```

Sorun şudur: bu yasa, ayakların fiziksel olarak üretemeyeceği bir ivme
isteyebilir. Bir ayak yalnızca itebildiği için ZMP ayak tabanının dışına
çıkamaz. Böyle bir istekte QP görevleri çiğnemek zorunda kalır ve sonuç
öngörülemez olur.

### 6.2 LIPM ve DCM

Sabit yükseklikteki ters sarkaç (LIPM) için:

```
c̈ = ω² (c − p)              (c: CoM, p: ZMP)
```

Diverjan hareket bileşeni (DCM, "capture point"):

```
ξ = c + ċ / ω
```

Türevini alıp LIPM'i yerine koyalım:

```
ξ̇ = ċ + c̈ / ω = ċ + ω (c − p) = ω (c + ċ/ω − p) = ω (ξ − p)
```

Yani DCM, ZMP'den **uzaklaşır**. ZMP'yi ayarlayarak DCM'i yönlendiririz.

### 6.3 İstenen ZMP'nin türetilmesi

DCM hatasının `e = ξ − ξ_ref` üstel olarak sönmesini istiyoruz:

```
ė = −k e
```

Plan da aynı denkleme uyar: `ξ̇_ref = ω (ξ_ref − p_ref)`. Çıkarırsak:

```
ω (ξ − p*) − ω (ξ_ref − p_ref) = −k (ξ − ξ_ref)
```

p*'yi yalnız bırakalım:

```
ω p* = ω p_ref + ω (ξ − ξ_ref) + k (ξ − ξ_ref)
p*   = p_ref + (1 + k/ω) (ξ − ξ_ref)
```

Plandaki ZMP, planlanan CoM'un kendisinden bulunur:
`p_ref = c_ref − c̈_ref / ω²`.

Yavaş kaymayı gidermek için CoM hatasına da küçük bir terim eklenir:

```
p* += (k_c / ω²) (c − c_ref)          (k_c = dcm_com_kp = 4)
```

Son adım: **p*'yi destek çokgenine sıkıştırmak.** Basan ayakların köşelerinin
dışbükey zarfı alınır, her kenar `zmp_margin = 8 mm` içeri kaydırılır ve p*
dışarıdaysa en yakın kenara izdüşürülür (`convex_hull_2d`, `shrink_polygon`,
`clamp_to_polygon`). CoM görevine giden ivme:

```
a*_xy = ω² (c − p*)
```

Bu ivme, sıkıştırma sayesinde her zaman ayakların üretebileceği bir ivmedir.
Dikey eksende ise sabit yükseklik için sıradan bir PD kullanılır.

### 6.4 Sayısal örnek

ω = 7.17 rad/s, k = 10 (`dcm_k`). Robot yana itilmiş olsun:

- DCM hatası `ξ − ξ_ref = 10 mm`
- CoM hatası `c − c_ref = 5 mm`
- CoM, plandaki ZMP'nin 20 mm yanında: `c − p_ref = 20 mm`

```
1 + k/ω   = 1 + 10 / 7.17       = 2.39
p* − p_ref = 2.39 × 10 + (4 / 51.4) × 5
           = 23.9 + 0.39         = 24.3 mm
c − p*    = 20 − 24.3            = −4.3 mm
a*        = 51.4 × (−0.0043)     = −0.22 m/s²
```

Denetleyici ZMP'yi itme yönüne, CoM'un da ötesine kaydırır. Böylece CoM
geri döner (ivme negatif). Ayak tabanı yana ±46 mm olduğundan, kenar payı
düşüldükten sonra ZMP ayak merkezinden en çok 38 mm uzaklaşabilir. Bu örnekte
24.3 mm sınırın içinde kalır, sıkıştırma gerekmez.

---

## 7. QP çözücüsü (ADMM)

`controllers/qp_solver.py`, OSQP ile aynı bölme yöntemini kullanan küçük bir
ADMM çözücüsüdür. `z = A x` yardımcı değişkeni eklenir ve her yinelemede üç
ucuz adım yapılır:

1. **x adımı:** `(P + σI + Aᵀ diag(ρ) A) x̃ = σ x − q + Aᵀ(ρ z − y)` doğrusal
   sistemi çözülür. Matris sabit olduğu için Cholesky ile bir kez çarpanlarına
   ayrılır; her yineleme yalnızca iki üçgen çözümdür. Ardından aşırı gevşetme
   uygulanır: `x ← α x̃ + (1 − α) x` (α = 1.6), `z_g = α A x̃ + (1 − α) z`.
2. **z adımı:** `z ← clip(z_g + y/ρ, alt, üst)`, yani kutuya izdüşüm.
3. **y adımı:** Lagrange çarpanları güncellenir: `y ← y + ρ (z_g − z)`.

Eşitlik satırları için ρ, 1000 kat büyük alınır (`rho_eq_scale`). Böylece
eşitlikler daha sıkı tutulur. ρ, birincil ve ikincil artıkları dengeleyecek
şekilde zaman zaman güncellenir (OSQP kuralı).

**Sıcak başlatma:** 1 kHz döngüde ardışık problemler neredeyse aynıdır. Önceki
çözüm başlangıç noktası olarak kullanılır. Bu yüzden normal yürüyüşte çözüm
15–50 yinelemede, yaklaşık 1–2 ms'de bulunur. Basan ayak sayısı değiştiğinde
karar vektörünün boyutu da değiştiği için sıcak başlatma sıfırlanır.

**Doğrulama:** `tests/test_qp_solver.py`, rastgele QP'lerde sonucu SciPy'nin
SLSQP çözümüyle karşılaştırır.

---

## 8. Kontrol döngüsü (1 kHz)

```
her 1 ms:
  mj_step1          → konum ve hızdan M, h, Jacobian'lar hesaplanır
  (her 10 ms) ZMP önizleme + adım planlayıcı
  referansları 1 kHz'e ara değerle
  durum: M, h, CoM Jacobian'ı, ayak ve köşe Jacobian'ları
  QP'yi kur ve çöz → v̇, f
  τ = M_a v̇ + h_a − J_{c,a}ᵀ f,   sınırlara kırp
  τ'yu motorlara yaz
  mj_step2          → τ ile bir adım ilerle
```

`mj_step1` ile `mj_step2` arasına girmenin sebebi, denetleyicinin tam o anki
durumun dinamiğini görmesidir. Tek bir `mj_step` kullanılsaydı tork bir adım
gecikmeli uygulanırdı.

Ek ayrıntılar:

- **Tork modu:** `robot_walk.xml` konum motorlarıyla gelir. `set_torque_mode()`
  bunları çalışma anında doğrudan tork motoruna çevirir (kazanç 1, bias yok,
  kontrol aralığı = motorun tork aralığı).
- **Salınım yüksekliği:** `z = h/2 · (1 − cos 2πs)`. Bu eğri hem kalkışta hem
  inişte sıfır dikey hızla başlar ve biter, ayak yere vurmaz.
- **Temas mantığı:** Planda yere dönen bir ayak, dokunma sensörü ağırlığın
  %15'ini görene kadar temas sayılmaz. O zamana kadar hedefi 3 mm aşağıda
  tutulur ve ayak inmeye devam eder.
- **Duruş referansı:** Kalça, plandaki CoM'a göre ayakta durma pozundaki
  yerine konur ve IK ile 12 eklem açısı bulunur.

---

## 9. Sonuçlar

Hepsi `python main_wbc.py --headless` ile, MuJoCo 4.1.0'da, 1 kHz kontrolle ve
Bölüm 10'daki çift destekli planlayıcıyla:

| Senaryo | Sonuç | Gerçek CoM izleme hatası (RMS / maks) | En yüksek tork kullanımı |
|---|---|---|---|
| Ayakta durma, 6 s (`--stand`) | Ayakta kaldı | 0.9 / 1.8 mm | %6 |
| 20 adım × 4 cm, 0.45 s/adım | 0.80 m yürüdü (plan 0.80 m) | 3.0 / 4.7 mm | %35 |
| 20 adım × 6 cm (`--step-len 0.06`) | 1.20 m yürüdü (plan 1.20 m) | 3.3 / 5.1 mm | %35 |
| `--route turn` (90° sola) | Yön hatası 0.0°, bitiş noktası 5 mm içinde | 2.8 / 4.7 mm | %35 |
| `--route spin` (yerinde 180°) | Yön hatası 0.1° | 2.5 / 4.7 mm | %35 |
| `--route side` (yana gidip gelme) | Başlangıca 5 mm içinde döndü | 2.7 / 5.2 mm | %39 |

Çift destek eklenmeden önce düz yürüyüşte izleme hatası 6.7 / 12.6 mm idi;
destek ayağı artık bir anda değişmediği için hata yarıdan aza indi.

QP ortalama yaklaşık 1 ms'de çözülür ve normal yürüyüşte hiçbir çözüm
yineleme sınırına (200) takılmaz.

### 9.1 İtme dayanıklılığı karşılaştırması

`python tools/push_benchmark.py` her kontrolcüyü 0.1 s'lik itmeyle, bir adım
periyodu (0.45 s) boyunca eşit aralıklı 5 farklı anda iter (t = 6.00, 6.09,
6.18, 6.27, 6.36 s). Tabloda robotun yürümeye devam ettiği denemelerin oranı
var (toplam 180 deneme).

| Yan itme | 5 N | 10 N | 15 N | 20 N | 25 N | 30 N |
|---|---|---|---|---|---|---|
| IK + servolar + DCM adımı (`main.py`) | %100 | %100 | %100 | %40 | %40 | %40 |
| WBC + çift destek (`main_wbc.py`) | %100 | %100 | %40 | %20 | %20 | %20 |
| WBC, çift destek yok (`--ds-ratio 0`) | %100 | %60 | %0 | %0 | %0 | %20 |

İleri itmede üçü de 10 N'da yürümeye devam eder, 15 N'dan itibaren düşer.

**Neden adımın anı bu kadar önemli?** İtmenin verdiği hız değişimi
Δv = F·Δt / m'dir. 15 N için Δv = 15 · 0.1 / 2.987 = 0.50 m/s, DCM'deki sıçrama
Δξ = Δv / ω = 0.50 / 7.17 = 70 mm. İtme çift destekte gelirse ZMP iki ayağın
arasında her yere konabilir (Bölüm 10.1) ve bu hata hemen sönümlenir. Salınımın
başında gelirse ZMP 0.36 s boyunca tek ayağın içinde kalmak zorundadır; bilek
(ayak kenarına kadar ZMP kaydırma) yetmeyen hata kısmı bu sürede e^(ω·0.36) =
e^(2.58) ≈ 13 katına çıkar.

### 9.2 Sınırlar (dürüst değerlendirme)

- **15 N üstündeki yan itmelerde IK yürüyüşü hâlâ daha dayanıklı.** Çift
  destek WBC'yi 10 N'da her anda dayanıklı yaptı (öncesinde %60), ama 15 N'da
  %40'ta kaldı. Konum kontrollü yürüyüşün neden daha dayanıklı olduğu
  ölçülmedi; muhtemel açıklama, robotu katı bir cisim gibi tuttuğu için ayak
  kenarı üzerinde biraz yatması ve salınan ayağın kendiliğinden daha geniş
  basmasıdır.
- **Adım yeri düzeltmesi tek başına yardımcı olmadı.** DCM hatasını inişe kadar
  öngören (e·e^(ω t_kalan)) ve salınan ayağı ±6 cm yan, ±8 cm ileri kaydıran bir
  düzeltici ikinci kez denendi. 10–25 N arasında sonuçlar ölçüm gürültüsü
  içinde kaldığı için eklenmedi: 0.36 s'lik salınımda hata 13 kat büyüdüğünden
  gereken kaydırma sınırı hızla aşıyor.
- **Görüntüleyici penceresi** denenmedi; testler ve video kaydı (`--record`)
  `--headless` modda çalıştırıldı.

### 9.3 Sonraki adımlar

1. Adım zamanı uyarlaması: büyük DCM hatasında salınımı kısaltıp ayağı erken
   indirmek (Khadiv vd., 2016).
2. Açısal momentum görevi ekleyip "kalça stratejisi"ne izin vermek (gövde
   görevinin ağırlığını itme sırasında düşürmek).
3. Basan ayak kısıtını yüksek ağırlıklı bir göreve çevirmek; böylece olanaksız
   durumlarda QP çözümsüz kalmak yerine kontrollü bozulur.

---

## 10. Çift destek fazı ve dönerek yürüme

Bu bölüm `planners/footstep_planner.py` dosyasını anlatır. `main_wbc.py` artık
eski `StepPlanner` yerine bunu kullanır (`main.py` ve arazi yürüyüşü eski
planlayıcıyla devam eder).

### 10.1 Sorun: destek ayağı bir anda değişiyordu

Eski planlayıcıda ZMP referansı iki kontrol adımı arasında bir ayaktan diğerine
**sıçrar**. O anda CoM iki ayağın ortasına yakındır, ama artık yalnızca yeni
ayak itebilir. DCM yasası (Bölüm 6.3) istenen ZMP'yi destek çokgenine
kıstırdığı için, tek ayaktayken ZMP ancak o ayağın içinde gezebilir.

Sayılarla (yan eksen):

- Ayak merkezleri arası: 2 × `half_stance` = 2 × 75 = 150 mm.
- Ayak tabanının yarı genişliği: ≈ 46 mm.
- Tek ayakta ZMP'nin gidebileceği aralık: ayak merkezinin ± 46 mm çevresi.
- İki ayak yerdeyken destek çokgeni iki tabanın dışbükey zarfıdır; yan eksende
  aralık −75 − 46 = −121 mm ile +75 + 46 = +121 mm arasıdır. Yani ZMP iki ayak
  arasındaki boşluğun her yerine konabilir.

Çift destek fazı, ağırlık aktarımını **iki ayak da yerdeyken** yaptırır.

### 10.2 ZMP referansı: yumuşak geçiş (smoothstep)

Bir adım periyodu T, tek destek T_ss ve çift destek T_ds olarak bölünür:

```
T_ds = r · T,   T_ss = T − T_ds        (r = --ds-ratio, varsayılan 0.2)
```

Tek destekte ZMP basan ayağın merkezindedir (p = P_k). Çift destekte P_k'den
P_{k+1}'e taşınır:

```
p(u) = P_k + (P_{k+1} − P_k) · s(u),    u = (zaman − tek desteğin sonu) / T_ds ∈ [0, 1]
```

**s(u) nasıl seçildi?** İstenenler: s(0) = 0, s(1) = 1 (uçlarda doğru ayakta
ol) ve s'(0) = s'(1) = 0 (uçlarda eğim sıfır; önizleme kontrolcüsü kırık
görmez). Dört koşul var, bu yüzden üçüncü dereceden bir polinom yeter:

```
s(u) = a u³ + b u² + c u + d
s(0)  = 0  ⇒  d = 0
s'(u) = 3a u² + 2b u + c,   s'(0) = 0  ⇒  c = 0
s(1)  = 1  ⇒  a + b = 1
s'(1) = 0  ⇒  3a + 2b = 0
```

İkinci denklemden b = 1 − a; üçüncüye koyunca 3a + 2 − 2a = 0 ⇒ a = −2, b = 3:

```
s(u) = 3u² − 2u³,     s'(u) = 6u(1 − u)
```

**Sayısal örnek.** T = 0.45 s, r = 0.2 ⇒ T_ds = 0.09 s, T_ss = 0.36 s.
P_k = (−0.075, 0.04) m, P_{k+1} = (+0.075, 0.08) m (lat, fwd).
Çift desteğin tam ortasında u = 0.5:

```
s(0.5) = 3(0.25) − 2(0.125) = 0.75 − 0.25 = 0.5
p = (−0.075, 0.04) + (0.150, 0.04) · 0.5 = (0.000, 0.060) m
```

ZMP tam iki ayağın ortasındadır. u = 0.25'te s = 3(0.0625) − 2(0.015625) =
0.15625 olur; geçiş başta yavaş, ortada hızlı, sonda yine yavaştır.

### 10.3 Salınan ayak: kosinüs karışımı

Tek destekte salınan ayak x0'dan x1'e gider (s = geçen süre / T_ss):

```
x(s) = x0 + (x1 − x0) · (1 − cos πs) / 2
dx/dt = (x1 − x0) · π / (2 T_ss) · sin πs
```

sin(0) = sin(π) = 0 olduğundan ayak **hem kalkarken hem inerken yatay hızı
sıfırdır**. Ayağın yaw açısı da aynı karışımla döner. Dikey hareket
`swing_lift` (Bölüm 8) ile aynıdır.

**Sayısal örnek.** x1 − x0 = 0.08 m (iki adım boyu), T_ss = 0.36 s. En büyük
hız s = 0.5'te: 0.08 · π / 0.72 · 1 = 0.349 m/s.

### 10.4 Adım dizisi: tekerlek (unicycle) modeli

Robotun "gövde noktası" B ve yönü ψ (yukarıdan bakınca saat yönünün tersi
pozitif) her adımda bir komutla ilerletilir: `fwd` (yön boyunca), `side`
(yana), `turn` (yön değişimi).

**Yürüme çerçevesinde birim vektörler.** Yürüme çerçevesi (lat, fwd) ile dünya
arasındaki ilişki `lat = x`, `fwd = −y`'dir. Dünyada ψ kadar dönmüş ileri
yönü R(ψ)·(0, −1) = (sin ψ, −cos ψ)'dir. Bunu yürüme çerçevesine çevirince
(fwd = −y):

```
d_f(ψ) = ( sin ψ,  cos ψ)       (ileri)
d_l(ψ) = ( cos ψ, −sin ψ)       (yan, ψ = 0'da +lat)
```

İkisinin iç çarpımı sin ψ cos ψ − cos ψ sin ψ = 0, yani her ψ için diktirler.

**Bir adım:**

```
ψ_m     = ψ_j + turn / 2                         (adımın ortasındaki yön)
B_{j+1} = B_j + fwd · d_f(ψ_m) + side · d_l(ψ_m)
ψ_{j+1} = ψ_j + turn
ayak    = B_{j+1} + o · d_l(ψ_{j+1}),   o = −75 mm (A) veya +75 mm (B)
```

Düz yürüyüşte (turn = side = 0) bu tam olarak eski planlayıcının adımlarını
verir: (0, 0), (L, 0), (2L, 0) ... Son komuttan sonra bir **kapanış adımı**
eklenir: arkadaki ayak öndekinin yanına gelir ve robot iki ayağı yan yana
durur.

**Sayısal örnek (`--route turn`, köşe adımı).** L = 0.04 m, fwd = 0.6 L =
0.024 m, turn = 90° / 8 = 11.25° = 0.1963 rad, başlangıç B = (0, 0), ψ = 0.

```
ψ_m     = 0.0982 rad
B_1     = 0.024 · (sin 0.0982, cos 0.0982) = (0.00235, 0.02388) m
d_l(ψ1) = (cos 0.1963, −sin 0.1963)        = (0.9808, −0.1951)
B ayağı = B_1 + 0.075 · d_l               = (0.0759, 0.0093) m, yaw 11.25°
```

Robot +lat tarafına (sola) döndüğü için B ayağı dönüşün iç tarafındadır ve
gövde noktasının biraz gerisine (fwd 9.3 mm, B_1 ise 23.9 mm) iner; A ayağı
bir sonraki adımda dış tarafta öne (fwd 38.5 mm) basar. Dönme bu farktan
oluşur. Kalça yaw eklemi ±0.6 rad (±34°) ile sınırlıdır; adım başına
11.25° bu sınırın çok altındadır. Testler her rota boyunca her iki ayağın
gövdeye göre yaw farkının 0.6 rad'ın altında kaldığını ve ayakların
çaprazlanmadığını kontrol eder.

Hazır rotalar (`--route`): `straight`, `turn` (90° sola), `square` (kapalı
kare, 4 × 90°), `side` (yana gidip gelme), `spin` (yerinde 180°). Ayrıca
`--turn DERECE --side METRE --steps N` ile her karışım verilebilir.

### 10.5 Dönmüş gövde için referanslar

Gövde yönü iki ayağın yaw ortalamasıdır: ψ_t = (ψ_A + ψ_B) / 2.

- **Gövde görevi:** R_ref = R_z(ψ_t) · R_0.
- **Ayak görevi:** R_ref,i = R_z(ψ_i) · R_0,i.
- **Duruş (IK) referansı:** Analitik IK gövde çerçevesinde çalışır. Ayak
  konumu gövde çerçevesine şöyle taşınır:

```
p_rel = R_z(ψ_t)ᵀ · (p_ayak − p_gövde)
```

  Ayağın gövdeye göre yaw'ı (ψ_i − ψ_t) IK'ya ayak yönelimi olarak verilir;
  kalça yaw eklemi buradan gelir.

**Sayısal örnek.** ψ_t = 90°, p_ayak − p_gövde = (0.00, 0.075, −0.17) m
(dünyada). R_z(90°)ᵀ = [[0, 1, 0], [−1, 0, 0], [0, 0, 1]] olduğundan
p_rel = (0.075, 0.00, −0.17) m: gövde 90° döndüğü için ayak, gövdeye göre
yine dönmeden önceki yerindedir.

### 10.6 Ölçülen sonuçlar

Rota sonuçları Bölüm 9'daki tabloda, itme sonuçları Bölüm 9.1'de. Kısaca:
robot planlanan yönü 0.1°–0.5° içinde tutar, kapalı rotaların sonunda
başlangıç noktasına 5 mm içinde döner, ve 10 N yan itmeye adımın her anında
dayanır (çift destek olmadan bu oran %60 idi).

---

## 11. Sera senaryosu

`python main_wbc.py --scenario greenhouse` robotu düz zemin yerine
prosedürel olarak üretilmiş bir domates serasında yürütür
(`scenes/greenhouse.py`, `scenes/scenario.py`). Sahne yalnızca görseldir:
bitkiler, borular ve kasalar robotla çarpışmaz (contype 0), robot düz beton
ve zemin örtüsü üzerinde yürür.

### 11.1 Sahne nasıl üretilir?

Dış kaynaktan model ya da doku indirilmez; her şey bir tohum (seed = 7)
ile Python'da üretilir ve `assets/greenhouse/` klasörüne yazılır (ilk
çalıştırmada yaklaşık 7 s, sonra önbellekten).

- **Bitkiler:** 4 farklı domates bitkisi üretilir ve 120 kez farklı yaw
  açısıyla yerleştirilir. Her bitkide yatırılmış gövde, ipe sarılan dik
  gövde, bileşik yapraklar (alt kısım yapraksız), yüksekliğe göre olgunlaşan
  meyve salkımları ve tepede çiçekler vardır.
- **Altyapı:** film kaplı yükseltilmiş yataklar, damla sulama boruları,
  boru-ray ısıtma hatları, çelik dikmeler, oluklar, kafes kirişler, çatı
  çıtaları, hasat kasaları, el arabası ve sarı yapışkan tuzaklar.
- **Dokular:** beton, zemin örtüsü, film, toprak, yaprak damarları,
  galvaniz, ahşap ve gökyüzü küpü periyodik spektral gürültüden üretilir.

**Spektral gürültü.** Her frekans k = (k_x, k_y) için rastgele bir faz
φ_k seçilir ve genlik bir kuvvet yasasıyla verilir:

```
A(k) = |k|^(−β/2)
n(x) = Re{ IFFT[ A(k) · e^(iφ_k) ] }
n ← (n − ortalama) / std
```

1. IFFT yalnızca tam periyotlu sinüslerin toplamıdır, bu yüzden doku
   kenarlarda kendine eklenir (dikiş görünmez).
2. β büyüdükçe yüksek frekansların payı azalır ve doku yumuşar.
3. Son satır dokuyu sıfır ortalama, birim standart sapmaya getirir; renk
   bu değerden eşlenir.

**Sayısal örnek.** β = 2 ise A(k) = 1/|k|. |k| = 1 dalgasının genliği 1,
|k| = 4 dalgasınınki 0.25'tir: dört kat ince desen dört kat zayıf kalır.
Beton için bu, büyük lekeler üzerinde hafif ince bir pürüz verir.

### 11.2 Rota nasıl çözülür?

Devriye 6 bölümden oluşur: koridor 1 → sola 90° dönüş → ana yol → sola 90°
dönüş → koridor 2 → yerinde 90° dönüş (bitki sırasına bakmak için). Düz
bölümlerin adım sayıları elle verilmez; seranın ölçülerinden çözülür.

1. Dönüş 8 adımdır; her adım 0.6L = 0.03 m ileri gider ve 11.25° döner.
   Adım k'nın ortasındaki yön ψ_m = (k + 0.5) · 11.25° olduğundan dönüşün
   yer değiştirmesi:

```
Δ = Σ_{k=0}^{7} 0.03 · (sin ψ_m, cos ψ_m)
```

2. Hedef, ikinci dönüşün sonunda gövde çizgisinin ana yolun orta çizgisinde
   (y = −1.95 m) olmasıdır. Yürüme çerçevesinde bu fwd = hip_y − y değeridir.
3. n = 0, 1, 2, … denenir ve `n · L + Δ_fwd` değeri hedefe en yakın olan
   seçilir. Aynı yöntem ana yol için (koridor 2 orta çizgisi, x = 1.2 m) ve
   koridor 2 için (durma noktası, y = −0.20 m) tekrarlanır.

**Sayısal örnek.** L = 0.05 m, hip_y = 0.0677 m.

```
hedef fwd = 0.0677 − (−1.95) = 2.0177 m
Δ         = (0.1530, 0.1530) m      (8 adımın toplamı)
n = 37 :  37 · 0.05 + 0.1530 = 2.0030 m   hata 14.7 mm
n = 38 :  38 · 0.05 + 0.1530 = 2.0530 m   hata 35.3 mm
```

n₁ = 37 seçilir. Aynı hesap ana yol için n₂ = 18, koridor 2 için n₃ = 32
verir. Toplam 109 komut; adımlar 0.05 m olduğu için hata en fazla yarım
adımdır (25 mm). Ölçülen bitiş noktası plandan 5 mm içindedir.

### 11.3 Rüzgâr darbesi ve sonuç

Koridor 2'nin yaklaşık ortasında (adım 71 + ⌊0.45 · 32⌋ = 85, adımın
%15'inde) yan havalandırmadan gelen bir rüzgâr darbesi gövdeye 0.1 s
boyunca −x yönünde (robota göre yana) kuvvet uygular.

| Darbe | Sonuç | Yön hatası | CoM hatası (RMS / maks) |
|---|---|---|---|
| Yok | yürüdü, bitişe 5 mm içinde | −0.3° | 3.3 / 4.8 mm |
| 5 N (varsayılan) | yürüdü, bitişe 5 mm içinde | −0.3° | 3.4 / 10.1 mm |
| 8 N | t = 40.0 s'de düştü | – | – |

8 N'lik darbe, 0.05 m'lik kısa adımlar ve adımın bu anı için fazladır;
itme kıyaslamasındaki %100 sonuç (10 N) 0.04–0.06 m adımlarda ve düz
yürüyüşte ölçülmüştü. Darbenin büyüklüğü `--gust` ile değiştirilebilir.

---

## 12. Kod haritası

| Dosya | İçerik |
|---|---|
| `main_wbc.py` | Döngü, referans üretimi, temas mantığı, komut satırı |
| `planners/footstep_planner.py` | Çift destekli, dönen ve yana adım atan adım planlayıcısı |
| `tools/push_benchmark.py` | İtme dayanıklılığı karşılaştırması (3 kontrolcü) |
| `controllers/wbc.py` | Görevler, kısıtlar, DCM CoM yasası, geometri yardımcıları |
| `controllers/qp_solver.py` | ADMM QP çözücüsü |
| `sim/mujoco_interface.py` | Kütle matrisi, bias kuvvetleri, Jacobian'lar, tork modu (yeni metotlar) |
| `config/parameters.py` | `WBCConfig`: tüm kazançlar ve ağırlıklar |
| `scenes/greenhouse.py`, `scenes/meshgen.py`, `scenes/textures.py` | Prosedürel sera: mesh'ler, dokular, MJCF |
| `scenes/scenario.py` | Sera devriyesi: rota çözümü, rüzgâr darbesi, kamera ve altyazılar |
| `tests/test_wbc.py`, `tests/test_qp_solver.py`, `tests/test_footstep_planner.py`, `tests/test_greenhouse.py` | Otomatik testler |

**Önerilen okuma sırası:** `WBCConfig` → `qp_solver.py` (yalnızca açıklama
bloğu) → `wbc.py` içinde `compute` → `_dcm_com_law` → `main_wbc.py` döngüsü.
