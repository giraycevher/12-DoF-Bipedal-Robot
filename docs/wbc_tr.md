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

Hepsi `python main_wbc.py --headless` ile, MuJoCo 4.1.0'da, 1 kHz kontrolle:

| Senaryo | Sonuç | Gerçek CoM izleme hatası (RMS / maks) | En yüksek tork kullanımı |
|---|---|---|---|
| Ayakta durma, 6 s (`--stand`) | Ayakta kaldı | 0.9 / 1.8 mm | %6 |
| 20 adım × 4 cm, 0.45 s/adım | 0.76 m yürüdü | 6.7 / 12.6 mm | %40 |
| 20 adım × 6 cm (`--step-len 0.06`) | 1.14 m yürüdü | 7.3 / 12.6 mm | %39 |
| 5 N × 0.1 s yan itme, t = 6 s | Yürümeye devam etti | 10.4 / 35.8 mm | %40 |
| 5 N × 0.1 s ileri itme, t = 6 s | Yürümeye devam etti | 8.0 / 12.7 mm | %40 |
| 10 N × 0.1 s yan itme, t = 6 s | Düştü | — | %100 |

QP ortalama 1–2 ms'de çözülür ve normal yürüyüşte hiçbir çözüm yineleme
sınırına (200) takılmaz.

### 9.1 Sınırlar (dürüst değerlendirme)

- **İtme dayanımı `main.py`'den zayıftır.** IK yürüyüşü aynı testte (t = 6 s,
  0.1 s) +25 N yan itmeye dayandı, −20 N'da düştü. WBC ise 10 N'da çoğu
  denemede düştü (itmenin adım içindeki zamanına bağlı olarak 10 N'u atlattığı
  denemeler de oldu). Sebebi ölçüldü: adım planlayıcıda çift
  destek fazı yoktur. Destek ayağı değiştiği anda CoM, yeni basan ayağın
  merkezinden yaklaşık 78 mm yandadır; ayak tabanı ise yalnızca ±46 mm
  genişliktedir. Bu yüzden bilek (ZMP kaydırma) neredeyse hiç pay bırakmaz ve
  `0.1 s × 10 N / 2.987 kg = 0.33 m/s` hız değişimi (DCM'de
  `0.33 / 7.17 = 46 mm`) kurtarılamaz.
  Konum kontrollü yürüyüşün neden daha dayanıklı olduğu ölçülmedi. Muhtemel
  açıklama: robotu katı bir cisim gibi tuttuğu için robot ayak kenarı üzerinde
  biraz yatar ve salınan ayak kendiliğinden daha geniş basar.
- **Adım yeri düzeltmesi bu sürümde yardımcı olmadı.** İnişteki DCM hatasını
  öngören bir adım kaydırıcı denendi; sonuçları tutarlı biçimde iyileştirmediği
  için bu PR'a eklenmedi. `--dcm` seçeneği mevcut `DCMRecovery` sınıfını
  kullanır.
- **Görüntüleyici ve video kaydı** bu sürümde yalnızca kod olarak eklendi;
  testler `--headless` modda çalıştırıldı.

### 9.2 Sonraki adımlar

1. Adım planlayıcıya çift destek fazı eklemek (ZMP iki ayak arasında yumuşak
   geçsin).
2. Açısal momentum görevi ekleyip "kalça stratejisi"ne izin vermek (gövde
   görevinin ağırlığını itme sırasında düşürmek).
3. Basan ayak kısıtını yüksek ağırlıklı bir göreve çevirmek; böylece olanaksız
   durumlarda QP çözümsüz kalmak yerine kontrollü bozulur.

---

## 10. Kod haritası

| Dosya | İçerik |
|---|---|
| `main_wbc.py` | Döngü, referans üretimi, temas mantığı, komut satırı |
| `controllers/wbc.py` | Görevler, kısıtlar, DCM CoM yasası, geometri yardımcıları |
| `controllers/qp_solver.py` | ADMM QP çözücüsü |
| `sim/mujoco_interface.py` | Kütle matrisi, bias kuvvetleri, Jacobian'lar, tork modu (yeni metotlar) |
| `config/parameters.py` | `WBCConfig`: tüm kazançlar ve ağırlıklar |
| `tests/test_wbc.py`, `tests/test_qp_solver.py` | Otomatik testler |

**Önerilen okuma sırası:** `WBCConfig` → `qp_solver.py` (yalnızca açıklama
bloğu) → `wbc.py` içinde `compute` → `_dcm_com_law` → `main_wbc.py` döngüsü.
