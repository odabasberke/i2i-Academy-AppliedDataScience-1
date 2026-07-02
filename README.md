# Uygulamalı Veri Bilimi: Spam Tespiti (Spam Detection)

Bu proje, i2i Academy "Applied Data Science" eğitimi kapsamında uçtan uca bir makine öğrenimi işleme hattı (pipeline) kurmak ve farklı sınıflandırma algoritmalarını karşılaştırmak amacıyla geliştirilmiştir.

## 🎯 Projenin Amacı
Geleneksel yazılım kuralları (if-else) ile çözülmesi neredeyse imkansız olan "e-postaların spam olup olmadığını belirleme" problemi, makine öğrenimi algoritmaları kullanılarak çözülmüştür. Proje kapsamında veriler toplanmış, temizlenmiş, algoritmaların anlayabileceği formata dönüştürülmüş ve modellerin başarı oranları matematiksel metriklerle kanıtlanmıştır.

## 📊 Veri Seti
Projede, OpenML kütüphanesi üzerinden sağlanan **Spambase** veri seti kullanılmıştır. Bu veri seti, e-postaların içerisindeki belirli kelimelerin ve karakterlerin frekanslarını (sıklık oranlarını) analiz ederek e-postanın 'Spam' (1) veya 'Spam Değil' (0) olduğunu sınıflandırmayı hedefler.

## ⚙️ İşleme Hattı (Pipeline) Adımları
1. **Veri Toplama (Collect):** `fetch_openml` kullanılarak veri seti projeye dahil edildi.
2. **Veri Temizleme ve Dönüştürme (Clean & Transform):** 
   - Bağımlı değişken (target), modelin daha iyi anlaması için tam sayı (integer) formatına çevrildi.
   - Algoritmaların özelliklere (features) eşit ağırlık vermesi ve daha hızlı çalışması için `StandardScaler` ile veri ölçeklendirildi (Feature Scaling).
3. **Veri Bölme (Split):** Modelin ezberlemesini önlemek ve genelleme yeteneğini ölçmek amacıyla veri, %80 Eğitim (Training) ve %20 Test (Testing) olacak şekilde ikiye bölündü.
4. **Makine Öğrenimi (Feed ML):** Eğitim verisi, belirlenen iki farklı sınıflandırma algoritmasıyla eğitildi.
5. **Değerlendirme (Evaluation):** Modeller, daha önce hiç görmedikleri test verisiyle sınandı.

## 🤖 Kullanılan Modeller ve Sonuçlar
Projede **Logistic Regression (Lojistik Regresyon)** ve **Decision Tree (Karar Ağacı)** algoritmaları rekabet etmiştir.

* **Logistic Regression:** Kelime frekansları gibi sürekli değişkenlerde doğrusal ilişkileri başarılı bir şekilde kurarak yüksek bir Doğruluk (Accuracy) oranı sergilemiştir.
* **Decision Tree:** Verideki karmaşık ve doğrusal olmayan kuralları doğal yollarla yakalayabildiği için oldukça rekabetçi ve yorumlanabilir sonuçlar üretmiştir. 

Modellerin gerçek dünya performansı ve özellikle önemli e-postaları yanlışlıkla spam klasörüne atma (False Positive) durumları **Karmaşıklık Matrisi (Confusion Matrix)** ile detaylı olarak analiz edilmiştir.

## 🚀 Kurulum ve Çalıştırma

Projeyi kendi bilgisayarınızda çalıştırmak için aşağıdaki adımları izleyebilirsiniz:

1. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install pandas scikit-learn