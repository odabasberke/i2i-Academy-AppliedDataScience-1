import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


def main():
    # 1. Veri Setini Yükleme (Spam Tespiti)
    print("Spambase veri seti yükleniyor (Bu işlem birkaç saniye sürebilir)...")
    # OpenML üzerinden 44 spambase veri setini çekiyoruz.
    # Özellikler e-postalardaki kelime frekanslarını temsil eder.
    data = fetch_openml(name='spambase', version=1, as_frame=True, parser='auto')

    X = data.data
    y = data.target

    # Bağımlı değişkeni (y) string'den integer'a çeviriyoruz ('1': Spam, '0': Spam Değil)
    y = y.astype(int)
    # 2. Veri Temizleme ve Ölçeklendirme (Feature Scaling)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 3. Eğitim ve Test Verisi Olarak Bölme (%80 Eğitim, %20 Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    # 4. Modelleri Tanımlama (En az 2 farklı algoritma)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }

    # 5. Modelleri Eğitme ve Test Etme
    for name, model in models.items():
        print(f"\n{'=' * 40}")
        print(f"--- {name} Modeli Değerlendirmesi ---")

        # Modeli sadece eğitim verisiyle besliyoruz
        model.fit(X_train, y_train)

        # Görülmemiş test verisi üzerinde tahmin yapıyoruz
        predictions = model.predict(X_test)

        # Performans Metriklerini Hesaplama
        acc_score = accuracy_score(y_test, predictions)
        conf_matrix = confusion_matrix(y_test, predictions)

        print(f"Accuracy Score (Doğruluk): {acc_score:.4f}")
        print("Confusion Matrix (Karmaşıklık Matrisi):")
        print(conf_matrix)


if __name__ == "__main__":
    main()

"""
SONUÇ VE DEĞERLENDİRME (CONCLUSION)
------------------------------------
Bu projede e-postaların spam olup olmadığını belirlemek için 'Spambase' veri seti üzerinde 
Lojistik Regresyon ve Karar Ağacı algoritmaları karşılaştırılmıştır. 
Lojistik Regresyon, kelime frekansları gibi sürekli değişkenlerde doğrusal ilişkileri 
iyi kurabildiği için yüksek bir performans sergilemiştir. Ancak Karar Ağacı, verideki 
karmaşık ve doğrusal olmayan kuralları (örneğin 'ücretsiz' kelimesi geçiyorsa VE 
ünlem işareti sayısı fazlaysa spamdir) doğal yollarla yakalayabildiği için 
bu spesifik veri setinde rekabetçi ve çoğu zaman daha yorumlanabilir bir sonuç üretmiştir. 
Karmaşıklık matrisleri incelendiğinde, önemli e-postaların spam klasörüne düşmesi 
(False Positive) durumunun iki modeldeki oranları, hangi modelin canlı ortama 
alınacağı konusunda belirleyici olmuştur.
"""