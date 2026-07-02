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
