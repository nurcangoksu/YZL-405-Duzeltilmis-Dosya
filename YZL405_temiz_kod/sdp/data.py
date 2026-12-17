"""Veri yükleme ve hedef sütunu hazırlama."""
from pathlib import Path

import pandas as pd
from scipy.io import arff

# Hedef sütun için sık kullanılan adlar (öncelik sırasıyla).
TARGET_CANDIDATES = ["defects", "bug", "class", "label", "defective", "is_defective", "target"]
# Farklı veri sürümlerindeki etiketleri 0 (hatasız) / 1 (hatalı) değerine eşler.
LABEL_MAP = {
    "n": 0, "no": 0, "false": 0, "0": 0, "clean": 0, "non-defective": 0,
    "y": 1, "yes": 1, "true": 1, "1": 1, "buggy": 1, "defective": 1,
}
# Tahmin bilgisi taşımayan kimlik sütunları.
ID_COLUMNS = {"id", "name", "filename", "file", "module_id"}


def read_table(path: Path) -> pd.DataFrame:
    """ARFF veya CSV dosyasını DataFrame olarak okur."""
    if not path.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {path}")
    if path.suffix.lower() == ".arff":
        raw, _ = arff.loadarff(path)
        df = pd.DataFrame(raw)
        # ARFF metin değerleri bytes olarak gelir; metne çevrilir.
        for column in df.columns:
            df[column] = df[column].map(
                lambda v: v.decode("utf-8", errors="replace") if isinstance(v, bytes) else v
            )
    else:
        df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def find_target(df: pd.DataFrame, requested: str | None) -> str:
    """Hedef sütunu belirler; verilmemişse yaygın adlardan arar."""
    by_lower = {c.lower(): c for c in df.columns}
    fallback = next((by_lower[c] for c in TARGET_CANDIDATES if c in by_lower), df.columns[-1])
    target = requested or fallback
    if target not in df.columns:
        raise ValueError(f"Hedef sütun yok: {target!r}")
    return target


def encode_labels(labels: pd.Series) -> pd.Series:
    """İkili etiketleri 0/1 tam sayılarına dönüştürür."""
    text = labels.astype(str).str.strip().str.lower()
    mapping = LABEL_MAP
    if not set(text.unique()).issubset(mapping):
        values = sorted(text.unique())
        if len(values) != 2:
            raise ValueError(f"İkili hedef bekleniyordu: {values}")
        mapping = {values[0]: 0, values[1]: 1}
    return text.map(mapping).astype(int)


def load_data(path: Path, requested_target: str | None = None):
    """Öznitelikleri (X), etiketi (y) ve hedef sütun adını döndürür."""
    df = read_table(path)
    target = find_target(df, requested_target)
    df = df.dropna(subset=[target]).copy()
    y = encode_labels(df.pop(target))
    X = df.drop(columns=[c for c in df.columns if c.lower() in ID_COLUMNS])
    if X.shape[1] == 0:
        raise ValueError("Tahmin için öznitelik kalmadı.")
    return X, y, target
