import pandas as pd

MAX_SIZE = 5 * 1024 * 1024
MAX_ROWS = 5000
MAX_COLS = 30

def load_dataset(file):
    if file.size > MAX_SIZE:
        raise ValueError("Ukuran file maksimal 5 MB.")
    df = pd.read_csv(file)
    if df.empty:
        raise ValueError("Dataset kosong.")
    if len(df) > MAX_ROWS:
        raise ValueError("Maksimal 5.000 observasi.")
    if df.shape[1] > MAX_COLS:
        raise ValueError("Maksimal 30 variabel.")
    if df.columns.duplicated().any():
        raise ValueError("Nama kolom tidak boleh duplikat.")
    if df.columns.isna().any():
        raise ValueError("Nama kolom tidak boleh kosong.")
    return df