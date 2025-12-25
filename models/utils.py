"""
Вспомогательные функции для работы с данными и метриками
"""
import numpy as np
import torch
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def create_sequences(data, targets, seq_length=5):
    """
    Создание последовательностей для временных рядов

    Args:
        data: входные данные [samples, features]
        targets: целевые значения [samples]
        seq_length: длина последовательности

    Returns:
        sequences: тензор последовательностей [batch, seq_len, features]
        target_seq: тензор целей [batch]
    """
    sequences = []
    target_seq = []

    for i in range(len(data) - seq_length):
        seq = data[i:i + seq_length]
        target = targets[i + seq_length]
        sequences.append(seq)
        target_seq.append(target)

    # Конвертация быстрее и безопаснее через numpy
    seq_arr = np.asarray(sequences, dtype=np.float32)
    tgt_arr = np.asarray(target_seq, dtype=np.float32)
    return torch.from_numpy(seq_arr), torch.from_numpy(tgt_arr)


def calculate_metrics(y_true, y_pred):
    """
    Вычисление метрик качества модели

    Args:
        y_true: настоящие значения
        y_pred: предсказанные значения

    Returns:
        dict: словарь с метриками
    """
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    return {
        'R2': round(r2, 4),
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4)
    }


def normalize_data(data):
    """
    Нормализация данных методом Min-Max scaling
    """
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    return scaler.fit_transform(data), scaler


def pearson_correlation(x, y):
    """
    Вычисление коэффициента корреляции Пирсона между двумя массивами
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size == 0 or y.size == 0:
        return 0.0
    # Если дисперсия нулевая -> корреляция неопределена, возвращаем 0
    if np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return 0.0
    corr = np.corrcoef(x, y)[0, 1]
    if not np.isfinite(corr):
        return 0.0
    return float(corr)


def select_top_features(features, target, top_k=5):
    """
    Выбор топ-K признаков на основе корреляции с целевой переменной

    Args:
        features: матрица признаков [samples, features]
        target: целевая переменная [samples]
        top_k: количество отбираемых признаков

    Returns:
        selected_indices: индексы выбранных признаков
        correlations: значения корреляций
    """
    correlations = []
    for i in range(features.shape[1]):
        corr = abs(pearson_correlation(features[:, i], target))
        correlations.append((i, corr))

    # Сортируем по убыванию корреляции
    correlations.sort(key=lambda x: x[1], reverse=True)

    # Возвращаем индексы топ-K признаков
    selected_indices = [idx for idx, _ in correlations[:top_k]]
    return selected_indices, correlations