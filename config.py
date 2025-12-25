"""
Конфигурационные параметры модели STGBLAM
"""


class Config:
    # Параметры модели
    SEQUENCE_LENGTH = 5
    FEATURE_SIZE = 5
    TEMPORAL_HIDDEN_DIM = 64
    SPATIAL_HIDDEN_DIM = 64
    LSTM_HIDDEN_DIM = 100
    LSTM_NUM_LAYERS = 3
    ATTENTION_DIM = 20

    # Регуляризация
    DROPOUT = 0.1  # вероятность dropout для LSTM и финального слоя
    WEIGHT_DECAY = 1e-5  # L2-регуляризация (weight decay) в оптимизаторе
    GRAD_CLIP_NORM = 1.0  # клиппинг градиента по L2-норме (None/0 чтобы отключить)

    # Параметры обучения
    BATCH_SIZE = 20
    LEARNING_RATE = 1e-3
    EPOCHS = 50
    TRAIN_TEST_SPLIT = 0.9

    # Шедулер обучения (None | 'reduce_on_plateau' | 'cosine' | 'step')
    LR_SCHEDULER = 'reduce_on_plateau'
    LR_SCHEDULER_PARAMS = {
        # ReduceLROnPlateau
        'factor': 0.5,
        'patience': 10,
        'min_lr': 1e-6,
        # CosineAnnealingLR
        'T_max': 100,      # по умолчанию можно оставить = EPOCHS
        'eta_min': 1e-6,
        # StepLR
        'step_size': 30,
        'gamma': 0.1,
    }

    # Параметры данных
    DATASETS = ['NASA', 'CALCE', 'LTO']
    CORRELATION_THRESHOLD = 0.8
    FIX_CORR_GRAPH = False  # флаг: фиксировать граф корреляций (строим по train и используем везде)

    # Пути
    DATA_PATH = './data'
    NASA_DATA_PATH = './data/nasa'
    CALCE_DATA_PATH = './data/calce'
    MODEL_SAVE_PATH = './saved_models'


config = Config()