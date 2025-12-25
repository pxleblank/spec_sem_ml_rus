"""
Реализация модели STGBLAM из статьи
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.nn import GCNConv


class TemporalGCN(nn.Module):
    """
    Временной GCN для захвата временных зависимостей
    """

    def __init__(self, input_dim, hidden_dim, seq_len=5):
        super(TemporalGCN, self).__init__()
        self.seq_len = seq_len

        # Создаем временную матрицу смежности (линейная цепочка)
        self.register_buffer('adj_matrix', self.build_temporal_adjacency(seq_len))

        # Двухслойный GCN
        self.gcn1 = GCNConv(input_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)

    def build_temporal_adjacency(self, seq_len):
        """
        Построение матрицы смежности для временного графа
        Создает линейную цепочку: каждый узел соединен с предыдущим и следующим
        """
        adj = torch.zeros(seq_len, seq_len)
        for i in range(seq_len):
            if i > 0:
                adj[i, i - 1] = 1  # Связь с предыдущим
            if i < seq_len - 1:
                adj[i, i + 1] = 1  # Связь со следующим
        return adj

    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, input_dim]

        Returns:
            output: [batch_size, seq_len, hidden_dim]
        """
        batch_size = x.size(0)

        # Создаем edge_index из матрицы смежности
        edge_index = self.adj_matrix.nonzero(as_tuple=False).t().contiguous()

        outputs = []
        for i in range(batch_size):
            # Обрабатываем каждую последовательность в батче
            node_features = x[i]  # [seq_len, input_dim]

            # Применяем GCN слои
            h1 = F.relu(self.gcn1(node_features, edge_index))
            h2 = F.relu(self.gcn2(h1, edge_index))
            outputs.append(h2)

        return torch.stack(outputs)


class SpatialGCN(nn.Module):
    """
    Пространственный GCN для захвата корреляций между признаками
    """

    def __init__(self, input_dim, hidden_dim, threshold=0.5, use_fixed_adj=False):
        super(SpatialGCN, self).__init__()
        # Изменяем input_dim GCNConv на 1, так как каждый узел (признак) имеет одно значение в каждый момент времени
        self.gcn1 = GCNConv(1, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        self.threshold = float(threshold)
        self.use_fixed_adj = bool(use_fixed_adj)
        self.register_buffer('fixed_adj', None)  # зафиксированная матрица смежности, если задана

    def set_fixed_adjacency(self, adj_matrix: torch.Tensor):
        """Установить фиксированную матрицу смежности и включить её использование."""
        if adj_matrix is None:
            self.fixed_adj = None
            self.use_fixed_adj = False
            return
        # Обновляем зарегистрированный буфер (без повторной регистрации)
        self.fixed_adj = adj_matrix.clone()
        self.use_fixed_adj = True

    def build_spatial_adjacency(self, features, threshold=None):
        """
        Строит матрицу смежности на основе корреляций между признаками.
        Ожидает матрицу вида [samples, features]; если передано [features, samples], автоматически транспонирует.
        """
        if threshold is None:
            threshold = self.threshold

        # В numpy
        if isinstance(features, torch.Tensor):
            features = features.detach().cpu().numpy()
        features = np.asarray(features)

        # Приведение к двумерной форме
        if features.ndim == 1:
            # один признак или одна выборка => нет графа
            return torch.zeros((1, 1), dtype=torch.float)

        # Приводим к форме [samples, features]
        samples, num_features = features.shape[0], features.shape[1]
        if samples < num_features:
            # похоже передан [features, samples]
            features = features.T
            samples, num_features = features.shape

        if samples < 2 or num_features == 0:
            return torch.zeros((num_features if num_features > 0 else 1,
                                num_features if num_features > 0 else 1), dtype=torch.float)

        try:
            with np.errstate(invalid='ignore', divide='ignore'):
                corr_matrix = np.corrcoef(features, rowvar=False)

            if not np.all(np.isfinite(corr_matrix)):
                corr_matrix = np.nan_to_num(corr_matrix, nan=0.0, posinf=0.0, neginf=0.0)

            adj_matrix = (np.abs(corr_matrix) > threshold).astype(np.float32)
            np.fill_diagonal(adj_matrix, 0)
        except Exception as e:
            print(f"Ошибка при построении матрицы смежности: {e}")
            adj_matrix = np.zeros((num_features, num_features), dtype=np.float32)

        return torch.tensor(adj_matrix, dtype=torch.float)

    def forward(self, x, corr_features):
        """
        Args:
            x: [batch_size, seq_len, input_dim]
            corr_features: признаки для вычисления корреляций

        Returns:
            output: [batch_size, seq_len, hidden_dim]
        """
        batch_size, seq_len, input_dim = x.shape
        device = x.device

        # Возвращаем нули, если нет входных измерений
        if input_dim == 0:
            return torch.zeros(batch_size, seq_len, self.gcn2.out_channels, device=device)

        # Строим матрицу смежности один раз для всего батча
        if self.use_fixed_adj and hasattr(self, 'fixed_adj') and self.fixed_adj is not None:
            adj_matrix = self.fixed_adj.to(device)
        else:
            adj_matrix = self.build_spatial_adjacency(corr_features, threshold=self.threshold).to(device)
        
        num_nodes = adj_matrix.size(0)

        # Проверяем, что матрица смежности соответствует input_dim
        if num_nodes != input_dim:
             # Если не соответствует, создаем матрицу смежности без связей
             adj_matrix = torch.zeros(input_dim, input_dim, device=device)
             num_nodes = input_dim

        edge_index = adj_matrix.nonzero(as_tuple=False).t().contiguous()
        
        # Если нет ребер, создаем петли для каждого узла, чтобы избежать ошибок в GCN
        if edge_index.numel() == 0:
            indices = torch.arange(num_nodes, device=device)
            edge_index = torch.stack([indices, indices], dim=0)

        outputs = []
        for i in range(batch_size):
            seq_outputs = []
            for j in range(seq_len):
                # Формируем признаки узлов: [input_dim, 1]
                node_features = x[i, j].unsqueeze(1)

                # Применяем GCN
                h1 = F.relu(self.gcn1(node_features, edge_index))
                h2 = F.relu(self.gcn2(h1, edge_index))
                
                # Агрегируем признаки узлов (например, среднее)
                aggregated_features = h2.mean(dim=0)
                seq_outputs.append(aggregated_features)

            outputs.append(torch.stack(seq_outputs))

        return torch.stack(outputs)


class AttentionFusion(nn.Module):
    """
    Механизм внимания для динамического объединения временных и пространственных признаков
    """

    def __init__(self, feature_dim):
        super(AttentionFusion, self).__init__()
        # Линейные слои для вычисления весов внимания
        self.temporal_attention = nn.Linear(feature_dim, 1)
        self.spatial_attention = nn.Linear(feature_dim, 1)

    def forward(self, temporal_features, spatial_features):
        """
        Args:
            temporal_features: [batch_size, seq_len, feature_dim]
            spatial_features: [batch_size, seq_len, feature_dim]

        Returns:
            fused_features: [batch_size, seq_len, feature_dim]
        """
        # Вычисляем веса внимания для временных и пространственных признаков
        a_t = torch.sigmoid(self.temporal_attention(temporal_features))
        a_s = torch.sigmoid(self.spatial_attention(spatial_features))

        # Нормализуем веса
        a_t_norm = a_t / (a_t + a_s + 1e-8)
        a_s_norm = a_s / (a_t + a_s + 1e-8)

        # Динамическое объединение признаков
        fused_features = a_t_norm * temporal_features + a_s_norm * spatial_features
        return fused_features


class BiLSTMWithAttention(nn.Module):
    """
    BiLSTM с механизмом внимания для временного моделирования
    """

    def __init__(self, input_dim, hidden_dim, num_layers=3, dropout=0.1):
        super(BiLSTMWithAttention, self).__init__()
        self.bilstm = nn.LSTM(
            input_dim, hidden_dim, num_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )

        # Механизм внимания для временных шагов
        self.attention_weights = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, input_dim]

        Returns:
            context_vector: [batch_size, hidden_dim * 2]
        """
        # Пропускаем через BiLSTM
        lstm_out, _ = self.bilstm(x)  # [batch_size, seq_len, hidden_dim * 2]

        # Вычисляем веса внимания для каждого временного шага
        attention_scores = torch.tanh(self.attention_weights(lstm_out))
        attention_weights = F.softmax(attention_scores, dim=1)

        # Взвешенная сумма выходов LSTM
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)
        return context_vector


class STGBLAM(nn.Module):
    """
    Основная модель: Spatio-Temporal Graph BiLSTM Attention Model
    """

    def __init__(self, config):
        super(STGBLAM, self).__init__()
        self.config = config

        # Компоненты модели
        self.temporal_gcn = TemporalGCN(
            config.FEATURE_SIZE,
            config.TEMPORAL_HIDDEN_DIM,
            config.SEQUENCE_LENGTH
        )

        self.spatial_gcn = SpatialGCN(
            config.FEATURE_SIZE,
            config.SPATIAL_HIDDEN_DIM,
            threshold=config.CORRELATION_THRESHOLD,
            use_fixed_adj=getattr(config, 'FIX_CORR_GRAPH', False)
        )

        self.attention_fusion = AttentionFusion(config.TEMPORAL_HIDDEN_DIM)

        self.bilstm_attention = BiLSTMWithAttention(
            config.TEMPORAL_HIDDEN_DIM,
            config.LSTM_HIDDEN_DIM,
            config.LSTM_NUM_LAYERS,
            dropout=getattr(config, 'DROPOUT', 0.1)
        )

        # Финальный полносвязный слой для прогноза емкости
        self.fc = nn.Linear(config.LSTM_HIDDEN_DIM * 2, 1)

        # Dropout для регуляризации
        self.dropout = nn.Dropout(getattr(config, 'DROPOUT', 0.1))

    def forward(self, x, corr_features):
        """
        Полный forward pass модели

        Args:
            x: входные данные [batch_size, seq_len, feature_size]
            corr_features: признаки для вычисления корреляций [feature_size, correlation_samples]

        Returns:
            capacity_pred: прогноз емкости [batch_size]
        """
        # 1. Извлечение временных признаков
        temporal_features = self.temporal_gcn(x)

        # 2. Извлечение пространственных признаков
        spatial_features = self.spatial_gcn(x, corr_features)

        # 3. Динамическое объединение признаков
        fused_features = self.attention_fusion(temporal_features, spatial_features)

        # 4. Временное моделирование с BiLSTM и вниманием
        context_vector = self.bilstm_attention(fused_features)

        # 5. Прогноз емкости
        context_vector = self.dropout(context_vector)
        capacity_pred = self.fc(context_vector)

        return capacity_pred.squeeze(-1)