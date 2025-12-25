"""
Обучение модели STGBLAM
"""
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import os
import config
from models.utils import calculate_metrics
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset


class Trainer:
    """Класс для обучения модели"""

    def __init__(self, model, config, device):
        self.model = model
        self.config = config
        self.device = device

        # Оптимизатор и функция потерь (L2-регуляризация: без decay для bias и нормализаций)
        decay, no_decay = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith('.bias') or len(param.shape) == 1 or 'norm' in name.lower() or 'bn' in name.lower():
                no_decay.append(param)
            else:
                decay.append(param)
        self.optimizer = optim.Adam([
            {"params": decay, "weight_decay": getattr(config, 'WEIGHT_DECAY', 0.0)},
            {"params": no_decay, "weight_decay": 0.0},
        ], lr=config.LEARNING_RATE)
        self.criterion = nn.MSELoss()

        # Инициализация шедулера обучения по конфигу
        self.scheduler = None
        sched_type = getattr(self.config, 'LR_SCHEDULER', None)
        params = getattr(self.config, 'LR_SCHEDULER_PARAMS', {})
        if isinstance(sched_type, str):
            if sched_type == 'reduce_on_plateau':
                 self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                     self.optimizer,
                     factor=float(params.get('factor', 0.5)),
                     patience=int(params.get('patience', 5)),
                     min_lr=float(params.get('min_lr', 1e-6)),
                 )
            elif sched_type == 'cosine':
                 self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                     self.optimizer,
                     T_max=int(params.get('T_max', self.config.EPOCHS)),
                     eta_min=float(params.get('eta_min', 1e-6)),
                 )
            elif sched_type == 'step':
                 self.scheduler = optim.lr_scheduler.StepLR(
                     self.optimizer,
                     step_size=int(params.get('step_size', 30)),
                     gamma=float(params.get('gamma', 0.1)),
                 )
        # История обучения
        self.train_losses = []
        self.test_losses = []
        # Храним вспомогательные объекты для оценки
        self.feature_scaler = None
        self.target_scaler = None
        self.selected_indices_global = None

    def train_epoch(self, train_loader, corr_features, epoch_idx=None):
        """Одна эпоха обучения"""
        self.model.train()
        total_loss = 0

        loop = tqdm(train_loader, desc=f"Epoch {epoch_idx if epoch_idx is not None else ''} [train]", leave=False)
        for batch_idx, (data, target) in enumerate(loop):
            data, target = data.to(self.device), target.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass
            output = self.model(data, corr_features)
            loss = self.criterion(output, target)

            # Backward pass
            loss.backward()
            # Градиентный клиппинг по норме, если задан
            clip_norm = getattr(self.config, 'GRAD_CLIP_NORM', None)
            if clip_norm is not None and clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_norm)
            self.optimizer.step()

            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        return total_loss / len(train_loader)

    def evaluate(self, test_loader, corr_features):
        """Оценка модели на тестовом наборе"""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for data, target in tqdm(test_loader, desc="Evaluating", leave=False):
                data, target = data.to(self.device), target.to(self.device)

                output = self.model(data, corr_features)
                loss = self.criterion(output, target)

                total_loss += loss.item()
                all_predictions.extend(output.cpu().numpy())
                all_targets.extend(target.cpu().numpy())

        return total_loss / len(test_loader), np.array(all_predictions), np.array(all_targets)

    def train(self, train_loader, test_loader, corr_features, save_path=None, feature_scaler=None, target_scaler=None, selected_indices_global=None):
        """Полный цикл обучения"""
        print("Начало обучения...")

        # Сохраняем вспомогательные объекты в тренере
        self.feature_scaler = feature_scaler
        self.target_scaler = target_scaler
        self.selected_indices_global = selected_indices_global

        best_test_loss = float('inf')

        for epoch in tqdm(range(self.config.EPOCHS), desc="Epochs", unit="epoch"):
            # Обучение
            train_loss = self.train_epoch(train_loader, corr_features, epoch_idx=epoch)
            self.train_losses.append(train_loss)

            # Валидация
            test_loss, predictions, targets = self.evaluate(test_loader, corr_features)
            self.test_losses.append(test_loss)

            # Сохранение лучшей модели
            if test_loss < best_test_loss:
                best_test_loss = test_loss
                if save_path:
                    print(f"Сохранение лучшей модели: test_loss={test_loss:.6f}, best_test_loss={best_test_loss:.6f}, path={save_path}")
                    self.save_model(save_path, feature_scaler=self.feature_scaler, target_scaler=self.target_scaler, selected_indices_global=self.selected_indices_global)

            # Метрики теста (денормализованные, если есть target_scaler) и логирование
            try:
                preds = predictions.copy()
                targs = targets.copy()
                if self.target_scaler is not None:
                    preds = self.target_scaler.inverse_transform(preds.reshape(-1, 1)).flatten()
                    targs = self.target_scaler.inverse_transform(targs.reshape(-1, 1)).flatten()
                metrics_epoch = calculate_metrics(targs, preds)
                print(f"Epoch {epoch:03d}, Train Loss: {train_loss:.6f}, Test Loss: {test_loss:.6f} | R2: {metrics_epoch['R2']:.4f} | MAE: {metrics_epoch['MAE']:.4f} | RMSE: {metrics_epoch['RMSE']:.4f}")
            except Exception:
                print(f"Epoch {epoch:03d}, Train Loss: {train_loss:.6f}, Test Loss: {test_loss:.6f}")

            # Шаг шедулера после эпохи
            if self.scheduler is not None:
                sched_type = getattr(self.config, 'LR_SCHEDULER', None)
                if sched_type == 'reduce_on_plateau':
                    self.scheduler.step(test_loss)
                else:
                    self.scheduler.step()
                curr_lr = self.optimizer.param_groups[0]['lr']
                print(f"LR={curr_lr:.6f}")
        # # Сохранение последней модели (финального состояния), если задан путь
        # if save_path:
        #     base, ext = os.path.splitext(save_path)
        #     last_path = f"{base}_last{ext if ext else '.pth'}"
        #     self.save_model(last_path, feature_scaler=self.feature_scaler, target_scaler=self.target_scaler, selected_indices_global=self.selected_indices_global)

        print("Обучение завершено!")
        return predictions, targets

    def save_model(self, path, feature_scaler=None, target_scaler=None, selected_indices_global=None):
        """Сохранение модели"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # Сохраняем также фиксированный граф, если он есть
        fixed_adj = getattr(self.model.spatial_gcn, 'fixed_adj', None)
        use_fixed_adj = getattr(self.model.spatial_gcn, 'use_fixed_adj', False)
        threshold = getattr(self.model.spatial_gcn, 'threshold', None)

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'feature_scaler': feature_scaler,
            'target_scaler': target_scaler,
            'selected_indices_global': selected_indices_global,
            'fixed_adj': fixed_adj.cpu() if isinstance(fixed_adj, torch.Tensor) else None,
            'use_fixed_adj': use_fixed_adj,
            'spatial_threshold': threshold,
        }, path)
        print(f"Модель сохранена: {path}")

    def load_model(self, path):
        """Загрузка модели"""
        # Совместимая загрузка чекпоинта для разных версий PyTorch
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        except Exception:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        # Грузим state_dict без строгой проверки ключей (совместимость со старыми буферами)
        self.model.load_state_dict(checkpoint.get('model_state_dict', checkpoint), strict=False)
        # Оптимизатор может отсутствовать в сохранённом файле — это не критично для оценки
        if 'optimizer_state_dict' in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            except Exception:
                pass
        # Восстанавливаем вспомогательные объекты
        self.feature_scaler = checkpoint.get('feature_scaler', None)
        self.target_scaler = checkpoint.get('target_scaler', None)
        self.selected_indices_global = checkpoint.get('selected_indices_global', None)

        # Восстановим фиксированную матрицу смежности, если сохранена
        if checkpoint.get('use_fixed_adj', False) and checkpoint.get('fixed_adj', None) is not None:
            try:
                adj = checkpoint['fixed_adj']
                if not isinstance(adj, torch.Tensor):
                    adj = torch.tensor(adj, dtype=torch.float)
                self.model.spatial_gcn.set_fixed_adjacency(adj)
                # Если порог сохранён, восстановим
                if 'spatial_threshold' in checkpoint and checkpoint['spatial_threshold'] is not None:
                    self.model.spatial_gcn.threshold = float(checkpoint['spatial_threshold'])
            except Exception:
                pass
        else:
            # Fallback: если фиксированный граф был внутри model_state_dict старого чекпоинта
            msd = checkpoint.get('model_state_dict', None)
            if isinstance(msd, dict) and ('spatial_gcn.fixed_adj' in msd):
                try:
                    adj = msd['spatial_gcn.fixed_adj']
                    if not isinstance(adj, torch.Tensor):
                        adj = torch.tensor(adj, dtype=torch.float)
                    self.model.spatial_gcn.set_fixed_adjacency(adj)
                except Exception:
                    pass

        print(f"Модель загружена: {path}")

    def plot_training_history(self):
        """Визуализация истории обучения"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.test_losses, label='Test Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('История обучения')
        plt.legend()
        plt.grid(True)
        plt.show()

    def cross_validate(self, base_train_dataset, k_folds=5, feature_scaler=None, target_scaler=None, selected_indices_global=None, save_prefix=None):
        """K-Fold кросс-валидация на тренировочном датасете.
        Если указан save_prefix, сохраняет лучшую модель каждого фолда в `<save_prefix>_fold{i}.pth`.
        """
        print(f"Начало {k_folds}-fold кросс-валидации...")
        sequences = base_train_dataset.sequences  # [N, seq_len, feature_size]
        kf = KFold(n_splits=k_folds, shuffle=True, random_state=getattr(self.config, 'CV_RANDOM_STATE', 42))

        if save_prefix:
            try:
                os.makedirs(os.path.dirname(save_prefix), exist_ok=True)
            except Exception:
                pass

        fold_metrics = []
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(range(len(base_train_dataset)))):
            # Лоадеры фолдов
            fold_train_loader = DataLoader(Subset(base_train_dataset, list(train_idx)), batch_size=self.config.BATCH_SIZE, shuffle=True)
            fold_val_loader = DataLoader(Subset(base_train_dataset, list(val_idx)), batch_size=self.config.BATCH_SIZE, shuffle=False)

            # Корреляционные признаки строим по train части фолда
            train_idx_t = torch.tensor(train_idx, dtype=torch.long)
            fold_train_sequences = sequences[train_idx_t]
            fold_corr_features = fold_train_sequences.reshape(-1, sequences.shape[-1]).float().to(self.device)

            # Новый экземпляр модели и тренера для фолда
            fold_model = type(self.model)(self.config).to(self.device)
            if getattr(self.config, 'FIX_CORR_GRAPH', False):
                adj = fold_model.spatial_gcn.build_spatial_adjacency(fold_corr_features, threshold=self.config.CORRELATION_THRESHOLD)
                fold_model.spatial_gcn.set_fixed_adjacency(adj.to(self.device))

            fold_trainer = Trainer(fold_model, self.config, self.device)
            fold_save_path = (f"{save_prefix}_fold{fold_idx + 1}.pth" if save_prefix else None)
            print(f"Fold {fold_idx + 1}: save_path для тренера: {fold_save_path}")
            preds, targs = fold_trainer.train(
                fold_train_loader, fold_val_loader, fold_corr_features, save_path=fold_save_path,
                feature_scaler=feature_scaler, target_scaler=target_scaler, selected_indices_global=selected_indices_global
            )

            # Денормализация и метрики
            preds_np = preds.copy()
            targs_np = targs.copy()
            if target_scaler is not None:
                preds_np = target_scaler.inverse_transform(preds_np.reshape(-1, 1)).flatten()
                targs_np = target_scaler.inverse_transform(targs_np.reshape(-1, 1)).flatten()
            m = calculate_metrics(targs_np, preds_np)
            print(f"Fold {fold_idx + 1}/{k_folds} | R2: {m['R2']:.4f} | MAE: {m['MAE']:.4f} | RMSE: {m['RMSE']:.4f}")
            fold_metrics.append(m)

        keys = ['R2', 'MAE', 'RMSE']
        mean_metrics = {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys}
        std_metrics = {k: float(np.std([m[k] for m in fold_metrics])) for k in keys}
        print(f"CV итог | R2: {mean_metrics['R2']:.4f} ± {std_metrics['R2']:.4f} | MAE: {mean_metrics['MAE']:.4f} ± {std_metrics['MAE']:.4f} | RMSE: {mean_metrics['RMSE']:.4f} ± {std_metrics['RMSE']:.4f}")
        return fold_metrics, mean_metrics, std_metrics