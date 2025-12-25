import torch
"""
Оценка и визуализация результатов
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from models.utils import calculate_metrics
from tqdm import tqdm


class Evaluator:
    """Класс для оценки модели"""

    def __init__(self, model, device):
        self.model = model
        self.device = device

    def comprehensive_evaluation(self, test_loader, corr_features, target_scaler=None):
        """Комплексная оценка модели"""
        self.model.eval()
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for data, target in tqdm(test_loader, desc="Evaluating", leave=False):
                data, target = data.to(self.device), target.to(self.device)

                output = self.model(data, corr_features)

                all_predictions.extend(output.cpu().numpy())
                all_targets.extend(target.cpu().numpy())

        predictions = np.array(all_predictions)
        targets = np.array(all_targets)

        # Денормализация если передан scaler
        if target_scaler:
            predictions = target_scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()
            targets = target_scaler.inverse_transform(targets.reshape(-1, 1)).flatten()

        # Вычисление метрик
        metrics = calculate_metrics(targets, predictions)

        return predictions, targets, metrics

    def plot_predictions_vs_actual(self, predictions, targets, title="Прогноз vs Факт"):
        """Визуализация прогнозов против реальных значений"""
        plt.figure(figsize=(12, 6))

        plt.subplot(1, 2, 1)
        plt.plot(targets, label='Фактические значения', alpha=0.7)
        plt.plot(predictions, label='Прогнозы', alpha=0.7)
        plt.xlabel('Временные шаги')
        plt.ylabel('Емкость')
        plt.title(f'{title} - Временной ряд')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.scatter(targets, predictions, alpha=0.6)
        plt.plot([targets.min(), targets.max()], [targets.min(), targets.max()], 'r--', lw=2)
        plt.xlabel('Фактические значения')
        plt.ylabel('Прогнозы')
        plt.title(f'{title} - Диаграмма рассеяния')
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    def plot_residuals(self, predictions, targets, title="Остатки модели"):
        """Анализ остатков"""
        residuals = targets - predictions

        plt.figure(figsize=(15, 4))

        plt.subplot(1, 3, 1)
        plt.plot(residuals)
        plt.xlabel('Временные шаги')
        plt.ylabel('Остатки')
        plt.title('Остатки во времени')
        plt.grid(True)

        plt.subplot(1, 3, 2)
        plt.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        plt.xlabel('Остатки')
        plt.ylabel('Частота')
        plt.title('Распределение остатков')
        plt.grid(True)

        plt.subplot(1, 3, 3)
        plt.scatter(predictions, residuals, alpha=0.6)
        plt.xlabel('Прогнозы')
        plt.ylabel('Остатки')
        plt.title('Остатки vs Прогнозы')
        plt.axhline(y=0, color='r', linestyle='--')
        plt.grid(True)

        plt.tight_layout()
        plt.show()

        print(f"Среднее остатков: {np.mean(residuals):.6f}")
        print(f"Стандартное отклонение остатков: {np.std(residuals):.6f}")

    def compare_with_baselines(self, predictions, targets, baseline_predictions=None):
        """Сравнение с baseline моделями"""
        from models.utils import calculate_metrics

        metrics = {}
        metrics['STGBLAM'] = calculate_metrics(targets, predictions)

        # Baseline: простое скользящее среднее
        moving_avg = np.convolve(targets, np.ones(5) / 5, mode='valid')
        moving_avg = np.concatenate([targets[:4], moving_avg])  # Сохраняем размер
        metrics['Moving Average'] = calculate_metrics(targets, moving_avg)

        # Baseline: последнее известное значение
        last_value = np.roll(targets, 1)
        last_value[0] = targets[0]
        metrics['Last Value'] = calculate_metrics(targets, last_value)

        # Вывод результатов
        print("Сравнение с baseline моделями:")
        print("-" * 50)
        for model_name, model_metrics in metrics.items():
            print(f"{model_name:15} | R²: {model_metrics['R2']:6.4f} | "
                  f"MAE: {model_metrics['MAE']:6.4f} | RMSE: {model_metrics['RMSE']:6.4f}")

        return metrics