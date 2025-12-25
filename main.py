"""
Главный скрипт для запуска всего пайплайна
"""
import torch
import numpy as np
import argparse
import os
from config import config
from models.stgblam import STGBLAM
from data_loader import BatteryDataLoader
from train import Trainer
from evaluate import Evaluator


def main():
    """Основная функция"""
    parser = argparse.ArgumentParser(description='STGBLAM Battery Capacity Estimation')
    parser.add_argument('--dataset', type=str, default='NASA', choices=['NASA', 'CALCE', 'LTO'],
                        help='Выбор датасета')
    parser.add_argument('--batteries', nargs='+', default=['B0006', 'B0007', 'B0018', 'B0026', 'B0027', 'B0028', 'B0029', 'B0031', 'B0032', 'B0033', 'B0034', 'B0036', 'B0038', 'B0039', 'B0040', 'B0041', 'B0042', 'B0043', 'B0044', 'B0045', 'B0046', 'B0047', 'B0048', 'B0049', 'B0050', 'B0051', 'B0052', 'B0053', 'B0054', 'B0056'],
                        help='ID аккумуляторов для обучения')
    parser.add_argument('--train', action='store_true', help='Запуск обучения')
    parser.add_argument('--evaluate', action='store_true', help='Запуск оценки')
    parser.add_argument('--model_path', type=str, help='Путь к сохраненной модели')
    parser.add_argument('--fix_corr_graph', action='store_true', help='Фиксировать граф корреляций (строим по train и используем везде)')
    parser.add_argument('--cross_validate', action='store_true', help='Запуск кросс-валидации на train-данных')
    parser.add_argument('--k_folds', type=int, default=5, help='Количество фолдов для кросс-валидации')
    parser.add_argument('--cv_save_models', action='store_true', help='Сохранять модели каждого фолда')

    args = parser.parse_args()

    # Устройство (GPU/CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используется устройство: {device}")

    # Создание папки для сохранения моделей
    os.makedirs(config.MODEL_SAVE_PATH, exist_ok=True)

    # Применяем флаг фиксации корреляционного графа из CLI (если задан)
    if args.fix_corr_graph:
        config.FIX_CORR_GRAPH = True

    # Создание модели
    model = STGBLAM(config).to(device)
    print(f"Модель создана. Параметров: {sum(p.numel() for p in model.parameters()):,}")

    if args.train:
        print("Загрузка данных (обучение)...")
        data_loader = BatteryDataLoader(config)
        dataloaders, feature_scaler, target_scaler, selected_indices_global = data_loader.prepare_data(
            args.dataset, args.batteries
        )

        # Создание корреляционных признаков на основе train
        train_data = dataloaders['train'].dataset.sequences
        train_data_flat = train_data.reshape(-1, train_data.shape[-1])
        corr_features = train_data_flat.float().to(device)

        # Если нужно фиксировать граф корреляций — строим один раз по train и устанавливаем
        if getattr(config, 'FIX_CORR_GRAPH', False):
            adj = model.spatial_gcn.build_spatial_adjacency(corr_features, threshold=config.CORRELATION_THRESHOLD)
            model.spatial_gcn.set_fixed_adjacency(adj.to(device))
            print("Граф корреляций зафиксирован по train-данным.")

        trainer = Trainer(model, config, device)
        save_path = f"{config.MODEL_SAVE_PATH}/stgblam_{args.dataset}_{'_'.join(args.batteries)}.pth"
        predictions, targets = trainer.train(
            dataloaders['train'], dataloaders['test'], corr_features, save_path,
            feature_scaler=feature_scaler, target_scaler=target_scaler, selected_indices_global=selected_indices_global
        )
        trainer.plot_training_history()

    if args.cross_validate:
        print("Загрузка данных (кросс-валидация)...")
        data_loader = BatteryDataLoader(config)
        dataloaders, feature_scaler, target_scaler, selected_indices_global = data_loader.prepare_data(
            args.dataset, args.batteries
        )
        trainer = Trainer(model, config, device)
        cv_prefix = None
        if args.cv_save_models:
            cv_prefix = os.path.join(config.MODEL_SAVE_PATH, 'cv', f"stgblam_cv_{args.dataset}_{'_'.join(args.batteries)}")
        trainer.cross_validate(
            dataloaders['train'].dataset,
            k_folds=args.k_folds,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
            selected_indices_global=selected_indices_global,
            save_prefix=cv_prefix
        )

    if args.evaluate:
        # Загрузка модели
        if args.model_path:
            trainer = Trainer(model, config, device)
            trainer.load_model(args.model_path)
        else:
            args.model_path = f"{config.MODEL_SAVE_PATH}/stgblam_{args.dataset}_{'_'.join(args.batteries)}.pth"
            if os.path.exists(args.model_path):
                trainer = Trainer(model, config, device)
                trainer.load_model(args.model_path)
            else:
                print(f"Модель {args.model_path} не найдена. Запустите обучение сначала.")
                return

        if trainer.feature_scaler is None or trainer.target_scaler is None or trainer.selected_indices_global is None:
            print("Внимание: чекпоинт не содержит скейлеры/индексы признаков. Будут пересчитаны, возможна некорректность оценки.")

        print("Загрузка данных (оценка)...")
        data_loader = BatteryDataLoader(config)
        dataloaders, feature_scaler_eval, target_scaler_eval, selected_indices_eval = data_loader.prepare_data(
            args.dataset, args.batteries,
            feature_scaler=trainer.feature_scaler,
            target_scaler=trainer.target_scaler,
            selected_indices_global=trainer.selected_indices_global,
            eval_only=True
        )

        # Корреляционные признаки строим по test данным (если граф не зафиксирован)
        test_data = dataloaders['test'].dataset.sequences
        test_data_flat = test_data.reshape(-1, test_data.shape[-1])
        corr_features_eval = test_data_flat.float().to(device)

        # Если фиксированный граф уже восстановлен из чекпоинта, SpatialGCN будет его использовать автоматически
        evaluator = Evaluator(model, device)
        predictions, targets, metrics = evaluator.comprehensive_evaluation(
            dataloaders['test'], corr_features_eval, trainer.target_scaler
        )

        # Вывод метрик
        print("\n" + "=" * 50)
        print("РЕЗУЛЬТАТЫ ОЦЕНКИ:")
        print("=" * 50)
        for metric, value in metrics.items():
            print(f"{metric}: {value}")

        # Визуализация
        evaluator.plot_predictions_vs_actual(predictions, targets, f"STGBLAM - {args.dataset}")
        evaluator.plot_residuals(predictions, targets)

        # Сравнение с baseline
        evaluator.compare_with_baselines(predictions, targets)

    print("Программа завершена!")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"Произошла ошибка: {e}")
        print(traceback.format_exc())