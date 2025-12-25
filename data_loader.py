"""
Загрузка и предобработка данных аккумуляторов
"""
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
import scipy.io
import glob
from sklearn.preprocessing import MinMaxScaler


class BatteryDataset(Dataset):
    """Датасет для данных аккумуляторов"""

    def __init__(self, sequences, targets):
        self.sequences = sequences
        self.targets = targets

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class BatteryDataLoader:
    """Загрузчик данных аккумуляторов"""

    def __init__(self, config):
        self.config = config

    def _sanitize(self, s):
        import re
        s = str(s).strip().lower()
        s = re.sub(r"[\s\-\(\)\[\]\{\}/\\]+", "_", s)
        s = re.sub(r"_+", "_", s)
        return s

    def _to_numeric(self, series, errors='coerce'):
        try:
            return pd.to_numeric(series, errors=errors)
        except Exception:
            pass
        if getattr(series, 'dtype', None) == object:
            s = series.astype(str).str.replace(',', '.', regex=False)
            s = s.str.replace(r'[^0-9\.-eE]', '', regex=True)
            return pd.to_numeric(s, errors=errors)
        return pd.to_numeric(series, errors=errors)

    def load_nasa_data(self, battery_id):
        """Загрузка данных NASA"""
        try:
            file_path = os.path.join(self.config.NASA_DATA_PATH, f"{battery_id}.mat")
            print(f"Загрузка файла: {file_path}")
            mat_data = scipy.io.loadmat(file_path, squeeze_me=True)
        except Exception as e:
            print(f"Не удалось загрузить файл {file_path}: {e}")
            return self._generate_synthetic_data(battery_id)

        all_features = []

        try:
            mat_data = scipy.io.loadmat(file_path, squeeze_me=True)
            print(f"Ключи в .mat файле: {list(mat_data.keys())}")

            # Ищем правильный ключ для данных батареи
            battery_key = None
            for key in mat_data.keys():
                if isinstance(mat_data[key], np.ndarray) and hasattr(mat_data[key].dtype, 'names') and 'cycle' in mat_data[key].dtype.names:
                    battery_key = key
                    break
            
            if battery_key is None:
                print(f"Не найден ключ с данными цикла для {battery_id}. Попытка найти 'data'.")
                if 'data' in mat_data:
                    battery_key = 'data'
                else:
                    # Попробуем использовать имя файла как ключ
                    if battery_id in mat_data:
                        battery_key = battery_id
                    else:
                        raise ValueError("Не удалось найти ключ с данными о циклах в .mat файле.")

            print(f"Используется ключ: '{battery_key}'")
            battery_data = mat_data[battery_key]

            # Проверяем, является ли battery_data структурой или массивом структур
            if not hasattr(battery_data, 'dtype') or 'cycle' not in battery_data.dtype.names:
                 raise ValueError(f"Ключ '{battery_key}' не содержит ожидаемую структуру данных с полем 'cycle'.")

            cycles = battery_data['cycle']
            # Робастное разворачивание вложенных структур/объектов
            try:
                if isinstance(cycles, np.ndarray):
                    # Разворачиваем объектные обертки типа [obj] -> obj
                    while getattr(cycles.dtype, 'kind', None) == 'O' and cycles.size == 1:
                        cycles = cycles.item()
                    # Если это структурированный массив, приводим к 1D
                    if hasattr(cycles, 'dtype') and getattr(cycles.dtype, 'names', None):
                        if cycles.ndim == 0:
                            # Один цикл
                            cycles = np.array([cycles])
                        else:
                            cycles = np.ravel(cycles)
                    elif getattr(cycles.dtype, 'kind', None) == 'O':
                        # Плоский список объектов; извлекаем вложенные структурированные элементы
                        flat = []
                        for el in np.atleast_1d(cycles).ravel():
                            if hasattr(el, 'dtype') and getattr(el.dtype, 'names', None):
                                if el.ndim == 0:
                                    flat.append(el.item())
                                else:
                                    flat.extend(np.atleast_1d(el).ravel().tolist())
                            else:
                                flat.append(el)
                        cycles = np.array(flat, dtype=object)
                else:
                    cycles = np.array([cycles])
            except Exception:
                # Фолбэк к прежней логике
                if getattr(cycles, 'ndim', 1) == 0:
                    cycles = np.array([getattr(cycles, 'item', lambda: cycles)()])

            all_features = []
            all_capacities = []

            # Обработка каждого цикла
            print(f"Найдено циклов: {len(cycles)}")
            for i, cycle_data in enumerate(cycles):
                try:
                    print(f"Обработка цикла {i+1}/{len(cycles)}")

                    # Определяем тип цикла
                    cycle_type = cycle_data['type']
                    # Робастное извлечение строки типа цикла
                    if isinstance(cycle_type, np.ndarray):
                        cycle_type = cycle_type.item() if cycle_type.size == 1 else cycle_type.flat[0]
                    cycle_type_str = str(cycle_type).lower()
                    print(f"  Тип цикла: {cycle_type_str}")

                    # Обрабатываем разряд, заряд и импедансные циклы
                    if not any(k in cycle_type_str for k in ('discharge', 'charge', 'impedance')):
                        continue

                    # Извлекаем емкость на уровне цикла
                    capacity_data = None
                    if hasattr(cycle_data, 'dtype') and cycle_data.dtype.names:
                        if 'capacity' in cycle_data.dtype.names:
                            capacity_data = cycle_data['capacity']
                        elif 'Capacity' in cycle_data.dtype.names:
                            capacity_data = cycle_data['Capacity']
                    elif isinstance(cycle_data, dict):
                        capacity_data = cycle_data.get('capacity', cycle_data.get('Capacity'))

                    data = cycle_data['data']

                    # Новая логика для обработки массива массивов
                    if isinstance(data, np.ndarray) and getattr(data.dtype, 'kind', None) == 'O':
                        # Если это объектный массив с единственным элементом, извлечем его
                        if data.size == 1:
                            inner = data.item()
                            # Преобразуем во внутреннюю структуру, если возможно
                            if hasattr(inner, 'dtype') and getattr(inner.dtype, 'names', None):
                                data = inner
                            elif isinstance(inner, dict):
                                data = inner
                            elif isinstance(inner, np.ndarray) and getattr(inner.dtype, 'names', None):
                                data = inner
                            else:
                                print(f"  Неожиданное содержимое object-массива: {type(inner)}. Пропуск.")
                                continue
                        else:
                            # Пытаемся интерпретировать как список вложенных объектов и найти структурированный элемент
                            found_struct = False
                            for elem in np.atleast_1d(data):
                                if hasattr(elem, 'dtype') and getattr(elem.dtype, 'names', None):
                                    names = list(elem.dtype.names)
                                    if any(k in names for k in ['Voltage_measured', 'Current_measured', 'Time']):
                                        data = elem
                                        found_struct = True
                                        break
                            if not found_struct:
                                # Пытаемся интерпретировать как список массивов [V, I, T, ..., Time]
                                try:
                                    voltage = np.ravel(np.concatenate([np.atleast_1d(x) for x in np.atleast_1d(data[0])])).astype(np.float64)
                                    current = np.ravel(np.concatenate([np.atleast_1d(x) for x in np.atleast_1d(data[1])])).astype(np.float64)
                                    # Температура может отсутствовать/быть пустой
                                    try:
                                        temperature = np.ravel(np.concatenate([np.atleast_1d(x) for x in np.atleast_1d(data[2])])).astype(np.float64)
                                    except Exception:
                                        temperature = np.array([])
                                    time = np.ravel(np.concatenate([np.atleast_1d(x) for x in np.atleast_1d(data[-1])])).astype(np.float64)
                                    # Емкость кандидата
                                    try:
                                        cap_candidate = data[4]
                                    except Exception:
                                        cap_candidate = None
                                except Exception:
                                    print(f"  Не удалось извлечь данные из object-массива для цикла {i}. Пропуск.")
                                    continue
                    # Логика для структурированных массивов и словарей
                    if hasattr(data, 'dtype') and getattr(data.dtype, 'names', None):
                        def _to_numeric(arr):
                            if arr is None:
                                return np.array([])
                            arr = np.atleast_1d(arr)
                            if getattr(arr.dtype, 'kind', None) == 'O':
                                try:
                                    arr = np.concatenate([np.atleast_1d(x) for x in arr])
                                except Exception:
                                    try:
                                        arr = np.array([float(x) for x in arr], dtype=np.float64)
                                    except Exception:
                                        return np.array([])
                            return np.ravel(arr).astype(np.float64, copy=False)

                        voltage = _to_numeric(data['Voltage_measured']) if 'Voltage_measured' in data.dtype.names else np.array([])
                        current = _to_numeric(data['Current_measured']) if 'Current_measured' in data.dtype.names else np.array([])
                        temperature = _to_numeric(data['Temperature_measured']) if 'Temperature_measured' in data.dtype.names else np.array([])
                        time = _to_numeric(data['Time']) if 'Time' in data.dtype.names else np.array([])

                        # Фолбэк: емкость внутри data, если нет на уровне цикла
                        if capacity_data is None:
                            if 'Capacity' in data.dtype.names:
                                capacity_data = data['Capacity']
                            elif 'capacity' in data.dtype.names:
                                capacity_data = data['capacity']
                    elif isinstance(data, dict):
                        capacity_data = capacity_data or data.get('Capacity', data.get('capacity'))
                        def _safe_arr(x):
                            if x is None:
                                return np.array([])
                            try:
                                return np.ravel(np.concatenate([np.atleast_1d(y) for y in np.atleast_1d(x)])).astype(np.float64)
                            except Exception:
                                try:
                                    return np.ravel(np.asarray(x, dtype=np.float64))
                                except Exception:
                                    return np.array([])
                        voltage = _safe_arr(data.get('Voltage_measured', data.get('voltage')))
                        current = _safe_arr(data.get('Current_measured', data.get('current')))
                        temperature = _safe_arr(data.get('Temperature_measured', data.get('temperature')))
                        time = _safe_arr(data.get('Time', data.get('time')))
                    else:
                        print(f"  Неизвестный тип данных для 'data': {type(data)}. Пропуск цикла.")
                        continue

                    # Проверка на пустые массивы (температура допускается пустой)
                    if any(x.size == 0 for x in [voltage, current, time]):
                        print("  Пропуск цикла: voltage/current/time пустые.")
                        continue

                    # Получение/оценка емкости
                    capacity_val = np.nan
                    if capacity_data is not None:
                        try:
                            cap_arr = np.atleast_1d(capacity_data)
                            if getattr(cap_arr, 'dtype', None) == object:
                                flat = []
                                for x in cap_arr.ravel():
                                    try:
                                        flat.extend(np.atleast_1d(np.array(x, dtype=np.float64)).ravel().tolist())
                                    except Exception:
                                        try:
                                            flat.append(float(x))
                                        except Exception:
                                            pass
                                cap_arr = np.array(flat, dtype=np.float64)
                            else:
                                cap_arr = cap_arr.astype(np.float64)
                            capacity_val = float(cap_arr[0]) if cap_arr.size > 0 else np.nan
                        except Exception:
                            capacity_val = np.nan

                    if not np.isfinite(capacity_val) or capacity_val <= 0:
                        # Пытаемся оценить по I(t): интеграл тока по времени
                        try:
                            if len(time) > 1 and len(current) == len(time):
                                discharge_mask = current < 0
                                if np.any(discharge_mask):
                                    capacity_val = np.abs(np.trapz(current[discharge_mask], time[discharge_mask])) / 3600.0
                                else:
                                    capacity_val = np.abs(np.trapz(current, time)) / 3600.0
                        except Exception:
                            capacity_val = np.nan

                    if not np.isfinite(capacity_val) or capacity_val <= 0:
                        print("  Пропуск цикла: емкость невалидна.")
                        continue

                    # Извлечение признаков (используем корректную сигнатуру: time третьим аргументом)
                    print(f"  Типы перед extract_health_indicators: voltage={type(voltage)}, current={type(current)}, temperature={type(temperature)}, time={type(time)}")
                    features = self.extract_health_indicators(voltage, current, time, temperature if temperature.size > 0 else None)
                    
                    # Получение емкости
                    capacity = float(capacity_val)

                    print(f"  Извлеченные признаки: {features}")
                    print(f"  Емкость: {capacity}")

                    # Добавляем, только если есть валидная емкость
                    if features is not None and not np.isnan(np.fromiter(features.values(), dtype=np.float64)).any():
                         if not np.isnan(capacity):
                            all_features.append(list(features.values()))
                            all_capacities.append(capacity)

                except Exception as e:
                    print(f"Ошибка при обработке цикла {i+1}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            if not all_features:
                print(f"Не удалось извлечь данные для {battery_id}. Используется синтетический набор данных.")
                return self._generate_synthetic_data(battery_id)

            return np.array(all_features), np.array(all_capacities)

        except FileNotFoundError:
            print(f"Файл не найден для {battery_id}. Используется синтетический набор данных.")
            return self._generate_synthetic_data(battery_id)
        except Exception as e:
            print(f"Ошибка при загрузке данных для {battery_id}: {e}. Используется синтетический набор данных.")
            import traceback
            traceback.print_exc()
            return self._generate_synthetic_data(battery_id)

    def load_calce_data(self, battery_id):
        """
        Загрузка реальных данных CALCE из Excel файлов с учетом вашей структуры
        """
        try:
            # Поиск всех Excel файлов для данной батареи
            calce_pattern = f"data/calce/{battery_id}/{battery_id}_*.xlsx"
            data_files = glob.glob(calce_pattern)

            if not data_files:
                print(f"Файлы данных CALCE для {battery_id} не найдены. Использую синтетические данные.")
                return self._generate_synthetic_data(battery_id)

            print(f"Найдено {len(data_files)} файлов для батареи {battery_id}")

            all_cycles_data = []
            all_capacity_data = []

            for file_path in data_files:
                try:
                    print(f"Обработка файла: {os.path.basename(file_path)}")
                    xls = pd.ExcelFile(file_path)
                    sheet_ok = False
                    for sheet in xls.sheet_names:
                        try:
                            # Попытка чтения с заголовком в первой строке
                            df = pd.read_excel(xls, sheet_name=sheet, header=0)
                            # Отладочный вывод после первой попытки чтения
                            print(f"  После header=0, столбцы: {list(df.columns)}")

                            # Проверяем, найдены ли обязательные столбцы с учетом синонимов
                            current_cols_norm = {self._sanitize(c): c for c in df.columns}
                            
                            syn = {
                                'Cycle_Index': ['Cycle_Index', 'Cycle', 'cycle', 'цикл', 'Номер_цикла'],
                                'Current(A)': ['Current(A)', 'Current', 'current', 'ток', 'Ток(А)'],
                                'Voltage(V)': ['Voltage(V)', 'Voltage', 'voltage', 'напряжение', 'Напряжение(В)'],
                                'Charge_Capacity(Ah)': ['Charge_Capacity(Ah)', 'Charge_Capacity', 'charge_capacity', 'емкость_заряда', 'Емкость_заряда(Ач)'],
                                'Discharge_Capacity(Ah)': ['Discharge_Capacity(Ah)', 'Discharge_Capacity', 'discharge_capacity', 'емкость_разряда', 'Емкость_разряда(Ач)'],
                                'Time': ['Test_Time(s)', 'Time', 'time', 'время', 'Время(с)'],
                                'Step_Index': ['Step_Index', 'Step', 'step', 'шаг', 'Номер_шага'],
                                'Date_Time': ['Date_Time', 'Date', 'Time', 'datetime', 'Дата_Время'],
                                'Internal_Resistance(Ohm)': ['Internal_Resistance(Ohm)', 'Internal_Resistance', 'IR', 'сопротивление', 'Внутреннее_сопротивление(Ом)']
                            }

                            required_found_count = 0
                            for req_key in ['Cycle_Index', 'Current(A)', 'Voltage(V)']:
                                for syn_val in syn[req_key]:
                                    if self._sanitize(syn_val) in current_cols_norm:
                                        required_found_count += 1
                                        break # Found one synonym for this required key, move to next required key
                            
                            initial_cols_found = (required_found_count == len(['Cycle_Index', 'Current(A)', 'Voltage(V)']))

                            if not initial_cols_found:
                                print("  Обязательные столбцы не найдены с header=0, пробуем header=None и эвристику.")
                                # Если не найдены, читаем без заголовка и используем эвристику
                                df = pd.read_excel(xls, sheet_name=sheet, header=None)
                                print(f"  После header=None, столбцы: {list(df.columns)}")
                        except Exception as e:
                            print(f"Ошибка чтения листа '{sheet}' в {file_path}: {e}")
                            continue

                        # Обработка данных CALCE с вашей структурой
                        cycles_data, capacity_data = self._process_calce_structured_data(df, file_path)
                        if cycles_data:
                            all_cycles_data.extend(cycles_data)
                            all_capacity_data.extend(capacity_data)
                            sheet_ok = True

                    if not sheet_ok:
                        print(f"Отсутствуют необходимые столбцы в файле {file_path} во всех листах")

                except Exception as e:
                    print(f"Ошибка обработки файла {file_path}: {e}")
                    continue

            if not all_cycles_data:
                print(f"Не удалось обработать данные CALCE для {battery_id}")
                return self._generate_synthetic_data(battery_id)

            features = np.array(all_cycles_data)
            capacity = np.array(all_capacity_data)

            print(f"Успешно загружено {len(features)} циклов для CALCE батареи {battery_id}")
            return features, capacity

        except Exception as e:
            print(f"Ошибка загрузки CALCE данных {battery_id}: {e}")
            return self._generate_synthetic_data(battery_id)

    def _process_calce_structured_data(self, df, file_path):
        """
        Обработка структурированных данных CALCE с вашими столбцами
        """
        cycles_data = []
        capacity_data = []

        try:
            # Проверяем наличие необходимых столбцов
            # Нормализация имен столбцов (убираем пробелы/скобки, приводим к нижнему регистру)




            # Расплющиваем MultiIndex, если он есть
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = ['_'.join([str(x) for x in tup]).strip() for tup in df.columns]

            # ДЕБАГ: Вывод информации о реальных столбцах в файле
            print(f"ДЕБАГ CALCE файл {file_path}:")
            print(f"  Реальные столбцы: {list(df.columns)}")
            print(f"  Первые 3 строки:")
            print(df.head(3))
            
            cols_norm = {self._sanitize(c): c for c in df.columns}

            def _find_col(synonyms, lookup=None, sanitize_func=None):
                sanitize_func = sanitize_func or self._sanitize
                lookup = lookup or cols_norm
                
                # Точное совпадение
                for syn in synonyms:
                    syn_n = sanitize_func(syn)
                    if syn_n in lookup:
                        return lookup[syn_n]
                
                # Если столбцы числовые (случай header=None), пробуем найти по содержимому
                if all(isinstance(col, (int, np.integer)) for col in df.columns):
                    for syn in synonyms:
                        syn_n = sanitize_func(syn)
                        for col_idx in df.columns:
                            # Проверяем первые несколько строк на совпадение с синонимом
                            try:
                                col_values = df[col_idx].head(10).astype(str)
                                if any(syn_n in sanitize_func(str(val)) for val in col_values.dropna().values):
                                    return col_idx
                            except Exception:
                                continue
                
                # Поиск по подстроке
                for syn in synonyms:
                    syn_n = sanitize_func(syn)
                    for n, orig in lookup.items():
                        if syn_n in n or n in syn_n:  # Проверяем оба направления
                            return orig
                
                # Дополнительная эвристика для Current и Voltage
                if any('current' in sanitize_func(syn) for syn in synonyms):
                    # Ищем столбец с типичными значениями тока
                    for col in df.columns:
                        try:
                            values = self._to_numeric(df[col]).dropna()
                            if len(values) > 10:
                                mean_abs = np.abs(values).mean()
                                if 0.001 < mean_abs < 100:  # Типичный диапазон значений тока
                                    return col
                        except Exception:
                            continue
                
                elif any('voltage' in sanitize_func(syn) for syn in synonyms):
                    # Ищем столбец с типичными значениями напряжения
                    for col in df.columns:
                        try:
                            values = self._to_numeric(df[col]).dropna()
                            if len(values) > 10:
                                mean = values.mean()
                                if 2.0 < mean < 4.5:  # Типичный диапазон напряжения Li-ion
                                    return col
                        except Exception:
                            continue
                
                return None

            # Синонимы ключевых столбцов
            syn = {
                'Cycle_Index': ['Cycle_Index', 'Cycle Index', 'Cycle', 'Cycle_No', 'Cycle_Number', 'CycleID', 'Cycle_Idx', 'Index'],
                'Current(A)': ['Current(A)', 'Current', 'Current_A', 'Curr', 'Current (A)', 'I(A)', 'I_A', 'Current_mA', 'Discharge_Current', 'Charge_Current'],
                'Voltage(V)': ['Voltage(V)', 'Voltage', 'Volt', 'Cell_Voltage', 'Voltage (V)', 'Vcell', 'Cell Volt', 'Voltage_mV'],
                'Discharge_Capacity(Ah)': ['Discharge_Capacity(Ah)', 'Discharge_Capacity', 'Capacity_Discharge', 'D_Capacity', 'Discharge_Capacity_Ah', 'Capacity(Ah)', 'Discharge Capacity (Ah)'],
                'Test_Time(s)': ['Test_Time(s)', 'Time', 'Test_Time', 'Time_s', 'Test Time (s)', 'Total_Time', 'TestTime_s'],
                'Step_Time(s)': ['Step_Time(s)', 'Step_Time', 'Step_Time_s', 'Step Time (s)', 'StepTime', 'Step_Time_sec'],
                'AC_Impedance(Ohm)': ['AC_Impedance(Ohm)', 'Impedance', 'AC_Impedance'],
                'Internal_Resistance(Ohm)': ['Internal_Resistance(Ohm)', 'Resistance', 'Internal_Resistance'],
                'Charge_Capacity(Ah)': ['Charge_Capacity(Ah)', 'Charge_Capacity', 'Capacity_Charge', 'Charge Capacity (Ah)'],
                'Charge_Energy(Wh)': ['Charge_Energy(Wh)', 'Charge_Energy'],
                'Discharge_Energy(Wh)': ['Discharge_Energy(Wh)', 'Discharge_Energy']
            }

            # Пытаемся найти и переименовать столбцы по синонимам
            required = ['Cycle_Index', 'Current(A)', 'Voltage(V)']
            for key, synonyms in syn.items():
                found_orig = _find_col(synonyms, sanitize_func=self._sanitize)
                if found_orig:
                    df.rename(columns={found_orig: key}, inplace=True)
                    cols_norm[self._sanitize(key)] = key  # обновим карту

            # Если обязательные колонки отсутствуют, пробуем авто-детект заголовка на первых строках
            missing = [key for key in required if key not in df.columns]
            if missing:
                header_fixed = False
                max_rows = min(40, len(df))
                for i in range(max_rows):
                    row_vals = [str(v) for v in df.iloc[i].values]
                    row_lookup = {self._sanitize(v): v for v in row_vals}
                    found_map = {}
                    found_required = 0
                    for key, synonyms in syn.items():
                        orig = _find_col(synonyms, lookup=row_lookup)
                        if orig:
                            found_map[orig] = key
                            if key in required:
                                found_required += 1
                    if found_required >= 2:  # нашли как минимум 2 обязательных
                        df.columns = [row_lookup.get(self._sanitize(v), str(v)) for v in row_vals]
                        df = df.iloc[i+1:].reset_index(drop=True)
                        cols_norm = {self._sanitize(c): c for c in df.columns}
                        # Переименуем по найденной карте
                        for orig, key in found_map.items():
                            if orig in df.columns:
                                df.rename(columns={orig: key}, inplace=True)
                        header_fixed = True
                        break

                if header_fixed:
                    # Повторная попытка по синонимам
                    for key, synonyms in syn.items():
                        if key not in df.columns:
                            found_orig = _find_col(synonyms)
                            if found_orig:
                                df.rename(columns={found_orig: key}, inplace=True)

                # После всех попыток — восстановление Cycle_Index эвристически
                missing = [key for key in required if key not in df.columns]
                if 'Cycle_Index' in missing:
                    time_col = 'Test_Time(s)' if 'Test_Time(s)' in df.columns else ('Step_Time(s)' if 'Step_Time(s)' in df.columns else None)
                    if time_col is not None:
                        t = self._to_numeric(df[time_col], errors='coerce').values
                        t = pd.Series(t).ffill().bfill().values
                        diffs = np.diff(t, prepend=t[0])
                        resets = diffs < 0
                        cycle_ids = np.cumsum(resets).astype(int)
                        df['Cycle_Index'] = cycle_ids
                        if 'Cycle_Index' in missing:
                            missing.remove('Cycle_Index')

                # Попытка эвристически найти Current(A) и Voltage(V) до финальной проверки
                if 'Current(A)' not in df.columns:
                    got = False
                    for name in df.columns:
                        sname = self._sanitize(name)
                        if any(c in sname for c in ['current', 'curr', 'discharge_current', 'charge_current', 'i_a', 'current_ma']):
                            df.rename(columns={name: 'Current(A)'}, inplace=True)
                            got = True
                            break
                    if not got:
                        best = None
                        best_std = -1
                        for name in df.columns:
                            try:
                                col = self._to_numeric(df[name]).values
                            except Exception:
                                continue
                            finite = np.isfinite(col)
                            if np.sum(finite) < max(10, int(0.5*len(col))):
                                continue
                            v = col[finite]
                            # отфильтруем очевидные напряжения и температуры по диапазону
                            if np.min(v) < -200 or np.max(v) > 200:
                                continue
                            std = np.std(v)
                            if std > best_std:
                                best_std = std
                                best = name
                        if best is not None:
                            df.rename(columns={best: 'Current(A)'}, inplace=True)

                if 'Voltage(V)' not in df.columns:
                    got = False
                    for name in df.columns:
                        sname = self._sanitize(name)
                        if any(c in sname for c in ['voltage', 'volt', 'cell_voltage', 'vcell', 'voltage_mv']):
                            df.rename(columns={name: 'Voltage(V)'}, inplace=True)
                            got = True
                            break
                    if not got:
                        best = None
                        best_std = -1
                        for name in df.columns:
                            try:
                                col = self._to_numeric(df[name]).values
                            except Exception:
                                continue
                            finite = np.isfinite(col)
                            if np.sum(finite) < max(10, int(0.5*len(col))):
                                continue
                            v = col[finite]
                            if np.min(v) < 0 or np.max(v) > 8:
                                continue
                            std = np.std(v)
                            if std > best_std:
                                best_std = std
                                best = name
                        if best is not None:
                            df.rename(columns={best: 'Voltage(V)'}, inplace=True)
                        else:
                            # Фолбэк: напряжение в милливольтах (mV). Ищем подходящий столбец и конвертируем в Вольты.
                            mv_best = None
                            mv_best_std = -1
                            for name in df.columns:
                                sname = self._sanitize(name)
                                if any(c in sname for c in ['mv', 'millivolt', 'milli_volt', 'voltage_mv']):
                                    try:
                                        col = self._to_numeric(df[name]).values
                                    except Exception:
                                        continue
                                    finite = np.isfinite(col)
                                    if np.sum(finite) < max(10, int(0.5*len(col))):
                                        continue
                                    v = col[finite]
                                    # типичный диапазон милливольт
                                    if np.min(v) < 0 or np.max(v) > 10000:
                                        continue
                                    std = np.std(v)
                                    if std > mv_best_std:
                                        mv_best_std = std
                                        mv_best = name
                            if mv_best is not None:
                                df['Voltage(V)'] = self._to_numeric(df[mv_best]) / 1000.0

                # Обеспечим наличие Cycle_Index даже при отсутствии явной колок
                if 'Cycle_Index' not in df.columns:
                    df['Cycle_Index'] = 0

                # Предварительная проверка обязательных (только ток и напряжение) — без раннего выхода
                final_required = ['Current(A)', 'Voltage(V)']
                missing = [key for key in final_required if key not in df.columns]
                if missing:
                    print(f"Предупреждение: не найдены столбцы {', '.join(missing)} в {file_path} — применяю дополнительные эвристики.")

            # Дополнительные эвристики для Current/Voltage, если они не найдены
            def _pick_numeric_col(candidates, sanitize_func, to_numeric_func, range_min=None, range_max=None):
                # по имени
                for name in df.columns:
                    sname = sanitize_func(name)
                    if any(c in sname for c in candidates):
                        try:
                            _ = to_numeric_func(df[name])
                            return name
                        except Exception:
                            continue
                # по диапазону и std
                best = None
                best_std = -1
                for name in df.columns:
                    try:
                        col = to_numeric_func(df[name]).values
                    except Exception:
                        continue
                    finite = np.isfinite(col)
                    if np.sum(finite) < max(10, int(0.5*len(col))):
                        continue
                    v = col[finite]
                    if range_min is not None and range_max is not None:
                        if np.min(v) < range_min or np.max(v) > range_max:
                            continue
                    std = np.std(v)
                    if std > best_std:
                        best_std = std
                        best = name
                return best

            if 'Current(A)' not in df.columns:
                cand = _pick_numeric_col(['current', 'curr', 'discharge_current', 'charge_current', 'i', 'amps', 'ampere', 'current_ma'], self._sanitize, self._to_numeric, -200, 200)
                if cand:
                    df.rename(columns={cand: 'Current(A)'}, inplace=True)
            if 'Voltage(V)' not in df.columns:
                cand = _pick_numeric_col(['voltage', 'volt', 'cell_voltage', 'vcell', 'voltage_mv', 'mv', 'v'], self._sanitize, self._to_numeric, 0, 8)
                if cand:
                    df.rename(columns={cand: 'Voltage(V)'}, inplace=True)
                else:
                    cand_mv = _pick_numeric_col(['mv', 'millivolt', 'milli_volt', 'voltage_mv'], self._sanitize, self._to_numeric, 200, 10000)
                    if cand_mv:
                        df['Voltage(V)'] = self._to_numeric(df[cand_mv]) / 1000.0

            # Повторная финальная проверка после фолбэков
            final_required = ['Current(A)', 'Voltage(V)']
            missing = [key for key in final_required if key not in df.columns]
            if missing:
                print(f"Отсутствуют необходимые столбцы в файле {file_path} после фолбэков: {', '.join(missing)}")
                return None, None

            # Discharge_Capacity(Ah) не обязателен — восстановим позже по току/времени, если отсутствует

            # Группируем данные по циклам
            unique_cycles = df['Cycle_Index'].unique()

            for cycle_idx in unique_cycles:
                try:
                    cycle_data = df[df['Cycle_Index'] == cycle_idx]

                    if len(cycle_data) == 0:
                        continue

                    # Предварительно инициализируем time, чтобы избежать NameError
                    time = np.arange(len(cycle_data))

                    # Извлекаем сырые данные для Health Indicators (принудительно приводим к числам)
                    voltage = self._to_numeric(cycle_data['Voltage(V)']).values
                    current = self._to_numeric(cycle_data['Current(A)']).values

                    # Нормализуем время в секундах
                    if 'Test_Time(s)' in cycle_data.columns:
                        ts = cycle_data['Test_Time(s)']
                        try:
                            if np.issubdtype(ts.dtype, np.datetime64):
                                tdt = pd.to_datetime(ts, errors='coerce')
                                time = (tdt - tdt.iloc[0]).dt.total_seconds().fillna(0).values
                            else:
                                time = pd.to_numeric(ts, errors='coerce').fillna(0).values
                        except Exception:
                            # Попытка через datetime для объектов
                            try:
                                tdt = pd.to_datetime(ts, errors='coerce')
                                time = (tdt - tdt.iloc[0]).dt.total_seconds().fillna(0).values
                            except Exception:
                                time = pd.to_numeric(ts, errors='coerce').fillna(0).values
                    elif 'Step_Time(s)' in cycle_data.columns:
                        # Попытка использовать Step_Time(s) как монотонную шкалу времени
                        st = cycle_data['Step_Time(s)']
                        try:
                            time = pd.to_numeric(st, errors='coerce').fillna(0).values
                        except Exception:
                            try:
                                sdt = pd.to_datetime(st, errors='coerce')
                                time = (sdt - sdt.iloc[0]).dt.total_seconds().fillna(0).values
                            except Exception:
                                time = np.arange(len(voltage))
                    else:
                        time = np.arange(len(voltage))

                    # Емкость разряда (макс. значение); фолбэк: Charge_Capacity или интеграл тока
                    if 'Discharge_Capacity(Ah)' in cycle_data.columns:
                        discharge_capacity = cycle_data['Discharge_Capacity(Ah)'].max()
                    elif 'Charge_Capacity(Ah)' in cycle_data.columns:
                        discharge_capacity = cycle_data['Charge_Capacity(Ah)'].max()
                    else:
                        try:
                            if len(time) > 1:
                                dmask = current < 0
                                if np.any(dmask):
                                    discharge_capacity = np.abs(np.trapz(current[dmask], time[dmask])) / 3600.0
                                else:
                                    discharge_capacity = np.abs(np.trapz(current, time)) / 3600.0
                            else:
                                discharge_capacity = float(np.nan)
                        except Exception:
                            discharge_capacity = float(np.nan)

                    # Извлекаем Health Indicators
                    his = self._extract_calce_health_indicators(cycle_data, voltage, current, time)
                    cycles_data.append(list(his.values()))
                    capacity_data.append(discharge_capacity)

                except Exception as e:
                    print(f"Ошибка обработки цикла {cycle_idx} в файле {file_path}: {e}")
                    continue

            return cycles_data, capacity_data

        except Exception as e:
            print(f"Ошибка обработки CALCE файла {file_path}: {e}")
            return None, None

    def _extract_calce_health_indicators(self, cycle_data, voltage, current, time):
        """
        Извлечение Health Indicators для CALCE данных с учетом ваших столбцов
        """
        HIs = {}

        # Проверка на пустые данные
        if len(voltage) == 0 or len(current) == 0:
            return {f'HI_{i}': 0.0 for i in range(13)}

        # Разделяем на заряд и разряд по знаку тока
        charge_mask = current > 0
        discharge_mask = current < 0

        # Напряжение (Voltage related)
        HIs['CCV_mean'] = np.mean(voltage[charge_mask]) if np.any(charge_mask) else np.mean(voltage)
        HIs['CCV_std'] = np.std(voltage[charge_mask]) if np.any(charge_mask) else np.std(voltage)
        HIs['CDV_mean'] = np.mean(voltage[discharge_mask]) if np.any(discharge_mask) else np.mean(voltage)
        HIs['CDV_std'] = np.std(voltage[discharge_mask]) if np.any(discharge_mask) else np.std(voltage)

        # Ток (Current related)
        HIs['CVI_mean'] = np.mean(current[charge_mask]) if np.any(charge_mask) else np.mean(current)
        HIs['CVI_std'] = np.std(current[charge_mask]) if np.any(charge_mask) else np.std(current)

        # Площадь под кривой тока (интеграл)
        HIs['CVS'] = np.trapz(np.abs(current), time) if len(time) > 1 else np.sum(np.abs(current))

        # Время (Time related)
        if 'Step_Time(s)' in cycle_data.columns:
            charge_time = cycle_data.loc[charge_mask, 'Step_Time(s)'].sum() if np.any(charge_mask) else 0
            discharge_time = cycle_data.loc[discharge_mask, 'Step_Time(s)'].sum() if np.any(discharge_mask) else 0
        else:
            charge_time = len(voltage[charge_mask]) if np.any(charge_mask) else 0
            discharge_time = len(voltage[discharge_mask]) if np.any(discharge_mask) else 0

        HIs['CCT'] = charge_time  # Constant Current Charging Time
        HIs['CVT'] = discharge_time  # Constant Voltage Time (discharge)

        if 'Test_Time(s)' in cycle_data.columns:
            total_time = cycle_data['Test_Time(s)'].max() - cycle_data['Test_Time(s)'].min()
        else:
            total_time = time[-1] - time[0] if len(time) > 1 else len(time)

        HIs['DT'] = total_time  # Discharge Time

        # Время до падения тока до определенного значения (аналогично CMT)
        if np.any(charge_mask):
            charge_current = current[charge_mask]
            if len(charge_current) > 10:  # Есть достаточное количество точек
                # Время когда ток падает ниже 10% от максимального
                threshold = 0.1 * np.max(np.abs(charge_current))
                low_current_indices = np.where(np.abs(charge_current) < threshold)[0]
                HIs['CMT'] = low_current_indices[0] if len(low_current_indices) > 0 else len(charge_current)
            else:
                HIs['CMT'] = len(charge_current)
        else:
            HIs['CMT'] = 0

        # Время до максимальной температуры
        if 'AC_Impedance(Ohm)' in cycle_data.columns:
            impedance = cycle_data['AC_Impedance(Ohm)'].values
            if len(impedance) > 0:
                max_imp_idx = np.argmax(impedance)
                HIs['TT'] = time[max_imp_idx] if len(time) > max_imp_idx else 0
            else:
                HIs['TT'] = 0
        else:
            HIs['TT'] = 0

        # Батарея (Battery related) - внутреннее сопротивление
        if 'Internal_Resistance(Ohm)' in cycle_data.columns:
            resistance = cycle_data['Internal_Resistance(Ohm)'].values
            HIs['R'] = np.mean(resistance) if len(resistance) > 0 else 0.1
        else:
            # Оцениваем сопротивление по закону Ома
            current_mean = np.mean(np.abs(current))
            HIs['R'] = np.mean(voltage) / current_mean if current_mean != 0 else 0.1

        # Дополнительные признаки для получения 13 HIs
        HIs['voltage_range'] = np.max(voltage) - np.min(voltage)
        HIs['current_range'] = np.max(current) - np.min(current)
        HIs['dVdt_mean'] = np.mean(np.abs(np.diff(voltage))) if len(voltage) > 1 else 0

        # Емкостные характеристики
        if 'Charge_Capacity(Ah)' in cycle_data.columns:
            HIs['charge_capacity'] = cycle_data['Charge_Capacity(Ah)'].max()
        else:
            HIs['charge_capacity'] = HIs['CVS'] / 3600  # Примерное преобразование

        if 'Discharge_Capacity(Ah)' in cycle_data.columns:
            HIs['discharge_capacity'] = cycle_data['Discharge_Capacity(Ah)'].max()
        else:
            HIs['discharge_capacity'] = HIs['CVS'] / 3600

        # Энергетические характеристики
        if 'Charge_Energy(Wh)' in cycle_data.columns:
            HIs['charge_energy'] = cycle_data['Charge_Energy(Wh)'].max()
        else:
            HIs['charge_energy'] = HIs['charge_capacity'] * np.mean(voltage)

        if 'Discharge_Energy(Wh)' in cycle_data.columns:
            HIs['discharge_energy'] = cycle_data['Discharge_Energy(Wh)'].max()
        else:
            HIs['discharge_energy'] = HIs['discharge_capacity'] * np.mean(voltage)

        return HIs

    def extract_health_indicators(self, voltage, current, time, temperature=None):
        """
        Общая функция извлечения Health Indicators (для NASA данных)
        Возвращает 13 устойчивых числовых признаков.
        """
        # Защита от пустых входов
        if len(voltage) == 0 or len(current) == 0 or len(time) == 0:
            return {
                'v_mean': 0.0, 'v_std': 0.0, 'i_mean': 0.0, 'i_std': 0.0,
                'v_peak': 0.0, 'v_rms': 0.0, 'crest_factor': 0.0, 'form_factor': 0.0,
                'dVdt_mean': 0.0, 'voltage_range': 0.0, 'time_duration': 0.0,
                'time_len': 0.0, 'CVS': 0.0
            }

        # Базовые статистики
        v_mean = float(np.mean(voltage))
        v_std = float(np.std(voltage))
        i_mean = float(np.mean(current))
        i_std = float(np.std(current))

        # Доп. признаки напряжения
        v_peak = float(np.max(voltage))
        v_rms = float(np.sqrt(np.mean(np.square(voltage))))
        crest_factor = float(v_peak / v_rms) if v_rms != 0 else 0.0
        form_factor = float(v_rms / v_mean) if v_mean != 0 else 0.0
        dVdt_mean = float(np.mean(np.abs(np.diff(voltage)))) if len(voltage) > 1 else 0.0
        voltage_range = float(np.max(voltage) - np.min(voltage))

        # Временные и токовые интегралы
        time_duration = float(time[-1] - time[0]) if len(time) > 1 else 0.0
        time_len = int(len(time))
        CVS = float(np.trapz(np.abs(current), time)) if len(time) > 1 else float(np.sum(np.abs(current)))

        # Температура не влияет на эти 13 HIs, но можно расширить при необходимости
        return {
            'v_mean': v_mean,
            'v_std': v_std,
            'i_mean': i_mean,
            'i_std': i_std,
            'v_peak': v_peak,
            'v_rms': v_rms,
            'crest_factor': crest_factor,
            'form_factor': form_factor,
            'dVdt_mean': dVdt_mean,
            'voltage_range': voltage_range,
            'time_duration': time_duration,
            'time_len': float(time_len),
            'CVS': CVS
        }



    def _generate_synthetic_data(self, battery_id):
        """
        Генерация синтетических данных для тестирования
        """
        print(f"Генерация синтетических данных для {battery_id}")

        if 'B000' in battery_id:  # NASA батареи
            num_cycles = 168
            initial_capacity = 2.0
            final_capacity = 1.4
        elif 'CS2' in battery_id:  # CALCE батареи
            num_cycles = 900
            initial_capacity = 1.1
            final_capacity = 0.8
        else:  # LTO батарея
            num_cycles = 800
            initial_capacity = 18.44
            final_capacity = 18.44 * 0.84

        num_features = 13

        # Синтетические признаки с реалистичной деградацией
        features = np.random.randn(num_cycles, num_features)

        # Добавляем тренд деградации к признакам
        for i in range(num_features):
            trend = np.linspace(0, 0.5 * (i + 1), num_cycles)
            features[:, i] += trend + np.random.normal(0, 0.1, num_cycles)

        # Емкость с реалистичной деградацией
        x = np.linspace(0, 1, num_cycles)
        capacity = initial_capacity + (final_capacity - initial_capacity) * x**1.5
        capacity += np.random.normal(0, 0.02, num_cycles)

        return features, capacity

    def prepare_data(self, dataset_name, battery_ids, feature_scaler=None, target_scaler=None, selected_indices_global=None, eval_only=False):
        """
        Подготовка данных для обучения/оценки.
        - eval_only=True: не делает train/test split, возвращает только test_loader.
        - Можно передать внешние скейлеры и глобальные индексы признаков.
        """
        from models.utils import create_sequences, select_top_features

        all_sequences = []
        all_targets = []

        # Сбор сырых данных для глобального масштабирования
        raw_features_list = []
        raw_capacity_list = []
        battery_data = []

        for battery_id in battery_ids:
            # Загрузка данных
            if dataset_name.upper() == 'NASA':
                features, capacity = self.load_nasa_data(battery_id)
            elif dataset_name.upper() == 'CALCE':
                features, capacity = self.load_calce_data(battery_id)
            elif dataset_name.upper() == 'LTO':
                features, capacity = self._generate_synthetic_data(battery_id)
            else:
                raise ValueError(f"Неизвестный датасет: {dataset_name}")

            # Проверка качества данных
            if len(features) == 0 or len(capacity) == 0:
                print(f"Предупреждение: нет данных для {battery_id}. Пропускаем.")
                continue

            battery_data.append((features, capacity, battery_id))
            raw_features_list.append(features)
            raw_capacity_list.append(capacity)

        if len(battery_data) == 0:
            raise ValueError("Не удалось загрузить данные ни для одной батареи")

        # Глобальные скейлеры: используем переданные или обучаем на объединённых данных ТОЛЬКО по train-части
        if feature_scaler is None:
            feature_scaler = MinMaxScaler()
            train_feats = []
            for features, _, _ in battery_data:
                split_idx_b = int(len(features) * self.config.TRAIN_TEST_SPLIT)
                train_feats.append(features[:split_idx_b])
            feature_scaler.fit(np.vstack(train_feats))
        if target_scaler is None:
            target_scaler = MinMaxScaler()
            train_caps = []
            for _, capacity, _ in battery_data:
                split_idx_b = int(len(capacity) * self.config.TRAIN_TEST_SPLIT)
                train_caps.append(capacity[:split_idx_b])
            target_scaler.fit(np.concatenate(train_caps).reshape(-1, 1))

        # Глобальный отбор признаков по корреляции, если индексы не переданы (используем ТОЛЬКО train-часть)
        if selected_indices_global is None:
            combined_features_norm = []
            combined_capacity_norm = []
            for features, capacity, _ in battery_data:
                split_idx_b = int(len(features) * self.config.TRAIN_TEST_SPLIT)
                fn = feature_scaler.transform(features[:split_idx_b])
                cn = target_scaler.transform(capacity[:split_idx_b].reshape(-1, 1)).flatten()
                combined_features_norm.append(fn)
                combined_capacity_norm.append(cn)
            combined_features_norm = np.vstack(combined_features_norm)
            combined_capacity_norm = np.concatenate(combined_capacity_norm)

            selected_indices_global, correlations = select_top_features(
                combined_features_norm, combined_capacity_norm, top_k=self.config.FEATURE_SIZE
            )
            print(f"Глобально выбранные признаки: {selected_indices_global}")
            print(f"Топ корреляций: {[corr for _, corr in correlations[:self.config.FEATURE_SIZE]]}")

        # Создание последовательностей с единым набором признаков
        for features, capacity, battery_id in battery_data:
            features_normalized = feature_scaler.transform(features)
            capacity_normalized = target_scaler.transform(capacity.reshape(-1, 1)).flatten()

            selected_features = features_normalized[:, selected_indices_global]
            sequences, targets = create_sequences(
                selected_features, capacity_normalized, self.config.SEQUENCE_LENGTH
            )

            all_sequences.append(sequences)
            all_targets.append(targets)

        # Объединяем данные всех аккумуляторов
        all_sequences = torch.cat(all_sequences, dim=0) if len(all_sequences) > 0 else torch.empty((0, self.config.SEQUENCE_LENGTH, len(selected_indices_global)))
        all_targets = torch.cat(all_targets, dim=0) if len(all_targets) > 0 else torch.empty((0,))

        # Режим оценки: без разбиения, только test_loader
        if eval_only:
            print(f"Данные для оценки подготовлены: {len(all_sequences)} samples")
            test_dataset = BatteryDataset(all_sequences, all_targets)
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.config.BATCH_SIZE,
                shuffle=False
            )

            dataloaders = {
                'test': test_loader
            }

            return dataloaders, feature_scaler, target_scaler, selected_indices_global

        # Разделение на train/test (режим обучения)
        split_idx = int(len(all_sequences) * self.config.TRAIN_TEST_SPLIT)
        train_sequences = all_sequences[:split_idx]
        train_targets = all_targets[:split_idx]
        test_sequences = all_sequences[split_idx:]
        test_targets = all_targets[split_idx:]

        print(f"Данные подготовлены: {len(train_sequences)} train, {len(test_sequences)} test samples")

        # Создание DataLoader
        train_dataset = BatteryDataset(train_sequences, train_targets)
        test_dataset = BatteryDataset(test_sequences, test_targets)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=True
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False
        )

        dataloaders = {
            'train': train_loader,
            'test': test_loader
        }

        return dataloaders, feature_scaler, target_scaler, selected_indices_global