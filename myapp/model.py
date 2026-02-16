import os
import numpy as np
import warnings
import gzip
# import dill
import cloudpickle
from skimage.feature import hog

warnings.filterwarnings('ignore')
import logging
# Отключение логирования sklearnex
logging.getLogger('sklearnex').setLevel(logging.WARNING)


class Model:
    def __init__(self, folder='myapp', is_debug=True):

        self.is_debug = is_debug
        try:
            # model_path = os.path.join('myapp', 'model.pkl.gz')
            model_path = os.path.join(folder, 'model.pkl.gz')
            print(f'\nПуть для загрузки модели: {model_path}')

            with gzip.open(model_path, 'rb') as file:
                self.model = cloudpickle.load(file)
                # self.model = dill.load(file)

            print('\nМодель успешно загружена!\n')
            print(self.model,'\n')

        except Exception as e:
            print(f'Ошибка загрузки модели: {e}\n')
            self.model = None

        self.label_to_char = {
            0: '0', 1: '1', 2: '2', 3: '3', 4: '4',
            5: '5', 6: '6', 7: '7', 8: '8', 9: '9',
            10: 'A', 11: 'B', 12: 'C', 13: 'D', 14: 'E',
            15: 'F', 16: 'G', 17: 'H', 18: 'I', 19: 'J',
            20: 'K', 21: 'L', 22: 'M', 23: 'N', 24: 'O',
            25: 'P', 26: 'Q', 27: 'R', 28: 'S', 29: 'T',
            30: 'U', 31: 'V', 32: 'W', 33: 'X', 34: 'Y',
            35: 'Z', 36: 'a', 37: 'b', 38: 'd', 39: 'e',
            40: 'f', 41: 'g', 42: 'h', 43: 'n', 44: 'q',
            45: 'r', 46: 't'
        }

    # --------------------------------------------------------------------------------------------------
    # Основная фукнция подготовки признаков
    def prepare_features(self, X):
        # -----------------------------------------------------------------------------------------------
        # Нормализация
        X_norm = (X / 255.0).astype(np.float32)

        # -----------------------------------------------------------------------------------------------
        # HOG (Histogram of Oriented Gradients)
        images = X_norm.reshape(-1, 28, 28)
        hog_features = []

        for img in images:
            # Оптимизированные параметры для символов 28x28
            fd = hog(
                img,
                orientations=9,
                pixels_per_cell=(7, 7),
                cells_per_block=(2, 2),
                visualize=False,
                feature_vector=True,
                block_norm='L2-Hys'
            )
            hog_features.append(fd)

        hog_features = np.array(hog_features)

        # -----------------------------------------------------------------------------------------------
        # Объединение всех признаков
        X_final = np.hstack([X_norm, hog_features])

        if self.is_debug:
            print(f"Подготовка признаков: исходные={X.shape}, нормализованные={X_norm.shape}, "
                  f"HOG={hog_features.shape}, финальные={X_final.shape}")

        return X_final

    def predict(self, x):
        """
        Предсказание символа
        """
        try:
            if self.is_debug:
                print('Подготовка признаков...')
            # Подготавливаем признаки
            x_processed = self.prepare_features(x.reshape(1, -1))
            if self.is_debug:
                print('Признаки подготовлены')

            if self.is_debug:
                print('Попытка выполнить predict...')
            # Выполняем предсказание
            prediction = self.model['model'].predict(x_processed)
            if self.is_debug:
                print('Predict успешно выполнен!')

            predicted_label = prediction[0]
            predicted_char = self.label_to_char.get(predicted_label, '?')
            if self.is_debug:
                print(f'Предсказанный символ: "{predicted_char}" (метка: {predicted_label})')

            return predicted_char

        except Exception as e:
            print(f'Ошибка при вызове predict: {e}')
            print(f'Тип ошибки: {type(e)}')
            import traceback
            traceback.print_exc()

            return f'Ошибка при predict: {e}\nТип ошибки: {type(e)}'

