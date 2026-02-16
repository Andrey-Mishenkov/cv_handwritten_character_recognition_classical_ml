
import numpy as np
import emnist

import cloudpickle
import gzip
import time

# from skimage.feature import hog
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


#--------------------------------------------------------------------------------------------------
# Запись модели в файл .pkl в режиме сжатия
def save_model_cloudpickle_gz(pipeline_model, filename='model.pkl', metric_score=0.0):
    # s_folder = 'myapp/'
    s_folder = ''
    full_filename = f'{s_folder}{filename}.gz'
    model = pipeline_model.named_steps['classifier']

    with gzip.open(full_filename, 'wb', compresslevel=4) as file:
        cloudpickle.dump(
            {
                'model': pipeline_model,
                'metadata': {
                    'name': 'Symbol detection model',
                    'author': 'Andrei Mishenkov',
                    'version': 1.0,
                    'date': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'type': type(model).__name__,
                    'accuracy': metric_score,
                    'params': model.get_params(),
                    # 'params': pipe_model.named_steps['classifier'].get_params()
                }
            }, file
        )

    print(f"Модель успешно записана в файл: {full_filename}")


#--------------------------------------------------------------------------------------------------
# Загрузка модели из файла .pkl.gz
def load_model_cloudpickle_gz(file_name='myapp/model.pkl'):
    full_file_name = f'{file_name}.gz'

    with gzip.open(full_file_name, 'rb') as file:
        pipe_model_loaded = cloudpickle.load(file)
        return pipe_model_loaded


#--------------------------------------------------------------------------------------------------
# Создание HOG-признаков (Histogram of Oriented Gradients) для распознавания форм
# def preprocess_create_hog_features(X):
#     import numpy as np
#     from skimage.feature import hog
#
#     images = X.reshape(-1, 28, 28)
#     hog_features = []
#
#     for img in images:
#         fd = hog(
#                     img,
#                     orientations=9,
#                     pixels_per_cell=(7, 7),
#                     cells_per_block=(2, 2),
#                     visualize=False,
#                     feature_vector=True,
#                     block_norm='L2-Hys'
#         )
#         hog_features.append(fd)
#
#     # return np.array(hog_features, dtype=np.float32)
#     return np.array( np.hstack( [X, hog_features] ), dtype=np.float32)


# --------------------------------------------------------------------------------------------------
# Основная фукнция подготовки признаков
def prepare_features(X):

    import numpy as np
    from skimage.feature import hog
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
        )  # Улучшенная нормализация

        hog_features.append(fd)

    hog_features = np.array(hog_features)

    # -----------------------------------------------------------------------------------------------
    # Объединение всех признаков
    X_final = np.hstack([X_norm, hog_features])

    return X_final


def create_complete_pipeline(clf, k_features=700, verbose=True):
    # --------------------------------------------------------------------------------------------------------------
    pipeline = Pipeline([
        # ('feature_preprocessor', FunctionTransformer( preprocess_features_norm_and_hog, validate=False)),
        # ('scaler', MinMaxScaler(feature_range=(0, 1))),
        # ('feature_preprocessor', FunctionTransformer(preprocess_create_hog_features, validate=False)),
        # ('feature_preprocessor', HOGTransformer()),

        ('variance_threshold', VarianceThreshold()),
        ('feature_selection', SelectKBest(score_func=f_classif, k=k_features)),
        ('classifier', clf)
    ], verbose=verbose)

    return pipeline

# ------------------------------------------------------------------------------------------
if __name__ == '__main__':

    # ------------------------------------------------------------------------------------------
    # Загрузка данных
    print('-' * 100)
    images_train, labels_train = emnist.extract_training_samples('balanced')
    images_test, labels_test   = emnist.extract_test_samples('balanced')

    print(f'Train:      {len(images_train):>7} samples')
    print(f'Test:       {len(images_test):>7} samples')
    print(f'Image size: {images_train.shape[1]} × {images_train.shape[2]}')

    print('-' * 100)
    # ------------------------------------------------------------------------------------------
    # Построение словаря соответствий лейбл => символ из файла emnist-balanced-mapping.txt
    label_to_char = {}

    # Считываем данные файла txt
    with open('../emnist-balanced-mapping.txt', 'r') as f:
        for line in f:
            if line.strip():            # пропускаем пустые строки
                label, ascii_code = map(int, line.strip().split())
                char = chr(ascii_code)
                label_to_char[label] = char
    print('Словарь символов создан')

    # ------------------------------------------------------------------------------------------
    # Лучшая модель
    print('-' * 100)
        # best_params = {
        #     'n_estimators':      240,
        #     'max_depth':         22,
        #     'max_features':      0.39262986969204217,
        #     'min_samples_split': 4,
        #     'min_samples_leaf':  2,
        #     'max_samples':       0.9031437128375922
        # }
    best_params = {
        'n_estimators': 270,
        'max_depth': 28,
        'max_features': 0.6338863088284367,
        'min_samples_split': 4,
        'min_samples_leaf': 1,
        'max_samples': 0.926981239519255
    }

    model_best = ExtraTreesClassifier(**best_params, bootstrap=True, n_jobs=-1, random_state=42)
    print(f'Модель создана:\n\t{model_best}')

    # ------------------------------------------------------------------------------------------
    # Создание основного пайплайна
    print('-' * 100)
    full_pipeline = create_complete_pipeline( clf=model_best, k_features=700, verbose=True)

    print("Создан пайплайн со следующими шагами:")
    for i, (name, step) in enumerate(full_pipeline.named_steps.items()):
        print(f"\t{i+1}. {name:<25}: {type(step).__name__}")

    print('-' * 100)
    print(full_pipeline)

    # --------------------------------------------------------------------------------------------------
    # Подготовка данных
    print('-' * 100)
    print("\nПодготовка данных ...\n")
    x_train_raw = images_train.reshape(images_train.shape[0], -1)  # 28*28
    x_test_raw  = images_test.reshape(images_test.shape[0], -1)  # 28*28

    y_train = labels_train
    y_test = labels_test

    print(f'Размер train_raw: {x_train_raw.shape}')
    print(f'Размер test_raw:  {x_test_raw.shape}')

    # --------------------------------------------------------------------------------------------------
    x_train = prepare_features(x_train_raw)
    x_test  = prepare_features(x_test_raw)

    print("\nДанные подготовлены\n")
    print(f'Размер x_train: {x_train.shape}')
    print(f'Размер x_test:  {x_test.shape}')

    print('-' * 100)
    # --------------------------------------------------------------------------------------------------
    # Обучение пайплайна
    print("\nОбучение пайплайна ...\n")
    full_pipeline.fit(x_train, y_train)

    # Предсказание
    print("\nПредсказание ...")
    y_pred_train = full_pipeline.predict(x_train)
    y_pred_test  = full_pipeline.predict(x_test)

    # Метрики
    print("\nМетрики ...")
    accuracy_train = accuracy_score(y_train, y_pred_train)
    accuracy_test  = accuracy_score(y_test, y_pred_test)

    print(f"\t Accuracy train: {accuracy_train:.4f};\t Accuracy test: {accuracy_test:.4f}\n")

    # --------------------------------------------------------------------------------------------------
    # Запись модели в файл
    print('-' * 100)
    if True:
        metric_to_save = accuracy_test
        print(
            f'Модель {type(full_pipeline.named_steps['classifier']).__name__};\t метрика accuracy_test = {metric_to_save}')

        save_model_cloudpickle_gz(full_pipeline, 'model.pkl', metric_to_save)
        # save_model_dill_gz(full_pipeline, 'model.pkl', metric_to_save)

    print('-' * 100)