
from model import Model
import emnist
import numpy as np

images_train, labels_train = None, None
images_test, labels_test = None, None
label_to_char = {}


# Тестирование модели (из файла model.py) на n_samples случайных примерах из тестовой выборки
def test_with_actual_data(n_samples=10):
    # модель, полученная из файла model.py
    model = Model(folder='', is_debug=False)

    # Проверяем, что модель загрузилась корректно
    if model.model is None:
        print("Ошибка: модель не загружена!")
        return

    # Тест на n_samples случайных примерах из тестовой выборки
    print('-' * 100)
    print(f"\nТестирование на {n_samples} примерах:\n")
    indices = np.random.choice(len(images_test), n_samples, replace=False)

    correct = 0
    total = 0

    print(f"Пример N | {'Истинный'} | Предсказанный | Результат")
    print('-' * 55)

    for i, idx in enumerate(indices):
        test_image = images_test[idx]
        true_label = labels_test[idx]

        # Преобразование числовой метки в символ (истинный)
        char_true = model.label_to_char.get(true_label, "?")

        try:
            # Предсказание - передаем плоский массив изображения
            test_image_flat = test_image.flatten()  # Преобразуем в 1D массив
            char_pred = model.predict(test_image_flat)

            # Сравнение
            is_correct = (char_true == char_pred)
            correct += int(is_correct)
            total += 1

            status = "✅" if is_correct else "❌"
            print(f"\t {i + 1:3d} |    '{char_true:}'   |      '{char_pred:}'      |    {status}")

        except Exception as e:
            print(f"\t {i + 1:3d} |    '{char_true:}'   |      ОШИБКА: {str(e)[:30]}... |    ❌")
            total += 1

    print('-' * 50)
    if total > 0:
        accuracy = correct / total * 100
        print(f"\nТочность (accuracy) на {total} примерах: {accuracy:.1f}%")
    else:
        print("\nНе удалось выполнить ни одного предсказания")

    print('-' * 100)

# ------------------------------------------------------------------------------------------
if __name__ == '__main__':
    # ------------------------------------------------------------------------------------------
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
            if line.strip():  # пропускаем пустые строки
                label, ascii_code = map(int, line.strip().split())
                char = chr(ascii_code)
                label_to_char[label] = char

    if False:
        print('-' * 40)
        for label, count in zip(unique_labels, counts):
            char = label_to_char.get(label, '?')
            print(f'\t{label:>4}  |     "{char}"     |   {count:>6}')

    # ------------------------------------------------------------------------------------------
    # Вызов функции тесирования модели на n_samples примерах
    test_with_actual_data(n_samples=20)
