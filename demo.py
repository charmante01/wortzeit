"""Запусти этот файл: python demo.py. Никакие пакеты устанавливать не нужно."""

from predict import WordRecallModel

model = WordRecallModel()

# Учебный пример, а не реальная запись о тебе или строка из датасета.
# Словоформа Schule содержит 6 символов; n — существительное.
history = dict(history_seen=10, history_correct=8,
               word_length=len("Schule"), part_of_speech="n")

prediction = model.predict(delta_days=2, **history)
print(f"После 2 дней: прогноз доли правильных ответов = {prediction:.6f}")
print(f"Применимость прогноза: {model.assess(delta_days=2, **history)['status']}")
print("Это оценка по данным Duolingo, а не гарантия личного запоминания.\n")

# Меняем только время. История остается одной и той же, чтобы увидеть
# именно влияние времени. Между строками новых занятий не происходит.
print("Дней после занятия | Прогноз")
for days in [0, 1 / 24, 1, 2, 7, 30]:
    prediction = model.predict(delta_days=days, **history)
    print(f"{days:18.4f} | {prediction:.2%}")
