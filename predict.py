"""Наша обученная модель с пояснениями. Только стандартная библиотека Python.

Здесь выполняется ПРОГНОЗ: веса уже подобраны и лежат в model.json.
Во время вызова predict() модель не обучается и не сохраняет историю ответов.
"""

import json
import math
from pathlib import Path


class WordRecallModel:
    def __init__(self, model_path=None):
        # По умолчанию ищем параметры рядом с этим файлом, а не в папке терминала.
        path = Path(model_path) if model_path else Path(__file__).with_name("model.json")
        self.parameters = json.loads(path.read_text(encoding="utf-8"))

    def predict(self, *, delta_days, history_seen, history_correct,
                word_length, part_of_speech):
        """Оценить долю верных ответов по слову в предстоящем занятии.

        delta_days: дни с прошлого занятия по этой лексеме.
        history_seen: число прошлых попыток этого учащегося по этой лексеме.
        history_correct: сколько из этих попыток были правильными.
        word_length: длина исходной словоформы (без добавленного артикля).
        part_of_speech: тег из данных, например 'n' — существительное.

        Вся история берется ДО предсказываемого занятия. Его ответы пока неизвестны!
        Возвращается число от 0 до 1, а не дата следующего повторения.
        """
        values = [delta_days, history_seen, history_correct, word_length]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Входные числа должны быть конечными.")
        if delta_days < 0 or not 0 <= history_correct <= history_seen or word_length < 0:
            raise ValueError("Проверь интервал, историю ответов и длину слова.")

        p = self.parameters
        numeric = self._numeric_features(
            delta_days, history_seen, history_correct, word_length, part_of_speech
        )

        # 2. Приводим числовые признаки к шкале обучающей выборки.
        # Среднее и стандартное отклонение уже сохранены после обучения.
        # Пересчитывать их по одному новому слову нельзя.
        features = [
            (value - mean) / scale
            for value, mean, scale in zip(
                numeric, p["numeric_means"], p["numeric_scales"]
            )
        ]

        # 3. Часть речи превращаем в набор 0/1 (one-hot encoding).
        # При 'n' столбец для 'n' равен 1, остальные равны 0.
        # Неизвестный тег дает все нули, как в исходной модели.
        features += [float(part_of_speech == tag)
                     for tag in p["part_of_speech_vocabulary"]]

        # 4. Складываем вклад каждого признака: вес * значение.
        # intercept — общий сдвиг. Порядок признаков и весов должен совпадать!
        z = p["intercept"] + sum(
            weight * value for weight, value in zip(p["coefficients"], features)
        )

        # 5. Сигмоида превращает любое z в число между 0 и 1.
        # Это одна формула, записанная двумя способами для защиты exp от переполнения.
        probability = (1 / (1 + math.exp(-z)) if z >= 0
                       else math.exp(z) / (1 + math.exp(z)))

        # 6. Не возвращаем ровно 0 или 1: это важно при расчете log loss.
        eps = p["prediction_clip"]
        return min(max(probability, eps), 1 - eps)

    @staticmethod
    def _pwl_segments(value, edges):
        return [min(max(value - start, 0.0), stop - start) for start, stop in zip(edges, edges[1:])]

    def _numeric_features(self, delta_days, seen, correct, length, part_of_speech=""):
        """Apply the feature recipe saved with the model."""
        seconds = delta_days * 86400
        log_time = (math.log1p(seconds) if math.isfinite(seconds)
                    else math.log(delta_days) + math.log(86400))
        wrong = seen - correct
        log_correct = math.log1p(correct)
        log_wrong = math.log1p(wrong)
        log_seen = math.log1p(seen)
        acc_sm = (correct + 1) / (seen + 2)
        recipe = self.parameters.get("feature_recipe", "original")
        if recipe == "original":
            return [log_time, log_correct, log_wrong, acc_sm, log_seen, length]

        if recipe in ("pwl_interactions_v3", "mono_interactions_v3"):
            p = self.parameters
            t_knots = [math.log1p(k) for k in p["elapsed_time_knots_seconds"]]
            t_edges = (
                [*t_knots, math.inf]
                if p.get("time_start_at_first_knot", True)
                else [0.0, *t_knots, math.inf]
            )
            t_seg = self._pwl_segments(log_time, t_edges)
            err_sm = 1.0 - acc_sm
            acc_raw = correct / seen if seen > 0 else 0.0
            zero_w = 1.0 if wrong == 0 else 0.0
            seen_s = self._pwl_segments(log_seen, [0.0, *[math.log1p(k) for k in p["history_seen_knots"]], math.inf])
            wrong_s = self._pwl_segments(log_wrong, [0.0, *[math.log1p(k) for k in p["history_wrong_knots"]], math.inf])
            wl_s = self._pwl_segments(float(length), [0.0, *p["word_length_knots"], math.inf])
            mp = [1.0 if part_of_speech == tag else 0.0 for tag in p["major_pos_vocabulary"]]
            short_wl = 1.0 if length <= 3 else 0.0
            long_wl = 1.0 if length >= 7 else 0.0
            return [
                *(s * acc_sm for s in t_seg),
                *(s * err_sm for s in t_seg),
                log_correct,
                acc_raw,
                acc_sm,
                zero_w,
                log_wrong * log_wrong,
                log_seen * acc_sm,
                log_wrong * acc_sm,
                *seen_s,
                *wrong_s,
                *wl_s,
                *(m * length for m in mp),
                *(m * short_wl for m in mp),
                *(m * long_wl for m in mp),
                *(m * acc_sm for m in mp),
                *(m * log_seen for m in mp),
            ]

        compact_history = [log_correct, log_wrong, length]
        if recipe == "compact":
            return [log_time, *compact_history]
        if recipe not in ("segments", "history_segments"):
            raise ValueError(f"Неизвестная схема признаков {recipe!r}.")

        edges = [0, *map(math.log1p, self.parameters["elapsed_time_knots_seconds"]), math.inf]
        segments = self._pwl_segments(log_time, edges)
        if recipe == "segments":
            return [*segments, *compact_history]
        early = seen <= 5
        zeros = [0] * len(segments)
        time = [*segments, *zeros] if early else [*zeros, *segments]
        return [*time, *compact_history, float(early)]

    def assess(self, *, delta_days, history_seen, history_correct,
               word_length, part_of_speech):
        """Return a forecast and whether the inputs are covered by training data."""
        probability = self.predict(delta_days=delta_days, history_seen=history_seen,
                                   history_correct=history_correct, word_length=word_length,
                                   part_of_speech=part_of_speech)
        coverage = self.parameters.get("coverage")
        if coverage is None:
            return {"probability": probability, "status": "unassessed", "flags": []}

        outside = []
        sparse = []
        if history_seen == 0:
            outside.append("no_review_history")
        elif history_seen > coverage["observed_history_seen_max"]:
            outside.append("history_outside_training")
        elif history_seen < 3 or history_seen > coverage["typical_history_seen_max"]:
            sparse.append("limited_history_support")

        if not coverage["observed_delta_days_min"] <= delta_days <= coverage["observed_delta_days_max"]:
            outside.append("interval_outside_training")
        elif not coverage["typical_delta_days_min"] <= delta_days <= coverage["typical_delta_days_max"]:
            sparse.append("limited_interval_support")
        pos_count = coverage["pos_train_counts"].get(part_of_speech, 0)
        if pos_count < coverage["minimum_pos_train_rows"]:
            sparse.append("uncommon_part_of_speech")
        if not coverage["typical_word_length_min"] <= word_length <= coverage["typical_word_length_max"]:
            sparse.append("uncommon_word_length")

        status = "outside_training" if outside else "limited_support" if sparse else "in_range"
        return {"probability": None if outside else probability, "status": status, "flags": outside + sparse}
