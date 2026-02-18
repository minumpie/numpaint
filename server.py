"""
Сервер NumPaint: приём изображения, обработка движком, возврат раскраски + палитры + превью по шагам.
Запуск: python server.py
Откройте http://localhost:5000 и загрузите картинку через интерфейс.
"""
import base64
import io

import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from numpaint_engine import run, run_with_validation

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)


def _bgr_to_base64_png(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/<path:path>")
def static_file(path):
    return send_from_directory(".", path)


@app.route("/api/process", methods=["POST"])
def process():
    if "image" not in request.files:
        return jsonify({"error": "Нет файла image"}), 400
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Файл не выбран"}), 400
    try:
        image_bytes = file.read()
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        return jsonify({"error": "Не удалось прочитать изображение"}), 400
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    min_area = request.form.get("minArea", type=int, default=None)
    use_validation = request.form.get("validate", "").lower() in ("1", "true", "yes")
    steps_collector = []

    def preview_callback(step: int, name: str, bgr: np.ndarray) -> None:
        steps_collector.append({"step": step, "name": name, "image": _bgr_to_base64_png(bgr)})

    try:
        if use_validation:
            svg_str, legend, validation_report = run_with_validation(
                img,
                min_region_area=min_area if min_area is not None and min_area > 0 else None,
                max_retries=2,
                preview_callback=preview_callback,
            )
        else:
            svg_str, legend = run(
                img,
                min_region_area=min_area if min_area is not None and min_area > 0 else None,
                preview_callback=preview_callback,
            )
            validation_report = None
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    legend_data = [{"label": lbl, "rgb": list(rgb)} for lbl, rgb in legend]
    out = {"svg": svg_str, "legend": legend_data, "steps": steps_collector}
    if validation_report is not None:
        def _to_json(obj):
            if isinstance(obj, dict):
                return {k: _to_json(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_to_json(x) for x in obj]
            if hasattr(obj, "item") and callable(getattr(obj, "item")):
                return obj.item()
            if isinstance(obj, (int, float, str, bool)) or obj is None:
                return obj
            return str(obj)
        out["validation"] = _to_json(validation_report)
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
