"""Запуск серии экспериментов для курсовой работы.

Файл кладётся в одну папку с kurs.py, best.pt и видео. Запуск:
    python experiment.py

Результат: results.csv (его числа вносятся в таблицы 4.1 - 4.3 записки)
и results.json. Эталонные значения (ручной подсчёт) заполните в GROUND_TRUTH.
"""
import csv
import json
import platform

import torch

from kurs import TrafficIntensityAnalyzer

VIDEOS = {
    "video3": "15130080_720_1280_30fps.mp4",
    "video4": "13488930_720_1280_30fps.mp4",
    "video5": "12586583_720_1280_30fps.mp4",
}

GROUND_TRUTH = {
    "video3": {"bus": 0, "car": 16, "truck": 0, "van": 2},
    "video4": {"bus": 6, "car": 52, "truck": 1, "van": 7},
    "video5": {"bus": 3, "car": 32, "truck": 0, "van": 3},
}

BASE = dict(conf_threshold=0.12, imgsz=960, frame_skip=3, line_tolerance_px=18)

CONFIGS = {
    "base (imgsz960, skip3)": dict(BASE),
}


def run(video_path, params):
    # новый экземпляр на каждый запуск: сбрасываются счётчики и состояние трекера
    analyzer = TrafficIntensityAnalyzer(model_path="best.pt", **params)
    return analyzer.process_video(video_path, output_path=None, show_window=False)


def main():
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print("Устройство:", device, "|", platform.processor())
    rows = []
    for cfg_name, params in CONFIGS.items():
        for vid_name, vid_path in VIDEOS.items():
            stats = run(vid_path, params)
            gt = GROUND_TRUTH[vid_name]
            gt_total = sum(gt.values())
            n = stats["total_vehicles"]
            err = abs(n - gt_total)
            rel = (err / gt_total * 100.0) if gt_total else float("nan")
            row = {
                "config": cfg_name,
                "video": vid_name,
                "device": device,
                "avg_fps": stats["avg_fps"],
                "processing_time_sec": stats["processing_time_sec"],
                "video_duration_sec": stats["video_duration_sec"],
                "frames_processed": stats["frames_processed"],
                "total_model": n,
                "total_truth": gt_total,
                "abs_error": err,
                "rel_error_percent": round(rel, 1),
                "intensity_veh_per_hour": stats["intensity_veh_per_hour"],
            }
            for cls in ("bus", "car", "truck", "van"):
                row[f"{cls}_model"] = stats["by_class"].get(cls, 0)
                row[f"{cls}_truth"] = gt[cls]
            rows.append(row)
            print(cfg_name, vid_name, "FPS=%.2f" % row["avg_fps"],
                  "N=%d (эталон %d)" % (n, gt_total))

    with open("results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("Готово: results.csv, results.json")


if __name__ == "__main__":
    main()
