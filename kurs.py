import time
from collections import defaultdict
import cv2
import torch
from ultralytics import YOLO


# Классы дообученной модели на UA-DETRAC:
# 0: bus, 1: car, 2: truck, 3: van
VEHICLE_CLASSES = {
    0: "bus",
    1: "car",
    2: "truck",
    3: "van",
}


def ccw(ax, ay, bx, by, cx, cy):
    return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)


def segments_intersect(p1, p2, q1, q2):
    return (
        ccw(p1[0], p1[1], q1[0], q1[1], q2[0], q2[1])
        != ccw(p2[0], p2[1], q1[0], q1[1], q2[0], q2[1])
        and ccw(p1[0], p1[1], p2[0], p2[1], q1[0], q1[1])
        != ccw(p1[0], p1[1], p2[0], p2[1], q2[0], q2[1])
    )


def point_to_segment_dist(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    proj_x, proj_y = x1 + t * dx, y1 + t * dy
    return ((px - proj_x) ** 2 + (py - proj_y) ** 2) ** 0.5


class TrafficIntensityAnalyzer:
    def __init__(
        self,
        model_path="best.pt",
        tracker_cfg="bytetrack.yaml",
        conf_threshold=0.2,
        iou_threshold=0.5,
        imgsz=640,
        line_ratio=((0.05, 0.72), (0.95, 0.72)),
        frame_skip=3,
        line_tolerance_px=14,
    ):
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(model_path)
        self.tracker_cfg = tracker_cfg
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.line_ratio = line_ratio
        self.frame_skip = max(1, int(frame_skip))
        self.line_tolerance_px = line_tolerance_px

        self.track_history = defaultdict(list)
        self.counted_ids = set()
        self.counts_by_class = defaultdict(int)

    def _get_line_coords(self, width, height):
        p1 = (int(width * self.line_ratio[0][0]), int(height * self.line_ratio[0][1]))
        p2 = (int(width * self.line_ratio[1][0]), int(height * self.line_ratio[1][1]))
        return p1, p2

    def process_video(self, source_path, output_path=None, show_window=True):
        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Не удалось открыть видеопоток: {source_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, video_fps / self.frame_skip, (width, height))

        line_p1, line_p2 = self._get_line_coords(width, height)
        raw_frame_idx = 0
        analyzed_idx = 0
        start_time = time.perf_counter()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            raw_frame_idx += 1
            if raw_frame_idx % self.frame_skip != 0:
                continue

            analyzed_idx += 1
            results = self.model.track(
                frame,
                persist=True,
                tracker=self.tracker_cfg,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                classes=list(VEHICLE_CLASSES.keys()),
                device=self.device,
                half=(self.device == 0),
                verbose=False,
            )

            cv2.line(frame, line_p1, line_p2, (0, 255, 255), 3)

            if results and results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                class_ids = results[0].boxes.cls.int().cpu().tolist()
                confs = results[0].boxes.conf.cpu().tolist()

                for box, track_id, cls_id, conf in zip(boxes, track_ids, class_ids, confs):
                    x1, y1, x2, y2 = map(int, box)
                    cx = int((x1 + x2) / 2)
                    by = y2
                    class_name = VEHICLE_CLASSES.get(cls_id, "car")

                    history = self.track_history[track_id]
                    history.append((cx, by))
                    if len(history) > 30:
                        history.pop(0)

                    if len(history) >= 2 and track_id not in self.counted_ids:
                        p_prev, p_curr = history[-2], history[-1]
                        crossed = segments_intersect(p_prev, p_curr, line_p1, line_p2)
                        near_line = (
                            point_to_segment_dist(p_curr[0], p_curr[1], line_p1[0], line_p1[1], line_p2[0], line_p2[1])
                            <= self.line_tolerance_px
                        )
                        if crossed or near_line:
                            self.counted_ids.add(track_id)
                            self.counts_by_class[class_name] += 1

                    color = (0, 200, 0) if track_id in self.counted_ids else (255, 140, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"ID:{track_id} {class_name} {conf:.2f}"
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                    )

            elapsed_video_sec = raw_frame_idx / video_fps
            total_count = sum(self.counts_by_class.values())
            intensity_per_min = (total_count / elapsed_video_sec * 60.0) if elapsed_video_sec > 0 else 0.0
            intensity_per_hour = intensity_per_min * 60.0

            info_lines = [
                f"Total: {total_count} | Car: {self.counts_by_class['car']} | "
                f"Bus: {self.counts_by_class['bus']} | Truck: {self.counts_by_class['truck']} | "
                f"Van: {self.counts_by_class['van']}",
                f"Intensity: {intensity_per_min:.1f} veh/min ({intensity_per_hour:.0f} veh/h)",
            ]
            for idx, text in enumerate(info_lines):
                cv2.putText(
                    frame,
                    text,
                    (20, 35 + idx * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                )

            if writer:
                writer.write(frame)

            if show_window:
                preview = frame
                if max(width, height) > 1280:
                    scale = 1280 / max(width, height)
                    preview = cv2.resize(frame, (int(width * scale), int(height * scale)))
                cv2.imshow("Traffic Intensity Estimation", preview)
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):
                    break

        total_proc_time = time.perf_counter() - start_time
        avg_fps = analyzed_idx / total_proc_time if total_proc_time > 0 else 0.0
        video_duration_sec = raw_frame_idx / video_fps
        total_vehicles = sum(self.counts_by_class.values())
        final_intensity_hour = (total_vehicles / video_duration_sec * 3600.0) if video_duration_sec > 0 else 0.0

        cap.release()
        if writer:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()

        return {
            "frames_processed": analyzed_idx,
            "video_duration_sec": round(video_duration_sec, 2),
            "processing_time_sec": round(total_proc_time, 2),
            "avg_fps": round(avg_fps, 2),
            "total_vehicles": total_vehicles,
            "by_class": dict(self.counts_by_class),
            "intensity_veh_per_hour": round(final_intensity_hour, 1),
        }


if __name__ == "__main__":
    analyzer = TrafficIntensityAnalyzer(
        model_path="best.pt",
        tracker_cfg="bytetrack.yaml",
        conf_threshold=0.12,
        imgsz=960,
        line_ratio=((0.05, 0.72), (0.95, 0.72)),
        frame_skip=3,
        line_tolerance_px=18,
    )
    stats = analyzer.process_video(
        "13488930_720_1280_30fps.mp4",
        output_path=None,
        show_window=True,
    )
    print("Результаты анализа видеопотока:")
    for k, v in stats.items():
        print(f"  {k}: {v}")