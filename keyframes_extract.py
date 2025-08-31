import os
import cv2
from pathlib import Path
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector
from scenedetect.frame_timecode import FrameTimecode

def save_frame(video_manager, frame_timecode, output_dir: str, filename: str) -> None:
    """
    Lưu một frame từ video tại thời điểm frame_timecode.
    """
    video_manager.seek(frame_timecode)
    ret, frame = video_manager.read()
    if ret:
        output_path = os.path.join(output_dir, filename)
        cv2.imwrite(output_path, frame)
        print(f"Saved frame: {output_path}")
    else:
        print(f"Could not read frame at {frame_timecode}")

def extract_scene_frames(video_path: str, output_dir: str, threshold: float = 30.0) -> None:
    """
    Phát hiện và lưu các frame (đầu, giữa, cuối) của từng cảnh trong video.
    """
    os.makedirs(output_dir, exist_ok=True)

    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))

    try:
        video_manager.start()
        print(f"Detecting scenes in: {video_path}")

        # Phát hiện cảnh
        scene_manager.detect_scenes(frame_source=video_manager)
        scenes = scene_manager.get_scene_list()
        print(f"Detected {len(scenes)} scenes.")

        # Lặp qua từng cảnh
        for i, (start_time, end_time) in enumerate(scenes, start=1):
            start_frame = start_time.get_frames()
            end_frame = end_time.get_frames()
            middle_frame = start_frame + (end_frame - start_frame) // 2

            save_frame(video_manager, start_time, output_dir, f"scene_{i}_start_{start_frame}.png")
            save_frame(video_manager, FrameTimecode(middle_frame, video_manager.get_fps()), output_dir, f"scene_{i}_middle_{middle_frame}.png")
            save_frame(video_manager, end_time, output_dir, f"scene_{i}_end_{end_frame}.png")

    except Exception as e:
        print(f"Error processing video {video_path}: {e}")
    finally:
        video_manager.release()
        print(f"Frames saved to {output_dir}")