#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Local-PC entry point: webcam data collection and live inference.

Heavy lifting (preprocessing, model wrappers, logging, drawing) lives in the
shared ``signlang`` package; see README for the Local / Drive / Colab workflow.
"""
import argparse
import copy
from collections import Counter, deque

import cv2 as cv
import mediapipe as mp

from signlang import registry
from signlang.config import (BUNDLED_MODELS_DIR, KEYPOINT, POINT_HISTORY, TIME_STEPS,
                             DrivePaths)
from signlang.data.logging import SessionLogger
from signlang.models.inference import (KeyPointClassifier, PointHistoryClassifier,
                                       read_labels)
from signlang.preprocessing import (calc_bounding_rect, calc_landmark_list,
                                    pre_process_landmark, pre_process_point_history)
from signlang.vision.drawing import (draw_bounding_rect, draw_info, draw_info_text,
                                     draw_landmarks, draw_point_history)
from signlang.vision.fps import CvFpsCalc

POINT_GESTURE_ID = 2  # hand sign class that triggers fingertip tracking


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", help="cap width", type=int, default=960)
    parser.add_argument("--height", help="cap height", type=int, default=540)
    parser.add_argument("--use_static_image_mode", action="store_true")
    parser.add_argument("--min_detection_confidence", type=float, default=0.7)
    parser.add_argument("--min_tracking_confidence", type=float, default=0.5)
    parser.add_argument("--signer-id", default="anon",
                        help="id of the person signing; recorded in logged CSV names")
    parser.add_argument("--drive-root", default=None,
                        help="shared storage root (Drive for Desktop folder). "
                             "Default: $SIGNLANG_DRIVE_ROOT")
    parser.add_argument("--keypoint-model", default="keypoint_mlp",
                        help="registry name of the hand-sign model")
    parser.add_argument("--point-history-model", default="point_history_mlp",
                        help="registry name of the finger-gesture model "
                             "(e.g. point_history_lstm)")
    parser.add_argument("--model-version", default="latest")
    parser.add_argument("--bundled-only", action="store_true",
                        help="ignore the registry and use the bundled models")
    return parser.parse_args()


def load_classifiers(drive: DrivePaths, args):
    root = None if args.bundled_only else drive.models
    kp_model, kp_labels, kp_src = registry.resolve_or_bundled(
        root, args.keypoint_model, BUNDLED_MODELS_DIR / "keypoint_classifier.tflite",
        BUNDLED_MODELS_DIR / "keypoint_classifier_label.csv", args.model_version)
    ph_model, ph_labels, ph_src = registry.resolve_or_bundled(
        root, args.point_history_model,
        BUNDLED_MODELS_DIR / "point_history_classifier.tflite",
        BUNDLED_MODELS_DIR / "point_history_classifier_label.csv", args.model_version)
    print(f"hand sign model: {kp_src}\nfinger gesture model: {ph_src}")
    return (KeyPointClassifier(kp_model), read_labels(kp_labels),
            PointHistoryClassifier(ph_model), read_labels(ph_labels))


def select_mode(key, mode):
    number = -1
    if 48 <= key <= 57:  # 0 ~ 9
        number = key - 48
    if key == 110:  # n
        mode = 0
    if key == 107:  # k
        mode = 1
    if key == 104:  # h
        mode = 2
    return number, mode


def main():
    args = get_args()
    drive = DrivePaths.resolve(args.drive_root)

    cap = cv.VideoCapture(args.device)
    cap.set(cv.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, args.height)

    hands = mp.solutions.hands.Hands(
        static_image_mode=args.use_static_image_mode,
        max_num_hands=2,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    )
    (keypoint_classifier, keypoint_labels,
     point_history_classifier, point_history_labels) = load_classifiers(drive, args)

    loggers = {1: SessionLogger(KEYPOINT, args.signer_id, drive),
               2: SessionLogger(POINT_HISTORY, args.signer_id, drive)}

    fps_calc = CvFpsCalc(buffer_len=10)
    point_history = deque(maxlen=TIME_STEPS)
    finger_gesture_history = deque(maxlen=TIME_STEPS)
    mode = 0

    try:
        while True:
            fps = fps_calc.get()

            key = cv.waitKey(10)
            if key == 27:  # ESC
                break
            number, mode = select_mode(key, mode)

            ret, image = cap.read()
            if not ret:
                break
            image = cv.flip(image, 1)  # mirror display
            debug_image = copy.deepcopy(image)
            height, width = debug_image.shape[:2]

            rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            if results.multi_hand_landmarks is not None:
                for hand_landmarks, handedness in zip(results.multi_hand_landmarks,
                                                      results.multi_handedness):
                    landmark_list = calc_landmark_list(hand_landmarks.landmark,
                                                       width, height)
                    brect = calc_bounding_rect(landmark_list)
                    features = pre_process_landmark(landmark_list)
                    history_features = pre_process_point_history(
                        point_history, width, height)

                    if mode in loggers and 0 <= number <= 9:
                        loggers[mode].log(
                            number, features if mode == 1 else history_features)

                    hand_sign_id = keypoint_classifier(features)
                    if hand_sign_id == POINT_GESTURE_ID:
                        point_history.append(landmark_list[8])
                    else:
                        point_history.append([0, 0])

                    finger_gesture_id = 0
                    if len(history_features) == TIME_STEPS * 2:
                        finger_gesture_id = point_history_classifier(history_features)
                    finger_gesture_history.append(finger_gesture_id)
                    most_common_fg_id = Counter(finger_gesture_history).most_common()

                    debug_image = draw_bounding_rect(True, debug_image, brect)
                    debug_image = draw_landmarks(debug_image, landmark_list)
                    debug_image = draw_info_text(
                        debug_image, brect, handedness,
                        keypoint_labels[hand_sign_id],
                        point_history_labels[most_common_fg_id[0][0]])
            else:
                point_history.append([0, 0])

            debug_image = draw_point_history(debug_image, point_history)
            debug_image = draw_info(debug_image, fps, mode, number)
            cv.imshow("Hand Gesture Recognition", debug_image)
    finally:
        for logger in loggers.values():
            logger.close()
        hands.close()
        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
