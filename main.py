import cv2
import numpy as np

VIDEO_SOURCE = "walking_people.mp4"

def select_roi(cap, window_name="Select ROI"):
    ret, frame = cap.read()
    roi = cv2.selectROI(window_name, frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(window_name)
    return roi, frame

def create_csrt_tracker():
    return cv2.TrackerCSRT_create()

def create_kcf_tracker():
    return cv2.TrackerKCF_create()

def run_csrt():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    roi, first_frame = select_roi(cap, "CSRT")
    if roi is None:
        cap.release()
        return
    tracker = create_csrt_tracker()
    tracker.init(first_frame, roi)
    vis_first = first_frame.copy()
    x, y, w, h = map(int, roi)
    cv2.rectangle(vis_first, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.putText(vis_first, "CSRT",
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Tracking - CSRT", vis_first)
    cv2.waitKey(500)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ok, bbox = tracker.update(frame)
        vis = frame.copy()
        if ok:
            x, y, w, h = bbox
            x, y, w, h = int(x), int(y), int(w), int(h)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.putText(vis, "CSRT",
                        (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            cv2.putText(vis, "CSRT - lost",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imshow("Tracking - CSRT", vis)
        key = cv2.waitKey(25) & 0xFF
        if key == 27:  # ESC
            break
    cap.release()
    cv2.destroyWindow("Tracking - CSRT")

def init_optical_flow(gray, roi):
    x, y, w, h = roi
    mask = np.zeros_like(gray)
    mask[y:y + h, x:x + w] = 255
    p0 = cv2.goodFeaturesToTrack(
        gray,
        mask=mask,
        maxCorners=100,
        qualityLevel=0.3,
        minDistance=7,
        blockSize=7
    )
    return p0

def update_optical_flow(prev_gray, gray, p0):
    if p0 is None or len(p0) == 0:
        return None, None
    p1, st, err = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, p0, None,
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
    )
    if p1 is None:
        return None, None
    good_new = p1[st == 1]
    if len(good_new) < 5:
        return None, None
    x, y, w, h = cv2.boundingRect(good_new.reshape(-1, 1, 2))
    bbox = (x, y, w, h)
    p0_new = good_new.reshape(-1, 1, 2)
    return bbox, p0_new

def run_optical_flow():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    roi, first_frame = select_roi(cap, "Optical Flow")
    if roi is None:
        cap.release()
        return
    prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    p0 = init_optical_flow(prev_gray, roi)
    bbox = roi
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bbox_new, p0_new = update_optical_flow(prev_gray, gray, p0)
        vis = frame.copy()
        if bbox_new is not None:
            bbox = bbox_new
            p0 = p0_new
            x, y, w, h = bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(vis, "Optical Flow",
                        (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            x, y, w, h = bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 1)
            cv2.putText(vis, "Optical Flow lost",
                        (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        prev_gray = gray
        cv2.imshow("Tracking - Optical Flow", vis)
        key = cv2.waitKey(25) & 0xFF
        if key == 27:
            break
    cap.release()
    cv2.destroyWindow("Tracking - Optical Flow")

def run_kcf():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    roi, first_frame = select_roi(cap, "KCF")
    if roi is None:
        cap.release()
        return
    tracker = create_kcf_tracker()
    tracker.init(first_frame, roi)
    vis_first = first_frame.copy()
    x, y, w, h = map(int, roi)
    cv2.rectangle(vis_first, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(vis_first, "KCF (initial)",
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("Tracking - KCF", vis_first)
    cv2.waitKey(500)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ok, bbox = tracker.update(frame)
        vis = frame.copy()
        if ok:
            x, y, w, h = bbox
            x, y, w, h = int(x), int(y), int(w), int(h)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(vis, "KCF",
                        (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(vis, "KCF - lost",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.imshow("Tracking - KCF", vis)
        key = cv2.waitKey(25) & 0xFF
        if key == 27:  # ESC
            break
    cap.release()
    cv2.destroyWindow("Tracking - KCF")

def main():
    print("CSRT  is running")
    run_csrt()
    print("Optical Flow  is running")
    run_optical_flow()
    print("KCF is running")
    run_kcf()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
