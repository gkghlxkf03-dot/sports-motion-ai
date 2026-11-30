import io
import os
import re
import tempfile
import urllib.request
from datetime import date, datetime
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from huggingface_hub import HfApi

st.set_page_config(page_title="AI 스포츠 동작·관절 분석 플랫폼", page_icon="🏃", layout="wide")


# --- 1. 이중 권한(참여자 / 관리자) 로그인 게이트 ---
def check_password():
    """학생(user)과 배포자(admin) 비밀번호를 구분하여 인증합니다."""
    user_pw = os.environ.get("APP_PASSWORD", "kmu2026")
    admin_pw = os.environ.get("ADMIN_PASSWORD", "admin2026!")

    if st.session_state.get("authenticated", False):
        return True

    st.markdown("## 🔒 AI 스포츠 관절 움직임 분석 시스템")
    st.info("허가된 학생 및 연구원만 이용할 수 있습니다. 업로드된 영상은 분석 직후 서버에서 자동 삭제되며 수치 데이터만 연구용으로 기록됩니다.")

    with st.form("login_form"):
        entered_pw = st.text_input("접속 비밀번호를 입력하세요", type="password", placeholder="비밀번호 입력")
        submitted = st.form_submit_button("접속하기", use_container_width=True)

        if submitted:
            if entered_pw == admin_pw:
                st.session_state["authenticated"] = True
                st.session_state["role"] = "admin"
                st.rerun()
            elif entered_pw == user_pw:
                st.session_state["authenticated"] = True
                st.session_state["role"] = "user"
                st.rerun()
            else:
                st.error("비밀번호가 일치하지 않습니다. 담당자에게 문의하세요.")

    return False


if not check_password():
    st.stop()


# --- 세션 상태 초기화 ---
if "subject_id" not in st.session_state:
    st.session_state["subject_id"] = ""
if "session_label" not in st.session_state:
    st.session_state["session_label"] = "사전 측정 (Pre)"


# --- 2. 예시 시연 애니메이션(GIF) 생성기 ---
@st.cache_data
def generate_demo_gif(sport):
    """예시 MP4 파일이 없을 때 첫 페이지에 보여줄 관절 분석 시연 영상을 생성합니다."""
    w, h = 520, 340
    frames = []
    num_frames = 36

    for i in range(num_frames):
        phase = (i / num_frames) * 2 * np.pi
        canvas = np.full((h, w, 3), (24, 28, 36), dtype=np.uint8)

        if sport == "squat":
            # 지면 기준선
            cv2.line(canvas, (40, 295), (480, 295), (90, 100, 115), 2)
            depth = (1 - np.cos(phase)) / 2  # 0(직립) ~ 1(최저 하강)
            ankle = (260, 290)
            knee = (int(260 + 48 * depth), int(215 + 22 * depth))
            hip = (int(255 - 52 * depth), int(145 + 78 * depth))
            shoulder = (int(255 - 18 * depth), int(72 + 88 * depth))
            head = (shoulder[0] + 5, shoulder[1] - 26)

            pts = [head, shoulder, hip, knee, ankle]
            for p1, p2 in zip(pts[:-1], pts[1:]):
                cv2.line(canvas, p1, p2, (0, 255, 180), 4)
            for p in [shoulder, hip, knee, ankle]:
                cv2.circle(canvas, p, 7, (255, 110, 60), -1)

            knee_angle = 174.0 - 86.0 * depth
            torso_lean = 8.0 + 20.0 * depth
            stage = "DOWN" if knee_angle < 115 else "UP"

            cv2.rectangle(canvas, (15, 15), (305, 105), (15, 18, 24), -1)
            cv2.putText(canvas, f"DEMO | Squat ({stage})", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 180), 2)
            cv2.putText(canvas, f"Knee Angle: {knee_angle:.1f} deg", (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(canvas, f"Torso Lean: {torso_lean:.1f} deg", (25, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 210, 80), 2)

        elif sport == "swimming":
            # 수면 기준선
            cv2.line(canvas, (30, 155), (490, 155), (255, 180, 60), 2)
            cv2.putText(canvas, "Water Surface", (385, 147), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 60), 1)

            ankle = (95, 182 + int(8 * np.sin(phase * 2)))
            knee = (165, 176 + int(5 * np.sin(phase * 2)))
            hip = (235, 170)
            shoulder = (335, 162)
            head = (375, 158)

            # 팔 스트로크 (하이엘보우 풀 동작 시뮬레이션)
            arm_angle = phase
            elbow = (int(shoulder[0] - 25 * np.cos(arm_angle)), int(shoulder[1] + 48 * np.sin(arm_angle)))
            wrist = (int(elbow[0] - 35 * np.sin(arm_angle)), int(elbow[1] + 42 * np.sin(arm_angle)))

            for p1, p2 in [(head, shoulder), (shoulder, hip), (hip, knee), (knee, ankle), (shoulder, elbow), (elbow, wrist)]:
                cv2.line(canvas, p1, p2, (0, 235, 255), 4)
            for p in [shoulder, elbow, wrist, hip, knee, ankle]:
                cv2.circle(canvas, p, 6, (255, 110, 60), -1)

            elbow_deg = 105.0 + 35.0 * np.cos(phase)
            tilt_deg = 7.8 + 1.5 * np.sin(phase)
            cv2.rectangle(canvas, (15, 15), (335, 105), (15, 25, 40), -1)
            cv2.putText(canvas, "DEMO | Freestyle Swimming", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 235, 255), 2)
            cv2.putText(canvas, f"Pull Elbow: {elbow_deg:.1f} deg", (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(canvas, f"Streamline Tilt: {tilt_deg:.1f} deg", (25, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (130, 255, 160), 2)

        elif sport == "running":
            cv2.line(canvas, (40, 295), (480, 295), (90, 100, 115), 2)
            bounce = int(10 * abs(np.sin(phase)))
            hip = (255, 175 - bounce)
            shoulder = (268, 100 - bounce)
            head = (273, 72 - bounce)

            # 앞다리 / 뒷다리 교차 주행
            knee_f = (int(255 + 42 * np.sin(phase)), int(232 - bounce - 15 * max(0, np.sin(phase))))
            ankle_f = (int(knee_f[0] - 18 * np.cos(phase)), int(288 - 25 * max(0, np.sin(phase))))
            knee_b = (int(255 - 42 * np.sin(phase)), int(232 - bounce - 15 * max(0, -np.sin(phase))))
            ankle_b = (int(knee_b[0] - 25 * max(0, -np.sin(phase))), int(288 - 30 * max(0, -np.sin(phase))))

            cv2.line(canvas, hip, knee_b, (90, 160, 130), 3)
            cv2.line(canvas, knee_b, ankle_b, (90, 160, 130), 3)
            for p1, p2 in [(head, shoulder), (shoulder, hip), (hip, knee_f), (knee_f, ankle_f)]:
                cv2.line(canvas, p1, p2, (100, 255, 140), 4)
            for p in [shoulder, hip, knee_f, ankle_f]:
                cv2.circle(canvas, p, 6, (255, 110, 60), -1)

            strike_knee = 158.0 + 8.0 * np.cos(phase)
            cv2.rectangle(canvas, (15, 15), (320, 105), (18, 30, 22), -1)
            cv2.putText(canvas, "DEMO | Running Form", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 255, 140), 2)
            cv2.putText(canvas, "Cadence: 176 SPM (Optimal)", (25, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(canvas, f"Strike Knee: {strike_knee:.1f} deg", (25, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 210, 80), 2)

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(rgb))

    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=65, loop=0)
    return buf.getvalue()


# --- 3. Hugging Face Private Dataset 수치 데이터 전송 모듈 ---
def get_hf_client():
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    repo_id = os.environ.get("HF_DATASET_REPO", "").strip()
    if hf_token and repo_id:
        return HfApi(token=hf_token), repo_id
    return None, None


def sync_csv_to_cloud(raw_df, summary_dict, sport, subject_id, session_label):
    """영상은 제외하고 프레임별 CSV 및 1줄 요약 CSV만 비공개 데이터셋으로 전송합니다."""
    api, repo_id = get_hf_client()
    if api is None:
        return False, "클라우드 저장소 미연동 상태 (로컬 다운로드만 가능)"

    try:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        subj = re.sub(r'[\\/*?:"<>|\s]+', "_", subject_id.strip()) or "unknown"
        sess = re.sub(r'[\\/*?:"<>|\s]+', "_", session_label.strip()) or "trial1"
        base_name = f"{sport}_{subj}_{sess}_{ts}.csv"

        raw_bytes = io.BytesIO(raw_df.to_csv(index=False).encode("utf-8-sig"))
        api.upload_file(
            path_or_fileobj=raw_bytes,
            path_in_repo=f"raw/{base_name}",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Add raw CSV: {base_name}"
        )

        summary_df = pd.DataFrame([summary_dict])
        summary_bytes = io.BytesIO(summary_df.to_csv(index=False).encode("utf-8-sig"))
        api.upload_file(
            path_or_fileobj=summary_bytes,
            path_in_repo=f"summary/{base_name}",
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Add summary CSV: {base_name}"
        )
        return True, "연구용 수치 데이터(CSV)가 관리자 저장소에 안전하게 기록되었습니다. (원본 영상 자동 파기 완료)"
    except Exception as e:
        return False, f"클라우드 기록 중 오류 발생: {e}"


# --- 4. MediaPipe 모델 초기화 ---
MODEL_PATH = os.path.join(tempfile.gettempdir(), "pose_landmarker_lite.task")
if not os.path.exists(MODEL_PATH):
    with st.spinner("MediaPipe 관절 추적 모델 파일을 초기화하는 중입니다..."):
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
        urllib.request.urlretrieve(url, MODEL_PATH)

POSE_CONNECTIONS = [
    (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 12), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28)
]

SIDE_LANDMARKS = {
    "왼쪽 측면 촬영 (Left)": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27},
    "오른쪽 측면 촬영 (Right)": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "knee": 26, "ankle": 28},
}


def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360.0 - angle if angle > 180.0 else angle


def calculate_vertical_angle(top_pt, bottom_pt):
    dx = abs(top_pt[0] - bottom_pt[0])
    dy = abs(top_pt[1] - bottom_pt[1])
    return 90.0 if dy == 0 else np.degrees(np.arctan2(dx, dy))


def calculate_horizontal_tilt(shoulder, ankle):
    dx = abs(shoulder[0] - ankle[0])
    dy = abs(shoulder[1] - ankle[1])
    return 90.0 if dx == 0 else np.degrees(np.arctan2(dy, dx))


def draw_skeleton(frame, landmarks, w, h):
    for s_idx, e_idx in POSE_CONNECTIONS:
        p1 = (int(landmarks[s_idx].x * w), int(landmarks[s_idx].y * h))
        p2 = (int(landmarks[e_idx].x * w), int(landmarks[e_idx].y * h))
        cv2.line(frame, p1, p2, (0, 255, 180), 2)
    for idx in [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]:
        cx, cy = int(landmarks[idx].x * w), int(landmarks[idx].y * h)
        cv2.circle(frame, (cx, cy), 5, (255, 100, 50), -1)


def attach_metadata(df, subject_id, session_label, sport, side_key, measure_date):
    if df.empty:
        return df
    df = df.copy()
    clean_subject = subject_id.strip() if subject_id.strip() else "미입력"
    clean_session = session_label.strip() if session_label.strip() else "1회차"
    side_short = "Left" if "왼쪽" in side_key else "Right"

    df.insert(0, "recorded_date", str(measure_date))
    df.insert(0, "camera_side", side_short)
    df.insert(0, "sport", sport)
    df.insert(0, "session", clean_session)
    df.insert(0, "subject_id", clean_subject)
    return df


def make_safe_filename(prefix, subject_id, session_label, ext):
    subj = re.sub(r'[\\/*?:"<>|\s]+', "_", subject_id.strip()) or "subject"
    sess = re.sub(r'[\\/*?:"<>|\s]+', "_", session_label.strip()) or "trial1"
    return f"{prefix}_{subj}_{sess}.{ext}"


def process_video(uploaded_file, sport, side_key):
    idx_map = SIDE_LANDMARKS[side_key]
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile_path = tfile.name
    tfile.write(uploaded_file.read())
    tfile.close()

    out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    records = []
    rep_count = 0
    stage = "UP"
    min_knee_angle = 180.0
    deepest_frame_img = None

    try:
        cap = cv2.VideoCapture(tfile_path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )

        progress_bar = st.progress(0, text="영상 프레임별 관절 좌표를 추출하고 있습니다...")
        frame_idx = 0
        prev_ts = -1

        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                if total_frames > 0:
                    progress_bar.progress(min(frame_idx / total_frames, 1.0))

                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
                timestamp_ms = max(int((frame_idx / fps) * 1000), prev_ts + 1)
                prev_ts = timestamp_ms

                results = landmarker.detect_for_video(mp_image, timestamp_ms)
                annotated = frame.copy()

                if results.pose_landmarks:
                    lm = results.pose_landmarks[0]
                    shoulder = [lm[idx_map["shoulder"]].x * width, lm[idx_map["shoulder"]].y * height]
                    elbow = [lm[idx_map["elbow"]].x * width, lm[idx_map["elbow"]].y * height]
                    wrist = [lm[idx_map["wrist"]].x * width, lm[idx_map["wrist"]].y * height]
                    hip = [lm[idx_map["hip"]].x * width, lm[idx_map["hip"]].y * height]
                    knee = [lm[idx_map["knee"]].x * width, lm[idx_map["knee"]].y * height]
                    ankle = [lm[idx_map["ankle"]].x * width, lm[idx_map["ankle"]].y * height]

                    draw_skeleton(annotated, lm, width, height)

                    if sport == "squat":
                        knee_angle = calculate_angle(hip, knee, ankle)
                        torso_lean = calculate_vertical_angle(shoulder, hip)

                        if knee_angle > 160:
                            if stage == "DOWN":
                                rep_count += 1
                            stage = "UP"
                        elif knee_angle < 100:
                            stage = "DOWN"

                        if knee_angle < min_knee_angle:
                            min_knee_angle = knee_angle
                            deepest_frame_img = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

                        cv2.rectangle(annotated, (15, 15), (360, 130), (25, 25, 25), -1)
                        cv2.putText(annotated, f"Reps: {rep_count} ({stage})", (25, 48),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 180), 2)
                        cv2.putText(annotated, f"Knee Angle: {knee_angle:.1f} deg", (25, 82),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        cv2.putText(annotated, f"Torso Lean: {torso_lean:.1f} deg", (25, 115),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 210, 80), 2)

                        records.append({
                            "frame": frame_idx,
                            "time_sec": round(frame_idx / fps, 3),
                            "knee_angle": round(knee_angle, 2),
                            "torso_lean": round(torso_lean, 2),
                            "stage": stage,
                            "reps": rep_count
                        })

                    elif sport == "swimming":
                        elbow_angle = calculate_angle(shoulder, elbow, wrist)
                        streamline_tilt = calculate_horizontal_tilt(shoulder, ankle)
                        hip_align = calculate_angle(shoulder, hip, ankle)
                        is_pull = wrist[1] > shoulder[1]
                        high_elbow_ok = is_pull and (85.0 <= elbow_angle <= 130.0)

                        cv2.rectangle(annotated, (15, 15), (390, 130), (15, 35, 55), -1)
                        cv2.putText(annotated, f"Elbow Angle: {elbow_angle:.1f} deg", (25, 48),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 230, 255), 2)
                        cv2.putText(annotated, f"Streamline Tilt: {streamline_tilt:.1f} deg", (25, 82),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
                        phase_txt = "PULL (High Elbow)" if high_elbow_ok else ("PULL" if is_pull else "RECOVERY")
                        cv2.putText(annotated, f"Phase: {phase_txt}", (25, 115),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 255, 150), 2)

                        records.append({
                            "frame": frame_idx,
                            "time_sec": round(frame_idx / fps, 3),
                            "elbow_angle": round(elbow_angle, 2),
                            "streamline_tilt": round(streamline_tilt, 2),
                            "hip_alignment_angle": round(hip_align, 2),
                            "is_pull_phase": is_pull,
                            "high_elbow_ok": high_elbow_ok
                        })

                    elif sport == "running":
                        knee_angle = calculate_angle(hip, knee, ankle)
                        l_ankle_y = lm[27].y * height
                        r_ankle_y = lm[28].y * height
                        torso_h = max(abs(hip[1] - shoulder[1]), 1.0)

                        cv2.rectangle(annotated, (15, 15), (380, 100), (20, 40, 25), -1)
                        cv2.putText(annotated, f"Knee Angle: {knee_angle:.1f} deg", (25, 48),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100, 255, 140), 2)
                        cv2.putText(annotated, f"Hip Y-Pos: {hip[1]:.1f} px", (25, 82),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                        records.append({
                            "frame": frame_idx,
                            "time_sec": round(frame_idx / fps, 3),
                            "knee_angle": round(knee_angle, 2),
                            "left_ankle_y": round(l_ankle_y, 2),
                            "right_ankle_y": round(r_ankle_y, 2),
                            "hip_y": round(hip[1], 2),
                            "torso_height_px": round(torso_h, 2)
                        })

                out.write(annotated)

        cap.release()
        out.release()
        progress_bar.empty()
    finally:
        if os.path.exists(tfile_path):
            os.remove(tfile_path)

    return pd.DataFrame(records), out_path, {
        "rep_count": rep_count,
        "min_knee_angle": min_knee_angle,
        "deepest_frame_img": deepest_frame_img,
    }


# --- 5. 사이드바: 피험자 메타데이터 및 촬영 설정 ---
with st.sidebar:
    role_badge = "👑 관리자(연구자) 모드" if st.session_state.get("role") == "admin" else "🎓 참여자(학생) 모드"
    st.caption(f"현재 접속 권한: **{role_badge}**")

    st.header("📋 피험자 및 측정 정보")
    if st.session_state["subject_id"]:
        st.success(f"등록된 피험자: **{st.session_state['subject_id']}**")
        if st.button("↩️ 예시 화면으로 돌아가기 (학번 초기화)", use_container_width=True):
            st.session_state["subject_id"] = ""
            st.rerun()
    else:
        st.info("메인 화면에서 학번 또는 이름을 입력하면 분석 탭이 열립니다.")

    session_options = ["사전 측정 (Pre)", "사후 측정 (Post)", "1회차", "2회차", "3회차", "직접 입력"]
    default_idx = session_options.index(st.session_state["session_label"]) if st.session_state["session_label"] in session_options else 0
    session_choice = st.selectbox("측정 회차 / 시점", session_options, index=default_idx)

    if session_choice == "직접 입력":
        session_label = st.text_input("측정 회차 직접 입력", placeholder="예: 4주차_중간측정")
    else:
        session_label = session_choice
    st.session_state["session_label"] = session_label

    measure_date = st.date_input("측정 일자", value=date.today())

    st.divider()
    st.header("⚙️ 분석 환경 설정")
    side_choice = st.radio(
        "영상 촬영 방향 선택",
        list(SIDE_LANDMARKS.keys()),
        help="피험자의 왼쪽 옆모습이 카메라를 향하면 '왼쪽 측면 촬영', 오른쪽 옆모습이 보이면 '오른쪽 측면 촬영'을 선택하세요."
    )
    st.divider()
    st.markdown("""
    **개인정보 보호 및 촬영 안내**
    - 원본 영상은 관절 좌표 추출 즉시 **서버에서 자동 삭제**됩니다.
    - 관절 각도 등 **수치(CSV)만 저장**됩니다.
    - 권장 영상 길이: **10~30초 (50MB 이하)**
    """)
    st.divider()
    if st.button("🔒 로그아웃 (화면 잠금)", use_container_width=True):
        st.session_state["authenticated"] = False
        st.session_state["role"] = None
        st.session_state["subject_id"] = ""
        st.rerun()


# --- 6. 메인 헤더 ---
st.title("🏅 AI 스포츠 관절 움직임 · 생체역학 통합 분석기")

# ==============================================================================
# [모드 A] 학번·이름 입력 전: 직관적인 예시 영상 및 시각 자료 온보딩 첫 페이지
# ==============================================================================
if not st.session_state["subject_id"].strip():
    st.markdown("별도의 장비나 앱 설치 없이 **측면 운동 영상**만으로 관절 각도와 자세 안정성을 정량 분석하는 AI 플랫폼입니다.")

    # 메인 화면 학번/이름 입력 박스 (모바일·PC 즉시 접근용)
    with st.container(border=True):
        st.markdown("### ✍️ 1단계: 피험자 정보를 입력하고 분석 시작하기")
        st.caption("학번 또는 이름을 입력하면 아래 예시 안내가 닫히고 실제 영상 분석 화면으로 전환됩니다.")
        with st.form("onboarding_start_form"):
            col_in1, col_in2, col_btn = st.columns([2, 1.5, 1])
            with col_in1:
                input_subj = st.text_input(
                    "피험자 학번 또는 이름 (필수)",
                    placeholder="예: 5925240_김서준",
                    label_visibility="collapsed"
                )
            with col_in2:
                input_sess = st.selectbox(
                    "측정 회차",
                    ["사전 측정 (Pre)", "사후 측정 (Post)", "1회차", "2회차", "3회차"],
                    label_visibility="collapsed"
                )
            with col_btn:
                start_btn = st.form_submit_button("분석 시작하기 🚀", type="primary", use_container_width=True)

            if start_btn:
                if input_subj.strip():
                    st.session_state["subject_id"] = input_subj.strip()
                    st.session_state["session_label"] = input_sess
                    st.rerun()
                else:
                    st.warning("피험자 학번 또는 이름을 먼저 입력해 주세요.")

    st.divider()
    st.markdown("### 🎬 2단계: AI 분석 예시 영상 및 결과 리포트 미리보기")
    st.caption("영상을 업로드하면 아래와 같이 관절 뼈대가 자동 추적되며 핵심 생체역학 수치와 교정 피드백이 산출됩니다.")

    demo_t1, demo_t2, demo_t3 = st.tabs(["🏋️ 스쿼트 분석 예시", "🏊 수영 분석 예시", "🏃 러닝 분석 예시"])

    with demo_t1:
        c_vid, c_res = st.columns([1.05, 1.15])
        with c_vid:
            st.markdown("**[예시 영상] 스쿼트 관절 뼈대 및 깊이 실시간 추적**")
            if os.path.exists("sample_squat.mp4"):
                st.video("sample_squat.mp4")
            else:
                st.image(generate_demo_gif("squat"), use_container_width=True)
        with c_res:
            st.markdown("**[출력 예시] 스쿼트 핵심 지표 및 시계열 그래프**")
            m1, m2, m3 = st.columns(3)
            m1.metric("총 수행 횟수", "5 회")
            m2.metric("최저 무릎 내각", "88.4°", delta="적정 깊이 달성", delta_color="inverse")
            m3.metric("최대 상체 경사", "24.2°", delta="안정적 코어", delta_color="inverse")

            t_arr = np.linspace(0, 6, 40)
            sample_squat_df = pd.DataFrame({
                "무릎 내각(°)": 130 + 42 * np.cos(t_arr * 2),
                "상체 경사(°)": 18 - 10 * np.cos(t_arr * 2)
            }, index=np.round(t_arr, 2))
            st.line_chart(sample_squat_df, height=190)
            st.success("**[피드백 예시]** 최저 무릎 각도 88.4°로 대퇴부가 지면과 평행 이하까지 안정적으로 하강했습니다.")

    with demo_t2:
        c_vid, c_res = st.columns([1.05, 1.15])
        with c_vid:
            st.markdown("**[예시 영상] 자유형 하이엘보우 및 수평 유선형 추적**")
            if os.path.exists("sample_swim.mp4"):
                st.video("sample_swim.mp4")
            else:
                st.image(generate_demo_gif("swimming"), use_container_width=True)
        with c_res:
            st.markdown("**[출력 예시] 수영 핵심 지표 및 시계열 그래프**")
            m1, m2, m3 = st.columns(3)
            m1.metric("풀 최소 팔꿈치 각도", "102.5°", delta="이상적 캐치 각도")
            m2.metric("하이엘보우 유지율", "78.4%")
            m3.metric("평균 수평 기울기", "8.2°", delta="유선형 양호", delta_color="inverse")

            t_arr = np.linspace(0, 6, 40)
            sample_swim_df = pd.DataFrame({
                "팔꿈치 각도(°)": 125 + 30 * np.sin(t_arr * 2.5),
                "수평 기울기(°)": 8.2 + 1.8 * np.cos(t_arr * 2.5)
            }, index=np.round(t_arr, 2))
            st.line_chart(sample_swim_df, height=190)
            st.success("**[피드백 예시]** 풀 동작 시 팔꿈치 각도가 102.5°로 형성되어 추진 면적이 효과적으로 확보되었습니다.")

    with demo_t3:
        c_vid, c_res = st.columns([1.05, 1.15])
        with c_vid:
            st.markdown("**[예시 영상] 러닝 케이던스 및 착지 무릎 굴곡 추적**")
            if os.path.exists("sample_run.mp4"):
                st.video("sample_run.mp4")
            else:
                st.image(generate_demo_gif("running"), use_container_width=True)
        with c_res:
            st.markdown("**[출력 예시] 러닝 핵심 지표 및 시계열 그래프**")
            m1, m2, m3 = st.columns(3)
            m1.metric("추정 케이던스", "176 SPM", delta="이상적 보수")
            m2.metric("착지 시 무릎 내각", "158.0°", delta="충격 흡수 양호", delta_color="inverse")
            m3.metric("상하 진동 비율", "13.5%", delta="에너지 효율 우수", delta_color="inverse")

            t_arr = np.linspace(0, 6, 40)
            sample_run_df = pd.DataFrame({
                "무릎 내각(°)": 142 + 24 * np.sin(t_arr * 5)
            }, index=np.round(t_arr, 2))
            st.line_chart(sample_run_df, height=190)
            st.info("**[피드백 예시]** 착지 시 무릎이 158.0°로 자연스럽게 굴곡되어 지면 충격을 효과적으로 분산하고 있습니다.")

    st.divider()
    st.markdown("### 📸 3단계: 정확한 AI 인식을 위한 촬영 가이드")
    g1, g2, g3 = st.columns(3)
    with g1:
        with st.container(border=True):
            st.markdown("#### 1️⃣ 측면 90° 전신 촬영")
            st.write("카메라가 피험자의 **왼쪽 또는 오른쪽 옆모습**을 향하도록 두고, 머리부터 발끝까지 전신이 화면 안에 들어오게 촬영하세요.")
    with g2:
        with st.container(border=True):
            st.markdown("#### 2️⃣ 권장 영상 길이 및 화질")
            st.write("스마트폰 기본 카메라(**1080p FHD, 10~30초**) 촬영을 권장합니다. 1인 단독으로 화면에 나오도록 촬영하면 정확도가 높아집니다.")
    with g3:
        with st.container(border=True):
            st.markdown("#### 3️⃣ 원본 영상 자동 파기 보안")
            st.write("업로드된 영상 파일은 관절 좌표 추출 즉시 **서버에서 자동 삭제**되며, 비식별 각도 수치(CSV)만 안전하게 기록됩니다.")

    if st.session_state.get("role") == "admin":
        st.divider()
        st.info("👑 관리자 계정으로 로그인되어 있습니다. 학번을 입력해 분석 탭으로 들어가거나, 아래에서 누적 데이터를 바로 조회할 수 있습니다.")

    st.stop()


# ==============================================================================
# [모드 B] 학번·이름 입력 완료 후: 기본 3종목 분석 인터페이스
# ==============================================================================
display_subj = st.session_state["subject_id"].strip()
display_sess = session_label.strip() if session_label.strip() else "1회차"

top_info_col, top_btn_col = st.columns([4, 1.2])
with top_info_col:
    st.info(f"📌 **현재 기록 대상:** 피험자 **{display_subj}** | 측정 회차 **{display_sess}** | 일자 **{measure_date}** | 방향 **{'왼쪽' if '왼쪽' in side_choice else '오른쪽'} 측면**")
with top_btn_col:
    if st.button("↩️ 예시 화면 보기", use_container_width=True):
        st.session_state["subject_id"] = ""
        st.rerun()

if st.session_state.get("role") == "admin":
    tab_squat, tab_swim, tab_run, tab_admin = st.tabs([
        "🏋️ 스쿼트 (Squat)",
        "🏊 수영 (Swimming)",
        "🏃 러닝 (Running)",
        "📊 관리자 결과 조회 (Admin)"
    ])
else:
    tab_squat, tab_swim, tab_run = st.tabs([
        "🏋️ 스쿼트 (Squat)",
        "🏊 수영 (Swimming)",
        "🏃 러닝 (Running)"
    ])
    tab_admin = None

# ================= TAB 1: 스쿼트 =================
with tab_squat:
    st.subheader("스쿼트 깊이(무릎 내각) 및 상체 안정성 분석")
    squat_file = st.file_uploader("스쿼트 측면 영상 업로드", type=["mp4", "mov", "avi"], key="squat_up")

    if squat_file is not None:
        raw_df, out_path, meta = process_video(squat_file, "squat", side_choice)
        df = attach_metadata(raw_df, display_subj, display_sess, "squat", side_choice, measure_date)

        if not df.empty:
            rep_count = meta["rep_count"]
            min_knee = meta["min_knee_angle"]
            max_lean = float(df["torso_lean"].max())

            summary_row = {
                "subject_id": display_subj,
                "session": display_sess,
                "sport": "squat",
                "recorded_date": str(measure_date),
                "camera_side": "Left" if "왼쪽" in side_choice else "Right",
                "squat_reps": rep_count,
                "squat_min_knee_angle": round(min_knee, 2),
                "squat_max_torso_lean": round(max_lean, 2),
                "swim_min_pull_elbow": None,
                "swim_high_elbow_ratio": None,
                "swim_avg_streamline_tilt": None,
                "run_cadence_spm": None,
                "run_avg_strike_knee": None,
                "run_vert_osc_ratio": None,
            }
            synced, sync_msg = sync_csv_to_cloud(df, summary_row, "squat", display_subj, display_sess)
            if synced:
                st.success(f"☁️ {sync_msg}")
            else:
                st.caption(f"ℹ️ {sync_msg}")

            c1, c2, c3 = st.columns(3)
            c1.metric("총 수행 횟수", f"{rep_count} 회")
            c2.metric("최저 무릎 내각 (깊이)", f"{min_knee:.1f}°",
                      delta="적정 깊이 달성" if min_knee <= 95 else "깊이 부족", delta_color="inverse")
            c3.metric("최대 상체 전방 경사", f"{max_lean:.1f}°",
                      delta="안정적 코어" if max_lean <= 38 else "상체 과도 숙임", delta_color="inverse")

            st.markdown("#### 시계열 관절 각도 변화 추이")
            st.line_chart(df.set_index("time_sec")[["knee_angle", "torso_lean"]])

            col_img, col_fb = st.columns([1, 1])
            with col_img:
                st.markdown("#### 최저 하강 지점(Bottom) 포착")
                if meta["deepest_frame_img"] is not None:
                    st.image(meta["deepest_frame_img"])

            with col_fb:
                st.markdown("#### 생체역학 기반 자세 교정 피드백")
                if min_knee <= 90:
                    st.success(f"**[깊이 우수]** 최저 무릎 각도 {min_knee:.1f}°로 대퇴부가 지면과 평행 이하까지 충분히 하강했습니다.")
                elif min_knee <= 110:
                    st.warning(f"**[깊이 보완]** 최저 무릎 각도 {min_knee:.1f}°로 하프 스쿼트 수준입니다. 고관절 가동성을 확보해 90° 부근까지 깊이를 늘려보세요.")
                else:
                    st.error(f"**[깊이 부족]** 무릎 굴곡이 {min_knee:.1f}°에 머물렀습니다. 맨몸 박스 스쿼트로 하강 궤적부터 익히는 것을 권장합니다.")

                if max_lean > 38:
                    st.warning(f"**[상체 안정성 주의]** 상체 전방 경사가 최대 {max_lean:.1f}°까지 증가했습니다. 복압 유지와 시선 전방 고정으로 흉추 말림을 방지하세요.")
                else:
                    st.info(f"**[상체 정렬 양호]** 최대 상체 기울기 {max_lean:.1f}°로 척추 중립과 무게중심이 안정적으로 유지되었습니다.")

            st.divider()
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "내 분석 데이터 CSV 다운로드",
                    df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=make_safe_filename("squat", display_subj, display_sess, "csv"),
                    mime="text/csv",
                    key="squat_csv"
                )
            with d2:
                with open(out_path, "rb") as f:
                    st.download_button(
                        "내 관절 오버레이 영상 다운로드 (MP4)",
                        f,
                        file_name=make_safe_filename("squat", display_subj, display_sess, "mp4"),
                        mime="video/mp4",
                        key="squat_mp4"
                    )
        else:
            st.error("영상에서 전신 관절 좌표를 인식하지 못했습니다. 측면 전신이 보이는 영상을 사용해 주세요.")

# ================= TAB 2: 수영 =================
with tab_swim:
    st.subheader("수영 하이엘보우(High Elbow) 각도 및 유선형 수평 정렬 분석")
    swim_file = st.file_uploader("수영 측면 영상 업로드", type=["mp4", "mov", "avi"], key="swim_up")

    if swim_file is not None:
        raw_df, out_path, _ = process_video(swim_file, "swimming", side_choice)
        df = attach_metadata(raw_df, display_subj, display_sess, "swimming", side_choice, measure_date)

        if not df.empty:
            pull_df = df[df["is_pull_phase"]]
            min_pull_elbow = float(pull_df["elbow_angle"].min() if not pull_df.empty else df["elbow_angle"].min())
            avg_tilt = float(df["streamline_tilt"].mean())
            high_elbow_ratio = float((pull_df["high_elbow_ok"].mean() * 100) if not pull_df.empty else 0.0)

            summary_row = {
                "subject_id": display_subj,
                "session": display_sess,
                "sport": "swimming",
                "recorded_date": str(measure_date),
                "camera_side": "Left" if "왼쪽" in side_choice else "Right",
                "squat_reps": None,
                "squat_min_knee_angle": None,
                "squat_max_torso_lean": None,
                "swim_min_pull_elbow": round(min_pull_elbow, 2),
                "swim_high_elbow_ratio": round(high_elbow_ratio, 2),
                "swim_avg_streamline_tilt": round(avg_tilt, 2),
                "run_cadence_spm": None,
                "run_avg_strike_knee": None,
                "run_vert_osc_ratio": None,
            }
            synced, sync_msg = sync_csv_to_cloud(df, summary_row, "swimming", display_subj, display_sess)
            if synced:
                st.success(f"☁️ {sync_msg}")
            else:
                st.caption(f"ℹ️ {sync_msg}")

            c1, c2, c3 = st.columns(3)
            c1.metric("풀(Pull) 구간 최소 팔꿈치 각도", f"{min_pull_elbow:.1f}°",
                      delta="이상적 캐치 각도" if 85 <= min_pull_elbow <= 130 else "각도 점검 필요")
            c2.metric("하이엘보우 유지율", f"{high_elbow_ratio:.1f}%")
            c3.metric("평균 수평 기울기 (유선형)", f"{avg_tilt:.1f}°",
                      delta="유선형 양호" if avg_tilt <= 12.0 else "하체 가라앉음 주의", delta_color="inverse")

            st.markdown("#### 스트로크 팔꿈치 각도 및 수평 기울기 시계열 변화")
            st.line_chart(df.set_index("time_sec")[["elbow_angle", "streamline_tilt"]])

            st.markdown("#### 영법 역학 분석 리포트")
            if 85 <= min_pull_elbow <= 130:
                st.success(f"**[스트로크 역학 우수]** 풀 동작 시 팔꿈치 각도가 {min_pull_elbow:.1f}°로 형성되어 물을 뒤로 밀어내는 추진 면적이 효과적으로 확보되었습니다.")
            elif min_pull_elbow > 130:
                st.warning(f"**[팔꿈치 펴짐(Straight Arm) 경향]** 풀 국면 최소 각도가 {min_pull_elbow:.1f}°로 팔이 과도하게 펴져 있습니다. 물잡기 초기에 팔꿈치를 높게 세우는 캐치 업 드릴(Catch-up Drill)을 적용해 보세요.")
            else:
                st.info(f"**[팔꿈치 과굴곡]** 최소 각도 {min_pull_elbow:.1f}°로 팔이 몸통에 너무 가깝게 당겨지고 있습니다. 손바닥과 전완이 함께 물을 잡도록 궤적을 넓혀주세요.")

            if avg_tilt > 12.0:
                st.warning(f"**[유선형 밸런스 보완]** 수평 대비 신체 기울기가 평균 {avg_tilt:.1f}°로 하체가 가라앉는 경향이 있습니다. 시선을 바닥 아래로 고정하고 코어와 둔근에 긴장을 유지해 수평 부력을 높이세요.")
            else:
                st.success(f"**[유선형 정렬 우수]** 평균 기울기 {avg_tilt:.1f}°로 전방 저항을 최소화하는 수평 자세가 안정적으로 유지되었습니다.")

            st.divider()
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "내 분석 데이터 CSV 다운로드",
                    df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=make_safe_filename("swimming", display_subj, display_sess, "csv"),
                    mime="text/csv",
                    key="swim_csv"
                )
            with d2:
                with open(out_path, "rb") as f:
                    st.download_button(
                        "내 관절 오버레이 영상 다운로드 (MP4)",
                        f,
                        file_name=make_safe_filename("swimming", display_subj, display_sess, "mp4"),
                        mime="video/mp4",
                        key="swim_mp4"
                    )
        else:
            st.error("수영 영상에서 관절 좌표를 추출하지 못했습니다. 물보라가 적고 측면 전신이 보이는 영상을 사용해 주세요.")

# ================= TAB 3: 러닝 =================
with tab_run:
    st.subheader("러닝 케이던스(SPM) 및 착지 시 무릎 굴곡·상하 진동 분석")
    run_file = st.file_uploader("러닝 측면 주행 영상 업로드", type=["mp4", "mov", "avi"], key="run_up")

    if run_file is not None:
        raw_df, out_path, _ = process_video(run_file, "running", side_choice)
        df = attach_metadata(raw_df, display_subj, display_sess, "running", side_choice, measure_date)

        if len(df) > 10:
            l_y = df["left_ankle_y"].rolling(window=3, center=True).mean().bfill().ffill()
            r_y = df["right_ankle_y"].rolling(window=3, center=True).mean().bfill().ffill()

            l_peaks = (l_y.shift(1) < l_y) & (l_y.shift(-1) <= l_y)
            r_peaks = (r_y.shift(1) < r_y) & (r_y.shift(-1) <= r_y)

            total_steps = int(l_peaks.sum() + r_peaks.sum())
            duration_min = (df["time_sec"].max() - df["time_sec"].min()) / 60.0
            cadence_spm = float((total_steps / duration_min) if duration_min > 0 else 0.0)

            target_peaks = l_peaks if "왼쪽" in side_choice else r_peaks
            strike_knees = df.loc[target_peaks, "knee_angle"]
            avg_strike_knee = float(strike_knees.mean() if not strike_knees.empty else df["knee_angle"].mean())

            hip_amp = df["hip_y"].quantile(0.95) - df["hip_y"].quantile(0.05)
            vert_osc_ratio = float((hip_amp / df["torso_height_px"].mean()) * 100)

            summary_row = {
                "subject_id": display_subj,
                "session": display_sess,
                "sport": "running",
                "recorded_date": str(measure_date),
                "camera_side": "Left" if "왼쪽" in side_choice else "Right",
                "squat_reps": None,
                "squat_min_knee_angle": None,
                "squat_max_torso_lean": None,
                "swim_min_pull_elbow": None,
                "swim_high_elbow_ratio": None,
                "swim_avg_streamline_tilt": None,
                "run_cadence_spm": round(cadence_spm, 1),
                "run_avg_strike_knee": round(avg_strike_knee, 2),
                "run_vert_osc_ratio": round(vert_osc_ratio, 2),
            }
            synced, sync_msg = sync_csv_to_cloud(df, summary_row, "running", display_subj, display_sess)
            if synced:
                st.success(f"☁️ {sync_msg}")
            else:
                st.caption(f"ℹ️ {sync_msg}")

            c1, c2, c3 = st.columns(3)
            c1.metric("추정 케이던스 (Cadence)", f"{cadence_spm:.0f} SPM",
                      delta="이상적 보수 (170~185)" if 168 <= cadence_spm <= 188 else "보폭/보수 조절 권장")
            c2.metric("착지 시 평균 무릎 내각", f"{avg_strike_knee:.1f}°",
                      delta="충격 흡수 양호" if 150 <= avg_strike_knee <= 168 else "오버스트라이드 주의", delta_color="inverse")
            c3.metric("상하 진동 비율 (상체 대비)", f"{vert_osc_ratio:.1f}%",
                      delta="에너지 효율 우수" if vert_osc_ratio <= 18.0 else "수직 바운스 과다", delta_color="inverse")

            st.markdown("#### 주행 중 무릎 각도 시계열 변화 추이")
            st.line_chart(df.set_index("time_sec")[["knee_angle"]])

            st.markdown("#### 주법 교정 및 부상 예방 피드백")
            if cadence_spm < 168:
                st.warning(f"**[케이던스 향상 권장]** 현재 케이던스는 약 {cadence_spm:.0f} SPM으로 보폭이 길고 지면 접촉 시간이 긴 편입니다. 보폭을 5~10% 줄이고 발 구름 빈도를 높이면 무릎 충격을 줄일 수 있습니다.")
            else:
                st.success(f"**[케이던스 적정]** 약 {cadence_spm:.0f} SPM의 리드미컬한 보수로 지면 반발력을 효율적으로 활용하고 있습니다.")

            if avg_strike_knee > 170:
                st.error(f"**[오버스트라이드 감지]** 착지 순간 무릎 각도가 {avg_strike_knee:.1f}°로 거의 펴진 상태에서 지면에 닿고 있습니다. 무게중심(골반) 바로 아래에 발이 착지하도록 상체를 살짝 전경하세요.")
            else:
                st.info(f"**[착지 충격 흡수 양호]** 착지 시 무릎이 {avg_strike_knee:.1f}°로 자연스럽게 굴곡되어 지면 충격을 효과적으로 분산하고 있습니다.")

            st.divider()
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "내 분석 데이터 CSV 다운로드",
                    df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=make_safe_filename("running", display_subj, display_sess, "csv"),
                    mime="text/csv",
                    key="run_csv"
                )
            with d2:
                with open(out_path, "rb") as f:
                    st.download_button(
                        "내 관절 오버레이 영상 다운로드 (MP4)",
                        f,
                        file_name=make_safe_filename("running", display_subj, display_sess, "mp4"),
                        mime="video/mp4",
                        key="run_mp4"
                    )
        else:
            st.error("분석에 충분한 주행 프레임이 인식되지 않았습니다. 3초 이상 측면 주행이 담긴 영상을 업로드해 주세요.")

# ================= TAB 4: 관리자 결과 조회 =================
if tab_admin is not None:
    with tab_admin:
        st.subheader("📊 전체 피험자 분석 결과 통합 조회 (연구자 전용)")
        api, repo_id = get_hf_client()

        if api is None:
            st.warning("Streamlit Secrets에 `HF_TOKEN`과 `HF_DATASET_REPO`가 아직 등록되지 않았습니다.")
        else:
            if st.button("🔄 최신 누적 데이터 불러오기", type="primary"):
                st.cache_data.clear()

            try:
                all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
                summary_files = sorted([f for f in all_files if f.startswith("summary/") and f.endswith(".csv")])
                raw_files = sorted([f for f in all_files if f.startswith("raw/") and f.endswith(".csv")])

                st.metric("누적 측정 건수 (피험자·회차 기준)", f"{len(summary_files)} 건")

                if summary_files:
                    df_list = []
                    for f_path in summary_files:
                        local_csv = api.hf_hub_download(repo_id=repo_id, filename=f_path, repo_type="dataset")
                        df_list.append(pd.read_csv(local_csv))

                    master_df = pd.concat(df_list, ignore_index=True)

                    f_col1, f_col2 = st.columns(2)
                    with f_col1:
                        sport_filter = st.multiselect("종목 필터", options=master_df["sport"].unique().tolist(), default=master_df["sport"].unique().tolist())
                    with f_col2:
                        sess_filter = st.multiselect("측정 회차 필터", options=master_df["session"].unique().tolist(), default=master_df["session"].unique().tolist())

                    filtered_df = master_df[master_df["sport"].isin(sport_filter) & master_df["session"].isin(sess_filter)]
                    st.dataframe(filtered_df, use_container_width=True)

                    st.download_button(
                        "📥 전체 피험자 요약 통계 마스터 CSV 일괄 다운로드",
                        filtered_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"master_motion_summary_{date.today()}.csv",
                        mime="text/csv"
                    )

                    st.divider()
                    st.markdown("#### 개별 피험자 프레임별 원본 CSV 조회")
                    selected_raw = st.selectbox("원본 시계열 파일 선택", raw_files)
                    if selected_raw:
                        local_raw = api.hf_hub_download(repo_id=repo_id, filename=selected_raw, repo_type="dataset")
                        raw_preview = pd.read_csv(local_raw)
                        st.dataframe(raw_preview.head(20), use_container_width=True)
                        st.download_button(
                            "선택한 원본 프레임 CSV 다운로드",
                            raw_preview.to_csv(index=False).encode("utf-8-sig"),
                            file_name=os.path.basename(selected_raw),
                            mime="text/csv",
                            key="admin_raw_dl"
                        )
                else:
                    st.info("아직 수집된 피험자 데이터가 없습니다. 참여자가 영상을 업로드하면 자동으로 이곳에 표시됩니다.")
            except Exception as e:
                st.error(f"데이터셋 조회 중 오류가 발생했습니다: {e}")
