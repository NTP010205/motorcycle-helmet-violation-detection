"""Still-image detection only: reuse TV1, inference settings and display palette."""
from collections import Counter
import hashlib,threading
import cv2
import numpy as np
import streamlit as st
from runtime import model_path,backend,GeometryAdapter
from src.detector.detect import HelmetDetector,FIVE_CLASS_NAMES
from engine import detection_text
from palette import class_bgr


def decode_image(data):
    # Decode via the existing OpenCV dependency. Ultralytics patches PIL.open
    # with a HEIF auto-install fallback, which must not run for corrupt uploads.
    if not (data.startswith(b'\xff\xd8\xff') or data.startswith(b'\x89PNG\r\n\x1a\n')):
        raise ValueError('Không đọc được ảnh. Hãy chọn file JPG/JPEG/PNG hợp lệ.')
    try:frame=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
    except cv2.error as exc:raise ValueError('Không đọc được ảnh JPG/JPEG/PNG.') from exc
    if frame is None:raise ValueError('Không đọc được ảnh JPG/JPEG/PNG.')
    return frame


@st.cache_resource(max_entries=1,show_spinner=False)
def image_detector(model_key,device):
    backend.verify_checkpoint(model_key)
    detector=HelmetDetector(model_path(model_key),class_names=FIVE_CLASS_NAMES,imgsz=640,device=device)
    detector._model=GeometryAdapter(detector._load_model())
    return detector,threading.Lock()


def render_image(frame,detections):
    """Use the video palette/text conventions, without frame footer or track IDs."""
    image=frame.copy()
    for d in detections:
        x1,y1,x2,y2=[round(d[k]) for k in ['x1','y1','x2','y2']]
        color=class_bgr(d['label'])
        cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
        cv2.putText(image,detection_text(d),(x1,max(14,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.43,color,1,cv2.LINE_AA)
    return image


def detect_image(data,model_key,device):
    frame=decode_image(data)
    detector,lock=image_detector(model_key,device)
    with lock:
        detections=detector.detect(frame,conf=.25)
        invalid=list(detector._model.invalid_boxes)
    rendered=render_image(frame,detections)
    ok,png=cv2.imencode('.png',rendered)
    if not ok:raise RuntimeError('Không mã hóa được PNG kết quả.')
    return dict(model=model_key,source_sha256=hashlib.sha256(data).hexdigest(),detections=detections,
                counts=dict(Counter(d['label'] for d in detections)),png=png.tobytes(),invalid_geometry=invalid)


def show_image_tab(model_key,device):
    st.caption('Chỉ detection YOLO: không tracking, không association, không tự sửa vai trò. '
               'Dùng model ở sidebar; cấu hình 640 / conf=0.25 / IoU=0.70. Các tùy chọn N frame và so sánh ba model chỉ áp dụng video.')
    upload=st.file_uploader('Chọn ảnh JPG / JPEG / PNG',type=['jpg','jpeg','png'],key='image_upload')
    if upload is None:return
    data=upload.getvalue()
    try:frame=decode_image(data)
    except ValueError as exc:
        st.error(str(exc));return
    request_key=(hashlib.sha256(data).hexdigest(),model_key,device)
    left,right=st.columns(2)
    with left:
        st.subheader('Ảnh gốc');st.image(frame,channels='BGR')
    if st.button('Nhận diện ảnh',type='primary',key='detect_image'):
        try:
            with st.spinner(f'Đang nhận diện ảnh bằng {model_key}…'):
                result=detect_image(data,model_key,device)
            st.session_state['image_result']=(request_key,result)
        except Exception as exc:
            st.session_state.pop('image_result',None)
            st.error(f'{type(exc).__name__}: {exc}')
    saved=st.session_state.get('image_result')
    if not saved or saved[0]!=request_key:
        with right:st.info(f'Nhấn Nhận diện ảnh để chạy {model_key} trên ảnh đang chọn.')
        return
    result=saved[1]
    with right:
        st.subheader(f'Kết quả ảnh · {result["model"]}')
        st.image(result['png'])
        st.download_button('Tải ảnh kết quả PNG',result['png'],f'{result["model"]}_result.png','image/png',key='image_png',on_click='ignore')
    if result['detections']:
        st.write(f"{len(result['detections'])} detection · {result['model']}")
        st.dataframe(result['detections'],hide_index=True)
        st.dataframe([dict(class_name=FIVE_CLASS_NAMES[i],count=result['counts'].get(FIVE_CLASS_NAMES[i],0)) for i in range(5)],hide_index=True)
    else:st.info('Không có detection ở conf=0.25. Điều này không chứng minh ảnh không có xe/người.')
    if result['invalid_geometry']:
        st.warning(f"Có {len(result['invalid_geometry'])} prediction không có diện tích hợp lệ nên không thể vẽ; chưa xác minh.")
    st.caption('Class và confidence là dự đoán; confidence không phải accuracy. Không tạo tracking ID cho ảnh.')
