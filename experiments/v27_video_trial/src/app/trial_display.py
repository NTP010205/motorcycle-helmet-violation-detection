"""Additional experimental views; raw detections and resolved evidence stay separate."""
import json
from PIL import Image, ImageDraw
import numpy as np
import streamlit as st
from src.app.presentation import normalize_result, render_frame, display_table

COLORS = {'motorcycle': '#38bdf8', 'pillion_helmet': '#4ade80',
          'pillion_no_helmet': '#fb923c', 'rider_helmet': '#a78bfa', 'rider_no_helmet': '#f87171'}

def raw_overlay(frame, detections):
    image = Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]))
    draw = ImageDraw.Draw(image)
    occupied = []
    for i, d in enumerate(detections, 1):
        xy = [d[k] for k in ['x1','y1','x2','y2']]
        color = COLORS.get(d['label'], 'white')
        draw.rectangle(xy, outline=color, width=3)
        text = f"{i}: {d['label']} {d['conf']:.3f}"
        text_box = draw.textbbox((0,0), text)
        tw, th = text_box[2], text_box[3] + 3
        x = max(0, min(xy[0], image.width-tw))
        y = max(0, min(xy[1]-th, image.height-th))
        # Keep overlapping predictions distinguishable; positions affect display only.
        for _ in range(max(1, image.height//th)):
            bounds = (x,y,x+tw,y+th)
            if not any(bounds[0]<b[2] and bounds[2]>b[0] and bounds[1]<b[3] and bounds[3]>b[1] for b in occupied):
                break
            y = (y+th) % max(1,image.height-th)
        occupied.append(bounds)
        draw.rectangle(bounds, fill='black')
        draw.text((x,y), text, fill=color)
    return image

def show_raw(frame, result):
    meta = result['experimental_model']
    st.subheader(f"TV1 thô · YOLOv8m {meta['name']}")
    st.caption(f"conf={meta['conf']} · imgsz={meta['imgsz']} · device={meta['device']} · SHA-256 {meta['sha256']}")
    st.image(raw_overlay(frame, result['tv1_raw_detections']), width='stretch')
    st.dataframe([{'class': k, 'số bbox': v} for k,v in result['tv1_class_counts'].items()], hide_index=True)
    with st.expander('Tọa độ, class và confidence TV1 gốc'):
        st.dataframe(result['tv1_raw_detections'], hide_index=True)
    st.caption('Đây là dự đoán TV1 trước kiểm tra TV2/association/recovery. Bằng chứng và REVIEW phía dưới là kết quả pipeline V22.')

def show_comparison(frame, results, name):
    st.header('So sánh cùng ảnh · V20 / V25')
    for column, (key, result) in zip(st.columns(2), results.items()):
        with column:
            show_raw(frame, result)
            rows = normalize_result(result, name, 'model')
            st.markdown('**Sau TV2–TV3 và safety guards V22**')
            st.image(render_frame(frame, rows), width='stretch')
            st.dataframe(display_table(rows), hide_index=True)
            st.caption(f"Recovery: {result['recovery']['status']} · Vehicle check: {result['vehicle_crosscheck']['status']}")
    st.download_button('Tải JSON so sánh', json.dumps(results, ensure_ascii=False, indent=2), 'V20_V25_comparison.json', 'application/json')
