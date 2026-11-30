"""Presentation-only HTML for the V29 Streamlit demo. No model, pipeline or widget logic."""
from html import escape
from pathlib import Path

_CSS = Path(__file__).with_name('theme.css')
_SPECS = (('imgsz', '640'), ('conf', '0.25'), ('IoU', '0.70'), ('', 'FP32'))
_STEPS = (
    ('tune', 'Chọn cấu hình', 'Chọn mô hình và thiết bị ở thanh bên trái'),
    ('cloud_upload', 'Tải ảnh hoặc video', 'Ảnh JPG/PNG · video MP4/WebM/MOV/MKV'),
    ('insights', 'Chạy và xem kết quả', 'Bấm nút nhận diện, xem và tải kết quả'),
)


def icon(name):
    # st.html strips inline SVG, so icons use the Material Symbols font Streamlit already loads.
    return f'<span class="hx-icon" aria-hidden="true">{name}</span>'


def theme_css():
    return '<style>' + _CSS.read_text(encoding='utf8') + '</style>'


def sidebar_brand():
    return ('<div class="hx-brand"><div class="hx-logo">' + icon('sports_motorsports') + '</div><div>'
            '<div class="hx-brand-name">Helmet Detection</div>'
            '<div class="hx-brand-sub">Bảng điều khiển demo · V29</div></div></div>')


def section(title, icon_name):
    return f'<div class="hx-section"><div class="hx-section-icon">{icon(icon_name)}</div><div>{escape(title)}</div></div>'


def hero(model_label, device_label, gpu):
    specs = ''.join(f'<div class="hx-spec">{k} <b>{v}</b></div>' if k else f'<div class="hx-spec"><b>{v}</b></div>'
                    for k, v in _SPECS)
    state = 'is-gpu' if gpu else 'is-cpu'
    return (
        '<div class="hx-hero"><div class="hx-hero-main">'
        '<div class="hx-eyebrow"><i class="hx-pulse"></i>Hệ thống phát hiện vi phạm mũ bảo hiểm</div>'
        '<div class="hx-title"><div>Nhận diện <b class="hx-grad">mũ bảo hiểm</b></div>'
        '<div class="hx-tag">Demo experimental</div></div>'
        '<p class="hx-sub">Phát hiện xe máy, người lái và người ngồi sau có hoặc không đội mũ bảo hiểm trên ảnh và video.</p>'
        f'<div class="hx-specs"><div class="hx-specs-label">Cấu hình chung</div>{specs}</div></div>'
        '<div class="hx-status"><div class="hx-status-title">Đang sử dụng</div>'
        f'<div class="hx-kv"><div class="hx-kv-icon">{icon("psychology")}</div><div>'
        f'<div class="hx-kv-label">Mô hình</div><div class="hx-kv-value">{escape(model_label)}</div></div></div>'
        f'<div class="hx-kv"><div class="hx-kv-icon">{icon("memory")}</div><div>'
        f'<div class="hx-kv-label">Thiết bị</div><div class="hx-kv-value"><i class="hx-dot {state}"></i>{escape(device_label)}</div></div></div>'
        '<div class="hx-note">V25 mặc định · PILOT_C là mô hình nghiên cứu EXP4 (FINAL_TEST_PENDING) · '
        'confidence không phải accuracy.</div></div></div>')


def steps():
    return '<div class="hx-steps">' + ''.join(
        f'<div class="hx-step hx-step-{i}"><div class="hx-step-icon">{icon(name)}</div><div>'
        f'<div class="hx-step-kicker">Bước {i}</div><div class="hx-step-title">{title}</div>'
        f'<div class="hx-step-text">{text}</div></div></div>'
        for i, (name, title, text) in enumerate(_STEPS, 1)) + '</div>'


def footer():
    return ('<div class="hx-footer"><div class="hx-footer-brand">' + icon('sports_motorsports') +
            '<b>Helmet Detection</b><div>· Bảng điều khiển demo V29</div></div>'
            '<div>Streamlit · Ultralytics YOLO</div></div>')
