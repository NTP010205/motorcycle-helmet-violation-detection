"""Separate video UI reusing the existing streaming engine and safety pipeline."""
from pathlib import Path
import sys,json,uuid,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import ROOT,DEFAULT_MODEL,MODEL_PATHS,SELECTABLE_MODELS,COMPARE_MODELS,format_model_label
from engine import process_video,info
import streamlit as st
from palette import legend_html
import demo_ui

OUT=ROOT/'reports/v29_video_ab_demo'
st.set_page_config(page_title='Helmet video · V25 / EXP2 / EXP3 / PILOT_C',page_icon='🛵',layout='wide',initial_sidebar_state='expanded')
st.html(demo_ui.theme_css())
device_label=lambda x:'CUDA GPU 0' if x=='0' else 'CPU (chậm)'
# Sidebar: same widgets, same order and arguments; only section headings were added.
st.sidebar.html(demo_ui.sidebar_brand())
st.sidebar.html(demo_ui.section('Cấu hình nhận diện','tune'))
model=st.sidebar.selectbox('Model',list(SELECTABLE_MODELS),index=SELECTABLE_MODELS.index(DEFAULT_MODEL),format_func=format_model_label)
if model=='PILOT_C':
 st.sidebar.info('Đang chọn PILOT_C — EXP4 Final Research (FINAL_TEST_PENDING). V25 vẫn là mô hình mặc định.')
compare=st.sidebar.checkbox('So sánh cả ba model trên cùng frame (V25 / EXP2 / EXP3)',value=False,help='Giữ nguyên so sánh 3 model nền V25 / EXP2 / EXP3 trên tab video; không tự động gộp PILOT_C.')
device=st.sidebar.selectbox('Thiết bị',['0','cpu'],format_func=device_label)
st.sidebar.html(demo_ui.section('Tùy chọn video','movie'))
stride=st.sidebar.number_input('Phân tích mỗi N frame',min_value=1,max_value=60,value=1)
limit=st.sidebar.number_input('Giới hạn frame (0 = toàn bộ video)',min_value=0,max_value=100000,value=300,step=30)
st.sidebar.caption('Frame bỏ qua giữ ảnh gốc + NOT ANALYZED, không điền bbox. MP4 giữ timestamp và kích thước nguồn, không âm thanh. Tracking ID chỉ là tạm thời.')
st.sidebar.html(demo_ui.section('Chú giải màu bbox','palette')+legend_html())
st.sidebar.caption('Màu theo class raw: không xác nhận class đúng. Người recovery màu xám; TRACK_MEMORY nét đứt. UNKNOWN/REVIEW thể hiện bằng chữ, không đổi màu class. Video đã xuất trước cập nhật giữ nguyên màu cũ.')
st.html(demo_ui.hero(format_model_label(model),device_label(device),device=='0'))
st.html(demo_ui.steps())
image_tab,video_tab=st.tabs([':material/image: Nhận diện ảnh',':material/movie: Nhận diện video'])
with image_tab:
 from image_demo import show_image_tab
 show_image_tab(model,device)
with video_tab:
 source_type=st.radio('Nguồn video',['Tải video','Video phát triển có sẵn'],horizontal=True)
 upload=None;source=None
 if source_type=='Tải video':
  upload=st.file_uploader('Chọn MP4 / WebM / MOV / MKV',type=['mp4','webm','mov','mkv'])
 else:
  available=sorted((ROOT/'reports/video').glob('*.mp4'))
  if available:source=st.selectbox('Video DEV',available,format_func=lambda p:p.name)
  else:st.info('Chưa có video DEV tại reports/video.')
 if st.button('Phân tích video',type='primary',disabled=not(source or upload)):
  try:
   token=uuid.uuid4().hex[:12]
   if upload:
    folder=OUT/'uploads'/token;folder.mkdir(parents=True)
    source=folder/Path(upload.name).name;source.write_bytes(upload.getbuffer())
   metadata=info(source)
   st.info(f"{metadata['width']}×{metadata['height']} · FPS {metadata['fps']} · {metadata['duration_seconds']} giây")
   destination=OUT/'runs'/token
   progress=st.empty()
   with st.spinner('Đang chạy inference và xuất/kiểm tra MP4…'):
    report=process_video(source,destination,models=COMPARE_MODELS if compare else (model,),device=device,stride=int(stride),limit=int(limit) or None,progress=lambda i,m:progress.info(f'Đã xử lý frame {i}'))
   st.session_state['completed_run']=str(destination)
   st.success('Hoàn tất inference và kiểm tra MP4. Kết quả lưu riêng, không thay model mặc định.')
  except Exception as exc:st.error(f'{type(exc).__name__}: {exc}')

 completed=sorted((OUT/'runs').glob('*/SUMMARY.json'),key=lambda p:p.stat().st_mtime,reverse=True) if (OUT/'runs').exists() else []
 if completed:
  selected=st.selectbox('Mở kết quả đã hoàn tất',[p.parent for p in completed],format_func=lambda p:p.name)
  folder=Path(st.session_state.get('completed_run',selected))
  if st.button('Xem lượt đã chọn'):folder=selected;st.session_state['completed_run']=str(selected)
  report=json.loads((folder/'SUMMARY.json').read_text(encoding='utf8'))
  st.subheader(f"Kết quả {folder.name}")
  st.write(f"{report['frames_analyzed']} frame phân tích / {report['frames_decoded']} frame xuất; {'toàn bộ video' if report['complete_source'] else 'đoạn đầu theo giới hạn'}.")
  view=st.radio('Lớp hiển thị',['raw','tracking','final'],horizontal=True,format_func=lambda x:{'raw':'Raw YOLO — class/confidence','tracking':'Tracking — ID tạm','final':'Sau pipeline — UNKNOWN/REVIEW'}[x])
  st.caption('conf=0.46 → 0.37 là confidence thay đổi, không phải đổi ID. ID:H46 là track đầu, B là xe, R là người recovery; ID không so sánh trực tiếp giữa model/lượt chạy. Raw YOLO không có tracking ID. Video cũ giữ nguyên cách ghi trước đây.')
  for col,key in zip(st.columns(len(report['models'])),report['models']):
   with col:
    st.subheader(key)
    stats=report['models'][key]
    st.caption(f"Pipeline inference: {stats['pipeline_fps']:.2f} frame/s (không gồm encode; không phải FPS tổng).")
    video=folder/f'{key}_{view}.mp4';st.video(str(video))
    # Defer large media reads until download; avoid prefetching nine large files
    # while switching views and avoid rerunning/resetting active video players.
    st.download_button(f'Tải MP4 {key} · {view}',lambda path=video:path.read_bytes(),video.name,'video/mp4',key=f'dl_{key}_{view}',on_click='ignore')
    st.dataframe([{'class':k,'bbox qua các frame':v} for k,v in stats['raw_detections'].items()],hide_index=True)
    csv=folder/f'{key}_TRACKS.csv';st.download_button(f'Tải CSV {key}',lambda path=csv:path.read_bytes(),csv.name,'text/csv',key=f'csv_{key}',on_click='ignore')
  st.caption('Raw giữ output TV1; final hiển thị thêm TV2, association, recovery và bằng chứng tracking. TRACK_MEMORY không phải detection mới. Số bbox cộng qua frame không phải số người độc lập.')
  frame_id=st.number_input('Frame để xem raw/final JSON (bắt đầu từ 1)',min_value=1,max_value=report['frames_decoded'],value=1)
  with st.expander('Chi tiết frame, bbox và lý do REVIEW'):
   for key in report['models']:
    with (folder/f'{key}_FRAMES.jsonl').open(encoding='utf8') as f:
     record=next((json.loads(line) for i,line in enumerate(f,1) if i==frame_id),None)
    if record:
     st.subheader(key);st.json(record)
  with st.expander('Các cờ cần kiểm tra theo timestamp — không phải lỗi GT đã xác nhận'):
   import pandas as pd
   flags=pd.read_csv(folder/'FAILURE_CASES.csv');st.dataframe(flags,hide_index=True)
   st.download_button('Tải cờ kiểm tra CSV',(folder/'FAILURE_CASES.csv').read_bytes(),'FAILURE_CASES.csv','text/csv')
  st.download_button('Tải cấu hình và kết quả',json.dumps(report,ensure_ascii=False,indent=2),'SUMMARY.json','application/json')
st.html(demo_ui.footer())

