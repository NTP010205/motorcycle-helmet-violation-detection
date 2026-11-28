"""Export full original video timeline; never infer or propagate detections here."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.app.media import MediaError, load_frame
from src.app.presentation import render_frame
from src.app.trial_display import raw_overlay


def render_video_frame(frame, record, index, model_name):
    """No rescaling: original pixel coordinates for raw and resolved evidence."""
    if record is None:
        image = Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]))
        message = f"EXPERIMENTAL {model_name} | Frame {index} | NOT ANALYZED / CHUA PHAN TICH | No predictions"
    else:
        raw = record['raw']
        # Existing recovery/association/REVIEW drawing stays intact underneath raw labels.
        resolved = render_frame(frame, record['rows'])
        image = raw_overlay(np.asarray(resolved)[:, :, ::-1], raw['tv1_raw_detections'])
        verdicts = Counter(b.get('verdict', 'unknown') for b in raw.get('bikes', []))
        states = ', '.join(f'{k.upper()}:{v}' for k,v in sorted(verdicts.items())) or 'NO BIKE / NOT VERIFIED'
        message = f"EXPERIMENTAL {model_name} | Frame {index} | TV1 raw class/conf + evidence | {states} | NOT VERIFIED"
    draw = ImageDraw.Draw(image)
    font_size = max(10, min(24, image.width//85))
    try:
        font = ImageFont.truetype('arial.ttf', font_size)
    except OSError:
        font = ImageFont.load_default(size=font_size)
    # Keep footer within width without resizing the underlying frame.
    while draw.textbbox((0,0),message,font=font)[2] > image.width-8 and font_size>8:
        font_size -= 1
        try: font=ImageFont.truetype('arial.ttf', font_size)
        except OSError: font=ImageFont.load_default(size=font_size)
    height=draw.textbbox((0,0),message,font=font)[3]+8
    draw.rectangle((0,image.height-height,image.width,image.height),fill='black')
    draw.text((4,image.height-height+3),message,fill='white',font=font)
    return np.ascontiguousarray(np.asarray(image)[:, :, ::-1])


def export_video(source, records, output, progress=None):
    """H.264/yuv420p MP4, full timeline, original timestamps (relative to first).

    Silent video by explicit policy. Odd dimensions / rotated or non-square-pixel
    videos fail closed rather than secretly changing geometry used for inference.
    Partial outputs never become downloadable. No model calls in this function.
    """
    source, output = Path(source), Path(output)
    if source.resolve()==output.resolve() or output.exists():
        raise MediaError('Không được ghi đè nguồn hoặc video đã xuất.')
    by_index = {r['index']:r for r in records}
    if len(by_index)!=len(records) or not by_index or min(by_index)<1:
        raise MediaError('Index frame phân tích trống, trùng hoặc không hợp lệ.')
    models={r['raw']['experimental_model']['name'] for r in records}
    if len(models)!=1:
        raise MediaError('Không trộn checkpoint trong cùng video xuất.')
    model_name=next(iter(models))
    temp=output.with_suffix('.partial.mp4')
    if temp.exists():
        raise MediaError(f'Tệp xuất tạm đã tồn tại: {temp.name}')
    output.parent.mkdir(parents=True,exist_ok=True)
    timestamps=[]
    durations={}
    processed=[]
    try:
        with av.open(str(source)) as src:
            stream=src.streams.video[0]
            rate=stream.average_rate
            if not rate or rate<=0:
                raise MediaError('Video không có FPS hợp lệ.')
            width,height=stream.width,stream.height
            if width%2 or height%2:
                raise MediaError('Xuất H.264 cần chiều rộng/cao chẵn. Chưa xuất để tránh tự crop/resize làm sai bbox.')
            sar=stream.sample_aspect_ratio or Fraction(1,1)
            if sar!=1 or stream.metadata.get('rotate','0') not in ('0',''):
                raise MediaError('Video có rotation/pixel aspect không chuẩn; chưa xuất để tránh lệch bbox.')
            time_base=stream.time_base
            total_expected=stream.frames
            audio_omitted=bool(src.streams.audio)
            with av.open(str(temp),'w',format='mp4',options={'movflags':'+faststart'}) as dst:
                enc=dst.add_stream('libx264',rate=rate)
                enc.width,enc.height=width,height
                enc.pix_fmt='yuv420p'
                enc.time_base=time_base
                enc.codec_context.time_base=time_base
                enc.options={'crf':'18','preset':'veryfast','bf':'0'}
                def mux_packet(packet):
                    # The final VFR frame must retain its original duration too.
                    moment=packet.pts*packet.time_base
                    if moment in durations and durations[moment]>0:
                        packet.duration=int(durations[moment]/packet.time_base)
                    dst.mux(packet)
                first_pts=None
                for index,decoded in enumerate(src.decode(video=0),1):
                    if decoded.pts is None:
                        raise MediaError('Frame thiếu timestamp; không tự dựng lại thời gian.')
                    if getattr(decoded,'rotation',0):
                        raise MediaError('Frame có rotation; không xuất với tọa độ chưa đối chiếu.')
                    source_time=decoded.pts*decoded.time_base
                    if first_pts is None: first_pts=source_time
                    relative_time=source_time-first_pts
                    if timestamps and relative_time<=timestamps[-1]:
                        raise MediaError('Timestamp không tăng; không thể giữ đúng timeline.')
                    timestamps.append(relative_time)
                    durations[relative_time]=decoded.duration*decoded.time_base
                    frame=decoded.to_ndarray(format='bgr24')
                    if frame.shape[:2]!=(height,width):
                        raise MediaError('Độ phân giải video thay đổi giữa các frame.')
                    record=by_index.get(index)
                    if record:
                        # Check the actual decoded frame against the BGR sent to the model.
                        original=load_frame(Path(record['path']))
                        if not np.array_equal(original,frame):
                            raise MediaError(f'Frame {index} không khớp byte pixel đã inference; chặn bbox có nguy cơ lệch.')
                        processed.append(index)
                    rendered=render_video_frame(frame,record,index,model_name)
                    vf=av.VideoFrame.from_ndarray(rendered,format='bgr24')
                    vf.pts=int(relative_time/time_base)
                    vf.time_base=time_base
                    for packet in enc.encode(vf): mux_packet(packet)
                    if progress and (index==1 or index%25==0):
                        progress(index,total_expected or None)
                for packet in enc.encode(): mux_packet(packet)
            if total_expected and len(timestamps)!=total_expected:
                raise MediaError(f'Video đọc thiếu frame: {len(timestamps)}/{total_expected}.')
            if set(processed)!=set(by_index):
                raise MediaError('Có frame đã phân tích không tồn tại trong video gốc.')
        # Decode the finished MP4 before exposing the download. Check every timestamp.
        with av.open(str(temp)) as verify:
            out_stream=verify.streams.video[0]
            if (out_stream.width,out_stream.height)!=(width,height):
                raise MediaError('Kích thước video xuất không khớp nguồn.')
            out_times=[f.pts*f.time_base for f in verify.decode(video=0)]
            if len(out_times)!=len(timestamps) or any(abs(a-b)>time_base for a,b in zip(out_times,timestamps)):
                raise MediaError('Timeline video xuất không khớp nguồn.')
            output_rate=str(out_stream.average_rate)
            if out_stream.duration is not None and durations[timestamps[-1]]>0:
                expected_duration=timestamps[-1]+durations[timestamps[-1]]
                if abs(out_stream.duration*out_stream.time_base-expected_duration)>time_base:
                    raise MediaError('Thời lượng frame cuối không khớp nguồn.')
        temp.replace(output)
        metadata={'model':model_name,'width':width,'height':height,'source_fps':str(rate),
                  'output_fps':output_rate,'frame_count':len(timestamps),'analyzed_frames':processed,
                  'unanalyzed_count':len(timestamps)-len(processed),'timestamps_verified':True,
                  'pixel_alignment_verified':True,'audio':'omitted','source_had_audio':audio_omitted,
                  'codec':'h264','pixel_format':'yuv420p','resized':False,
                  'unprocessed_policy':'original pixels plus NOT ANALYZED footer; no propagated detections',
                  'privacy':'preview masks not applied to exported video'}
        output.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
        return metadata
    except Exception:
        temp.unlink(missing_ok=True)
        raise
