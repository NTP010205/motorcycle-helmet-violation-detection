from fractions import Fraction
import json
from pathlib import Path
import av
import numpy as np
import pytest
from src.app.media import load_frame,save_frame,MediaError
from src.app.video_export import export_video,render_video_frame

def fixture(tmp_path,times=(0,40,80,120)):
    path=tmp_path/'source.mp4'
    with av.open(str(path),'w') as c:
        s=c.add_stream('libx264',rate=25)
        s.width,s.height=320,240
        s.pix_fmt='yuv420p'
        s.time_base=s.codec_context.time_base=Fraction(1,1000)
        s.options={'crf':'0','bf':'0'}
        for i,t in enumerate(times):
            a=np.full((240,320,3),40+i*35,dtype=np.uint8)
            f=av.VideoFrame.from_ndarray(a,format='bgr24');f.pts=t;f.time_base=Fraction(1,1000)
            for p in s.encode(f):c.mux(p)
        for p in s.encode():c.mux(p)
    with av.open(str(path)) as c:
        f=next(c.decode(video=0)).to_ndarray(format='bgr24')
    image=tmp_path/'frame.png';save_frame(f,image)
    raw={'experimental_model':{'name':'V25'},'tv1_raw_detections':[
        {'label':'motorcycle','conf':.9,'x1':40,'y1':40,'x2':140,'y2':150}], 'bikes':[]}
    record={'index':1,'raw':raw,'rows':[],'path':image}
    return path,record,f

@pytest.mark.parametrize('times',[(0,40,80,120),(0,40,100,180)])
def test_full_timeline_and_no_prediction_fill(tmp_path,times):
    path,record,frame=fixture(tmp_path,times)
    meta=export_video(path,[record],tmp_path/'out.mp4')
    assert meta['frame_count']==4 and meta['analyzed_frames']==[1] and meta['unanalyzed_count']==3
    assert meta['timestamps_verified'] and meta['pixel_alignment_verified']
    with av.open(str(path)) as src,av.open(str(tmp_path/'out.mp4')) as dst:
        a,b=src.streams.video[0],dst.streams.video[0]
        assert a.average_rate==b.average_rate
        assert a.duration*a.time_base==b.duration*b.time_base
    # Unanalyzed frame pixels stay identical away from the explicit footer.
    clear=render_video_frame(frame,None,2,'V25')
    assert np.array_equal(clear[:200],frame[:200])
    annotated=render_video_frame(frame,record,1,'V25')
    assert not np.array_equal(annotated[40:151,40:141],frame[40:151,40:141])

def test_mismatched_frame_fails_without_downloadable_file(tmp_path):
    path,record,frame=fixture(tmp_path)
    save_frame(np.zeros_like(frame),record['path'])
    with pytest.raises(MediaError,match='không khớp'):
        export_video(path,[record],tmp_path/'out.mp4')
    assert not (tmp_path/'out.mp4').exists() and not (tmp_path/'out.partial.mp4').exists()

def test_duplicate_indices_and_source_overwrite_rejected(tmp_path):
    path,record,_=fixture(tmp_path)
    with pytest.raises(MediaError):export_video(path,[record,record],tmp_path/'out.mp4')
    with pytest.raises(MediaError):export_video(path,[record],path)

def test_nonexistent_analyzed_index_rejected(tmp_path):
    path,record,_=fixture(tmp_path)
    record['index']=100
    with pytest.raises(MediaError,match='không tồn tại'):
        export_video(path,[record],tmp_path/'out.mp4')
