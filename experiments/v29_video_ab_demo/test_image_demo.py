from io import BytesIO
import ast
from pathlib import Path
import cv2,numpy as np,pytest
from PIL import Image
from image_demo import decode_image,render_image
from palette import CLASS_RGB,class_bgr
from runtime import ROOT

@pytest.mark.parametrize('fmt',['JPEG','PNG'])
def test_decode_rgb_bgr_and_corrupt_upload(fmt):
    image=Image.new('RGB',(80,60),(230,10,30));buf=BytesIO();image.save(buf,format=fmt)
    decoded=decode_image(buf.getvalue())
    assert decoded.shape==(60,80,3) and decoded[30,40,2]>200 and decoded[30,40,0]<50
    with pytest.raises(ValueError):decode_image(b'not an image')

def test_image_render_keeps_classes_palette_input_and_empty_output():
    source=np.zeros((200,400,3),np.uint8)
    assert np.array_equal(render_image(source,[]),source)
    for label in CLASS_RGB:
        row=dict(label=label,conf=.75,x1=40,y1=50,x2=120,y2=120)
        before=row.copy();out=render_image(source,[row])
        assert tuple(out[90,40])==class_bgr(label) and row==before and not source.any()
        assert not out[-28:].any() # no video/tracking footer injected into still images
        assert cv2.imdecode(cv2.imencode('.png',out)[1],cv2.IMREAD_COLOR).shape==source.shape

def test_video_ui_body_is_identical_before_and_after_tabs():
    old=(ROOT/'reports/v29_image_demo/backup_before_image/app.py').read_text(encoding='utf8')
    new=Path(__file__).with_name('app.py').read_text(encoding='utf8')
    body=old[old.index('source_type=st.radio'):].replace('tuple(MODEL_PATHS)','COMPARE_MODELS')
    tree=ast.parse(new)
    video=next(n for n in tree.body if isinstance(n,ast.With) and isinstance(n.items[0].context_expr,ast.Name) and n.items[0].context_expr.id=='video_tab')
    assert [ast.dump(x) for x in video.body]==[ast.dump(x) for x in ast.parse(body).body]
