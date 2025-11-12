import io
import numpy as np
import cv2
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def _png_bytes(arr):
    ok, buf = cv2.imencode('.png', arr)
    return io.BytesIO(buf.tobytes())

def _bit_len_from_str(s):
    b = bin(int(s.encode('utf-8').hex(), 16))[2:]
    return len(b)

def test_embed_and_extract_str():
    img = np.ones((64, 64, 3), dtype=np.uint8) * 255
    img_io = _png_bytes(img)
    wm_text = 'hello'
    resp = client.post(
        '/embed',
        files={'image': ('img.png', img_io, 'image/png')},
        data={'mode': 'str', 'wm_text': wm_text}
    )
    assert resp.status_code == 200
    embed_png = resp.content
    shape = _bit_len_from_str(wm_text)
    resp2 = client.post(
        '/extract',
        files={'image': ('img.png', io.BytesIO(embed_png), 'image/png')},
        data={'wm_shape_h': 1, 'wm_shape_w': shape, 'output': 'str'}
    )
    assert resp2.status_code == 200
    assert resp2.json()['watermark'] == wm_text
