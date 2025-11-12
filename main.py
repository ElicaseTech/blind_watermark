import os
import numpy as np
import cv2
from enum import Enum
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import Response, JSONResponse
from blind_watermark.blind_watermark import WaterMark
import base64

app = FastAPI()

def _imdecode(data, flags):
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, flags)

class ModeType(str, Enum):
    img = "img"
    str_ = "str"

class OutputType(str, Enum):
    img = "img"
    str_ = "str"

@app.post("/embed")
async def embed(
    image: UploadFile = File(...),
    watermark: UploadFile | None = File(None),
    wm_text: str | None = Form(None),
    mode: ModeType = Form(ModeType.img),
    password_wm: int = Form(1),
    password_img: int = Form(1)
):
    img_bytes = await image.read()
    img = _imdecode(img_bytes, cv2.IMREAD_UNCHANGED)
    wm = WaterMark(password_wm=password_wm, password_img=password_img)
    wm.read_img(img=img)
    if mode == ModeType.str_ and wm_text is not None:
        wm.read_wm(wm_text, mode="str")
    elif mode == ModeType.img and watermark is not None:
        wm_bytes = await watermark.read()
        wm_gray = _imdecode(wm_bytes, cv2.IMREAD_GRAYSCALE)
        wm_bits = wm_gray.flatten() > 128
        wm.read_wm(wm_bits, mode="bit")
    else:
        return JSONResponse({"error": "invalid watermark input"}, status_code=400)
    embed_img = wm.embed()
    ok, buf = cv2.imencode(".png", embed_img)
    if not ok:
        return JSONResponse({"error": "encode failed"}, status_code=500)
    return Response(content=buf.tobytes(), media_type="image/png")

@app.post("/embed/both")
async def embed_both(
    image: UploadFile = File(...),
    wm_text: str | None = Form(None),
    watermark: UploadFile | None = File(None),
    password_wm: int = Form(1),
    password_img: int = Form(1)
):
    img_bytes = await image.read()
    img = _imdecode(img_bytes, cv2.IMREAD_UNCHANGED)
    text_bits = None
    image_bits = None
    image_shape = None
    if wm_text is not None:
        byte = bin(int(wm_text.encode('utf-8').hex(), 16))[2:]
        text_bits = (np.array(list(byte)) == '1')
    if watermark is not None:
        wm_bytes = await watermark.read()
        wm_gray = _imdecode(wm_bytes, cv2.IMREAD_GRAYSCALE)
        image_shape = wm_gray.shape
        image_bits = wm_gray.flatten() > 128
    if text_bits is None and image_bits is None:
        return JSONResponse({"error": "no watermark provided"}, status_code=400)
    parts = [b for b in [text_bits, image_bits] if b is not None]
    wm_bits = np.concatenate(parts)
    wm = WaterMark(password_wm=password_wm, password_img=password_img)
    wm.read_img(img=img)
    wm.read_wm(wm_bits, mode="bit")
    embed_img = wm.embed()
    ok, buf = cv2.imencode(".png", embed_img)
    if not ok:
        return JSONResponse({"error": "encode failed"}, status_code=500)
    headers = {}
    if text_bits is not None:
        headers["X-Text-Bit-Len"] = str(text_bits.size)
    if image_shape is not None:
        headers["X-Image-Shape-H"] = str(int(image_shape[0]))
        headers["X-Image-Shape-W"] = str(int(image_shape[1]))
    return Response(content=buf.tobytes(), media_type="image/png", headers=headers)

@app.post("/embed/text", summary="Embed text watermark")
async def embed_text(
    image: UploadFile = File(...),
    wm_text: str = Form(...),
    password_wm: int = Form(1),
    password_img: int = Form(1)
):
    img_bytes = await image.read()
    img = _imdecode(img_bytes, cv2.IMREAD_UNCHANGED)
    wm = WaterMark(password_wm=password_wm, password_img=password_img)
    wm.read_img(img=img)
    wm.read_wm(wm_text, mode="str")
    embed_img = wm.embed()
    ok, buf = cv2.imencode(".png", embed_img)
    if not ok:
        return JSONResponse({"error": "encode failed"}, status_code=500)
    return Response(content=buf.tobytes(), media_type="image/png")

@app.post("/embed/image", summary="Embed image watermark")
async def embed_image(
    image: UploadFile = File(...),
    watermark: UploadFile = File(...),
    password_wm: int = Form(1),
    password_img: int = Form(1)
):
    img_bytes = await image.read()
    img = _imdecode(img_bytes, cv2.IMREAD_UNCHANGED)
    wm_bytes = await watermark.read()
    wm_gray = _imdecode(wm_bytes, cv2.IMREAD_GRAYSCALE)
    wm_bits = wm_gray.flatten() > 128
    wm = WaterMark(password_wm=password_wm, password_img=password_img)
    wm.read_img(img=img)
    wm.read_wm(wm_bits, mode="bit")
    embed_img = wm.embed()
    ok, buf = cv2.imencode(".png", embed_img)
    if not ok:
        return JSONResponse({"error": "encode failed"}, status_code=500)
    return Response(content=buf.tobytes(), media_type="image/png")

@app.post("/extract")
async def extract(
    image: UploadFile = File(...),
    wm_shape_h: int = Form(...),
    wm_shape_w: int = Form(...),
    output: OutputType = Form(OutputType.img),
    password_wm: int = Form(1),
    password_img: int = Form(1)
):
    img_bytes = await image.read()
    embed_img = _imdecode(img_bytes, cv2.IMREAD_COLOR)
    wm = WaterMark(password_wm=password_wm, password_img=password_img)
    if output == OutputType.str_:
        result = wm.extract(embed_img=embed_img, wm_shape=(wm_shape_h, wm_shape_w), mode="str")
        return JSONResponse({"watermark": result})
    else:
        bits = wm.extract(embed_img=embed_img, wm_shape=(wm_shape_h, wm_shape_w), mode="bit")
        img = (np.array(bits) >= 0.5).astype(np.uint8) * 255
        img = img.reshape(wm_shape_h, wm_shape_w)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            return JSONResponse({"error": "encode failed"}, status_code=500)
        return Response(content=buf.tobytes(), media_type="image/png")

@app.post("/extract/text", summary="Extract text watermark")
async def extract_text(
    image: UploadFile = File(...),
    bit_len: int = Form(...),
    password_wm: int = Form(1),
    password_img: int = Form(1)
):
    img_bytes = await image.read()
    embed_img = _imdecode(img_bytes, cv2.IMREAD_COLOR)
    wm = WaterMark(password_wm=password_wm, password_img=password_img)
    result = wm.extract(embed_img=embed_img, wm_shape=(1, bit_len), mode="str")
    return JSONResponse({"watermark": result})

@app.post("/extract/image", summary="Extract image watermark")
async def extract_image(
    image: UploadFile = File(...),
    wm_shape_h: int = Form(...),
    wm_shape_w: int = Form(...),
    password_wm: int = Form(1),
    password_img: int = Form(1)
):
    img_bytes = await image.read()
    embed_img = _imdecode(img_bytes, cv2.IMREAD_COLOR)
    wm = WaterMark(password_wm=password_wm, password_img=password_img)
    bits = wm.extract(embed_img=embed_img, wm_shape=(wm_shape_h, wm_shape_w), mode="bit")
    img = (np.array(bits) >= 0.5).astype(np.uint8) * 255
    img = img.reshape(wm_shape_h, wm_shape_w)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return JSONResponse({"error": "encode failed"}, status_code=500)
    return Response(content=buf.tobytes(), media_type="image/png")

@app.post("/extract/both")
async def extract_both(
    image: UploadFile = File(...),
    text_bit_len: int = Form(0),
    image_shape_h: int = Form(0),
    image_shape_w: int = Form(0),
    password_wm: int = Form(1),
    password_img: int = Form(1)
):
    total = int(text_bit_len) + int(image_shape_h) * int(image_shape_w)
    if total <= 0:
        return JSONResponse({"error": "invalid lengths"}, status_code=400)
    img_bytes = await image.read()
    embed_img = _imdecode(img_bytes, cv2.IMREAD_COLOR)
    wm = WaterMark(password_wm=password_wm, password_img=password_img)
    bits = wm.extract(embed_img=embed_img, wm_shape=(1, total), mode="bit")
    bits = np.array(bits)
    out = {}
    if text_bit_len > 0:
        tb = bits[:text_bit_len]
        byte = ''.join(str((i >= 0.5) * 1) for i in tb)
        try:
            txt = bytes.fromhex(hex(int(byte, 2))[2:]).decode('utf-8', errors='replace')
        except Exception:
            txt = ""
        out["watermark_text"] = txt
    if image_shape_h > 0 and image_shape_w > 0:
        ib = bits[text_bit_len: text_bit_len + image_shape_h * image_shape_w]
        img = (ib >= 0.5).astype(np.uint8) * 255
        img = img.reshape(image_shape_h, image_shape_w)
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            return JSONResponse({"error": "encode failed"}, status_code=500)
        out["watermark_image_png_base64"] = base64.b64encode(buf.tobytes()).decode('ascii')
    return JSONResponse(out)

def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))

if __name__ == "__main__":
    main()
