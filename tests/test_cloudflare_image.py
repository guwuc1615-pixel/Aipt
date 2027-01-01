"""Cloudflare Workers AI(FLUX.2 [klein] 4B) 이미지 생성·편집 연동 점검.

실제 외부 API 없이(모두 스텁) Flask test_client와 헬퍼 단위 테스트로 확인한다:
- multipart/form-data 페이로드 형식(텍스트만 / input_image_0 포함, steps 없음)
- 큰 이미지(1200x900)와 EXIF 회전·투명 PNG 리사이즈 결과가 511x511 이하 정상 JPEG인지
- JSON {"result":{"image":"<base64>"}} 응답과 raw PNG/JPEG 응답 파싱
- Gemini 429 → Cloudflare 성공 → Pollinations 미호출
- Cloudflare 미설정 → Pollinations 폴백
- Cloudflare 429(무료 한도)/500 오류 → Pollinations 폴백, 둘 다 실패하면 명확한 한국어 안내
- IMAGE_PROVIDER로 공급자 고정
- 응답·헬스체크에 Cloudflare 토큰이 노출되지 않는지

실행: python3 aipt-web-ui/tests/test_cloudflare_image.py
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

TMP = tempfile.mkdtemp(prefix="aipt-cf-test-")
os.environ["DATA_DIR"] = TMP
for k in ("TURSO_DATABASE_URL", "TURSO_AUTH_TOKEN", "GEMINI_API_KEY", "GROQ_API_KEY",
          "OPENROUTER_API_KEY", "NVIDIA_API_KEY", "PUBLIC_BASE_URL",
          "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_IMAGE_MODEL",
          "IMAGE_PROVIDER"):
    os.environ.pop(k, None)

from PIL import Image  # noqa: E402

import app as appmod  # noqa: E402

BASE = "https://aipt-web.onrender.com"
ACCOUNT = "acct1234567890abcdef"
TOKEN = "cf-super-secret-token-do-not-leak"
FAILS: list[str] = []
CHECKS = 0


def check(cond, label, detail=""):
    global CHECKS
    CHECKS += 1
    if cond:
        print(f"  [ok] {label}")
    else:
        print(f"  [FAIL] {label} {detail}")
        FAILS.append(label)


def i_cycle(x, y):
    return (x * 37 + y * 17) % 256


def make_image_b64(fmt: str, size=(64, 64), mode="RGB", exif_orientation: int | None = None) -> str:
    """테스트용 실제 이미지 바이트(base64). PNG/JPEG 매직 넘버와 100바이트 이상을 만족한다."""
    w, h = size
    im = Image.new("RGB", (w, h), (40, 120, 200))
    if mode == "RGBA":
        # 전체 투명(흰 배경 합성 확인용) + 가운데에만 불투명 사각형(100바이트 이상 만들기)
        im = Image.new("RGBA", (w, h), (255, 0, 0, 0))
        px = im.load()
        for x in range(w // 3, w // 3 + 40):
            for y in range(h // 3, h // 3 + 40):
                px[x, y] = (i_cycle(x, y), (x * 5) % 256, (y * 7) % 256, 255)
    elif mode == "P":
        im = im.convert("P")
    # 패턴을 조금 넣어 100바이트 이상이 되게 한다
    for i in range(0, w, 3):
        for j in range(0, h, 7):
            try:
                im.putpixel((i, j), (i * 3 % 256, j * 5 % 256, (i + j) % 256) if im.mode == "RGB" else im.getpixel((i, j)))
            except Exception:
                pass
    buf = io.BytesIO()
    save_kw = {}
    if fmt.upper() == "JPEG":
        save_kw = {"quality": 92}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation   # Orientation = 6 (90도 회전)
        save_kw["exif"] = exif
    im.save(buf, format="JPEG" if fmt.upper() == "JPEG" else "PNG", **save_kw)
    data = buf.getvalue()
    assert len(data) >= 100
    return base64.b64encode(data).decode("ascii")


def parse_multipart(content_type: str, body: bytes) -> list[dict]:
    """테스트용 multipart/form-data 파서. 각 파트의 name·filename·Content-Type·data를 돌려준다."""
    m = re.search(r"boundary=([^;]+)", content_type)
    assert m, f"no boundary in {content_type!r}"
    boundary = m.group(1).strip().strip('"').encode("ascii")
    delim = b"--" + boundary
    parts = []
    for chunk in body.split(delim)[1:]:
        if chunk.startswith(b"--"):
            break
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        if chunk.endswith(b"\r\n"):
            chunk = chunk[:-2]
        head, sep, data = chunk.partition(b"\r\n\r\n")
        assert sep, "multipart part has no header/body separator"
        headers = head.decode("utf-8")
        name = re.search(r'name="([^"]+)"', headers).group(1)
        fn = re.search(r'filename="([^"]+)"', headers)
        ct = re.search(r"Content-Type:\s*([^\r\n]+)", headers)
        parts.append({
            "name": name,
            "filename": fn.group(1) if fn else None,
            "content_type": ct.group(1).strip() if ct else None,
            "data": data,
        })
    return parts


def reset_env():
    for k in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_IMAGE_MODEL",
              "IMAGE_PROVIDER", "GEMINI_API_KEY"):
        os.environ.pop(k, None)


# ---------------------------------------------------------------- 단위: multipart / 리사이즈 / 파싱
def test_helpers():
    print("\n[1] 헬퍼 단위 테스트")
    # (a) 텍스트만: multipart/form-data에 prompt·width·height, steps 없음
    ct, body = appmod._build_multipart(
        [("prompt", "a cute cat on a sofa, high quality"), ("width", "1024"), ("height", "1024")],
        [],
    )
    check(ct.startswith("multipart/form-data; boundary="), "content-type is multipart/form-data", ct)
    parts = parse_multipart(ct, body)
    names = [p["name"] for p in parts]
    check(names == ["prompt", "width", "height"], "text-only parts are prompt,width,height", str(names))
    check(parts[0]["data"].decode() == "a cute cat on a sofa, high quality" and parts[0]["filename"] is None,
          "prompt part has plain value and no filename", str(parts[0])[:120])
    check(parts[1]["data"] == b"1024" and parts[2]["data"] == b"1024", "width/height 1024 parts", str(parts[1:]))
    check("steps" not in names and b'"steps"' not in body and b"\r\nsteps\r\n" not in body, "steps is not sent")
    check(body.startswith(b"--") and body.endswith(b"--\r\n"), "body is properly delimited")
    check(b"\r\n\r\n" in body, "parts use CRLF header separator")
    ct2, _ = appmod._build_multipart([("prompt", "x")], [])
    check(ct != ct2, "boundary is random per build")

    # (b) input_image_0 포함: 파일 파트 + JPEG 바이너리 그대로
    img_bytes = base64.b64decode(make_image_b64("JPEG", (64, 64)))
    ct, body = appmod._build_multipart(
        [("prompt", "edit the photo"), ("width", "1024"), ("height", "1024")],
        [("input_image_0", "input.jpg", "image/jpeg", img_bytes)],
    )
    parts = parse_multipart(ct, body)
    p_img = [p for p in parts if p["name"] == "input_image_0"]
    check(len(p_img) == 1 and p_img[0]["filename"] == "input.jpg", "input_image_0 file part present", str(parts)[:200])
    check(p_img[0]["content_type"] == "image/jpeg", "file part Content-Type image/jpeg", str(p_img[0]["content_type"]))
    check(p_img[0]["data"] == img_bytes, "file part carries exact bytes")
    check([p["name"] for p in parts] == ["prompt", "width", "height", "input_image_0"], "with-file part order", str([p["name"] for p in parts]))

    # (c) 1200x900 큰 이미지 → 511x511 이하, 비율 유지, 정상 JPEG
    big_b64 = make_image_b64("JPEG", (1200, 900))
    out_mime, out_b64 = appmod._resize_for_cloudflare("image/jpeg", big_b64)
    out = base64.b64decode(out_b64)
    im = Image.open(io.BytesIO(out))
    check(out_mime == "image/jpeg" and im.format == "JPEG", "large image -> JPEG", f"{out_mime} {im.format}")
    check(max(im.size) <= 511, "large 1200x900 -> max side <= 511", str(im.size))
    check(im.size == (511, 383), "aspect ratio preserved (511x383)", str(im.size))
    check(im.mode == "RGB", "output mode RGB", im.mode)
    check(out[:3] == b"\xff\xd8\xff", "JPEG magic number")

    # (d) EXIF 회전(orientation=6) 반영: 1200x600 가로 → 세로(<=511)
    exif_b64 = make_image_b64("JPEG", (1200, 600), exif_orientation=6)
    _, ex_b64 = appmod._resize_for_cloudflare("image/jpeg", exif_b64)
    ex = Image.open(io.BytesIO(base64.b64decode(ex_b64)))
    check(ex.size[1] > ex.size[0] and max(ex.size) <= 511, "EXIF orientation 6 applied (portrait <=511)", str(ex.size))

    # (e) 투명 RGBA PNG → 흰 배경 합성 RGB JPEG
    rgba_b64 = make_image_b64("PNG", (300, 200), mode="RGBA")
    _, rgba_out = appmod._resize_for_cloudflare("image/png", rgba_b64)
    raw = base64.b64decode(rgba_out)
    rim = Image.open(io.BytesIO(raw))
    check(rim.format == "JPEG" and rim.mode == "RGB", "RGBA PNG -> RGB JPEG", f"{rim.format} {rim.mode}")
    check(raw[:3] == b"\xff\xd8\xff" and max(rim.size) <= 511, "RGBA result is valid JPEG <=511", str(rim.size))
    check(all(v > 245 for v in rim.getpixel((1, 1))),
          "transparent pixel composited on white", str(rim.getpixel((1, 1))))

    # (f) 이미 511 이하인 작은 이미지도 정상 JPEG로 반환
    small_b64 = make_image_b64("PNG", (200, 100))
    _, small_out = appmod._resize_for_cloudflare("image/png", small_b64)
    sim = Image.open(io.BytesIO(base64.b64decode(small_out)))
    check(sim.format == "JPEG" and sim.size == (200, 100), "small image re-encoded JPEG same size", f"{sim.format} {sim.size}")

    # (g) 응답 파싱: JSON {"result":{"image":"<base64>"}}
    png_b64 = make_image_b64("PNG", (64, 64))
    png_bytes = base64.b64decode(png_b64)
    jpg_b64 = make_image_b64("JPEG", (64, 64))
    jpg_bytes = base64.b64decode(jpg_b64)
    res, err = appmod._parse_cloudflare_response(json.dumps({"result": {"image": png_b64}, "success": True}).encode())
    check(err is None and res and res["mime"] == "image/png" and res["b64"] == png_b64, "JSON base64 PNG parsed", str(res)[:120]+str(err))
    res, err = appmod._parse_cloudflare_response(json.dumps({"result": {"image": "data:image/jpeg;base64," + jpg_b64}}).encode())
    check(err is None and res and res["mime"] == "image/jpeg", "JSON data-URL base64 JPEG parsed", str(res)[:120]+str(err))
    res, err = appmod._parse_cloudflare_response(png_bytes)
    check(err is None and res and res["mime"] == "image/png", "raw PNG bytes parsed by magic number", str(res)[:120]+str(err))
    res, err = appmod._parse_cloudflare_response(jpg_bytes)
    check(err is None and res and res["mime"] == "image/jpeg" and base64.b64decode(res["b64"]) == jpg_bytes,
          "raw JPEG bytes parsed by magic number", str(res)[:120]+str(err))
    res, err = appmod._parse_cloudflare_response(b'{"success": false, "errors": [{"message": "bad prompt"}]}')
    check(res is None and err and err.get("code") == "http", "success=false JSON -> error", str(err))
    res, err = appmod._parse_cloudflare_response(b"<html>oops</html>")
    check(res is None and err and err.get("code") == "parse", "non-image non-JSON -> parse error", str(err))

    # (h) 오류 문구 분류(무료 한도·인증·토큰 비노출)
    e = appmod._cloudflare_error(429, b'{"errors":[{"message":"You have used your daily free allocation of 10,000 neurons"}]}', None)
    check(e["code"] == "quota" and "10,000 neurons" in e["message"], "429 daily free allocation -> quota message", str(e))
    e = appmod._cloudflare_error(400, b'{"errors":[{"message":"Daily free allocation exceeded"}]}', None)
    check(e["code"] == "quota", "daily free allocation text -> quota", str(e))
    e = appmod._cloudflare_error(403, b'{"errors":[{"message":"Authentication error"}]}', None)
    check(e["code"] == "auth" and TOKEN not in json.dumps(e), "403 -> auth message without secrets", str(e))
    e = appmod._cloudflare_error(None, b"", "timeout")
    check(e["code"] == "timeout", "network timeout -> timeout", str(e))


# ---------------------------------------------------------------- 라우트 흐름 테스트
def test_routes():
    print("\n[2] /api/image/generate 공급자 흐름 테스트")
    client = appmod.app.test_client()
    r = client.post("/api/auth/signup", json={"username": "cftester", "password": "test1234!"}, base_url=BASE)
    j = r.get_json()
    check(r.status_code == 200 and j.get("ok"), "signup", str(j)[:200])
    headers = {"Authorization": "Bearer " + j["token"]}
    r = client.post("/api/threads", json={}, headers=headers, base_url=BASE)
    tid = r.get_json()["thread"]["id"]

    png_b64 = make_image_b64("PNG", (64, 64))
    png_bytes = base64.b64decode(png_b64)
    jpg_b64 = make_image_b64("JPEG", (64, 64))
    jpg_bytes = base64.b64decode(jpg_b64)
    big_edit_b64 = make_image_b64("JPEG", (1200, 900))

    FAKE_JPG_OUT = b"\xff\xd8\xff\xe0" + b"0" * 4000   # Pollinations가 돌려주는 더미 출력

    calls = {"gem": [], "cf": [], "poll": []}
    state = {
        "enhance": None,           # None이면 실제 함수(키 없으면 원래 프롬프트 그대로)
        "gem": (429, json.dumps({"error": {"code": 429, "message": "Quota exceeded"}}), None),
        "cf": (200, json.dumps({"result": {"image": png_b64}, "success": True}).encode(), "application/json", {}, None),
        "poll": (200, FAKE_JPG_OUT, "image/jpeg", {"x-model-used": "sana"}, None),
    }

    def fake_http(method, url, hdrs, payload, timeout):
        calls["gem"].append({"url": url, "timeout": timeout})
        return state["gem"]

    def fake_http_raw(method, url, hdrs, data, timeout):
        calls["cf"].append({"method": method, "url": url, "headers": dict(hdrs), "body": data, "timeout": timeout})
        return state["cf"]

    def fake_http_bytes(url, hdrs, timeout):
        parsed = urllib.parse.urlparse(url)
        calls["poll"].append({"url": url, "timeout": timeout,
                              "ref_kind": ("data" if "image=" in parsed.query else None)})
        return state["poll"]

    orig = (appmod._http, appmod._http_raw, appmod._http_bytes, appmod._enhance_image_prompt)
    appmod._http = fake_http
    appmod._http_raw = fake_http_raw
    appmod._http_bytes = fake_http_bytes
    appmod._enhance_image_prompt = lambda p, edit=False, budget=0.0: (p, "")
    try:
        def clear():
            calls["gem"].clear(); calls["cf"].clear(); calls["poll"].clear()

        # A) Gemini 429 → Cloudflare 성공, Pollinations 미호출, 응답에 토큰 없음
        reset_env()
        os.environ["GEMINI_API_KEY"] = "test-gemini-key"
        os.environ["CLOUDFLARE_ACCOUNT_ID"] = ACCOUNT
        os.environ["CLOUDFLARE_API_TOKEN"] = TOKEN
        clear()
        state["cf"] = (200, json.dumps({"result": {"image": png_b64}, "success": True}).encode(), "application/json", {}, None)
        r = client.post("/api/image/generate", json={"prompt": "고양이 그려 줘", "thread_id": tid}, headers=headers, base_url=BASE)
        j = r.get_json()
        check(r.status_code == 200 and j.get("ok") is True and j.get("image_url"), "Gemini 429 -> Cloudflare success", str(j)[:300])
        check(j.get("model") == "cloudflare/@cf/black-forest-labs/flux-2-klein-4b", "model label cloudflare/<model>", str(j.get("model")))
        check(len(calls["gem"]) == 1 and "generativelanguage.googleapis.com" in calls["gem"][0]["url"], "Gemini tried first", str(calls["gem"]))
        check(len(calls["poll"]) == 0, "Pollinations not called when Cloudflare succeeds", str(calls["poll"]))
        check(len(calls["cf"]) == 1, "Cloudflare called once", str(len(calls["cf"])))
        cf = calls["cf"][0]
        check(cf["method"] == "POST", "Cloudflare uses POST", cf["method"])
        check(cf["url"] == f"{appmod.CLOUDFLARE_AI_BASE}/{ACCOUNT}/ai/run/@cf/black-forest-labs/flux-2-klein-4b",
              "Cloudflare URL uses account id + model path", cf["url"])
        check(cf["headers"].get("Authorization") == f"Bearer {TOKEN}", "Cloudflare Authorization Bearer token")
        check(str(cf["headers"].get("Content-Type", "")).startswith("multipart/form-data; boundary="),
              "Cloudflare Content-Type is multipart/form-data", str(cf["headers"].get("Content-Type")))
        cparts = parse_multipart(cf["headers"]["Content-Type"], cf["body"])
        cnames = [p["name"] for p in cparts]
        check(cnames == ["prompt", "width", "height"], "text-only Cloudflare body has prompt,width,height (no input_image_0)", str(cnames))
        check(cparts[0]["data"].decode() == "고양이 그려 줘", "prompt text sent", str(cparts[0]["data"][:60]))
        check("cf-super-secret-token" not in json.dumps(j) and ACCOUNT not in json.dumps(j),
              "response JSON leaks no Cloudflare token/account", json.dumps(j)[:200])
        url_out = j["image_url"]
        r2 = client.get(url_out, base_url=BASE)
        check(r2.status_code == 200 and r2.data == png_bytes, "GET /api/images returns Cloudflare PNG bytes")
        msgs = client.get(f"/api/threads/{tid}/messages", headers=headers, base_url=BASE).get_json().get("messages") or []
        meta = ((msgs[-1].get("model_results") or {}).get("image") or {})
        check(meta.get("provider") == "cloudflare" and meta.get("model") == "cloudflare/@cf/black-forest-labs/flux-2-klein-4b",
              "thread message stores cloudflare provider meta", str(meta)[:200])
        check(TOKEN not in json.dumps(msgs), "thread messages leak no token")

        # B) 편집: 1200x900 사진 → Cloudflare에 511px 이하 JPEG(input_image_0)로 전달, raw JPEG 응답도 처리
        clear()
        state["cf"] = (200, jpg_bytes, "image/jpeg", {}, None)
        r = client.post("/api/image/generate",
                        json={"prompt": "배경을 바다로 바꿔 줘", "thread_id": tid,
                              "image": {"mime": "image/jpeg", "data": big_edit_b64}},
                        headers=headers, base_url=BASE)
        j = r.get_json()
        check(r.status_code == 200 and j.get("ok") is True, "Cloudflare raw JPEG edit response succeeds", str(j)[:300])
        check(len(calls["cf"]) == 1 and len(calls["poll"]) == 0, "edit went to Cloudflare, not Pollinations", f"cf={len(calls['cf'])} poll={len(calls['poll'])}")
        cf = calls["cf"][0]
        cparts = parse_multipart(cf["headers"]["Content-Type"], cf["body"])
        cnames = [p["name"] for p in cparts]
        check(cnames == ["prompt", "width", "height", "input_image_0"], "edit body has input_image_0", str(cnames))
        img_part = cparts[-1]
        check(img_part["filename"] == "input.jpg" and img_part["content_type"] == "image/jpeg", "input_image_0 is JPEG file part", str(img_part)[:120])
        up = Image.open(io.BytesIO(img_part["data"]))
        check(up.format == "JPEG" and max(up.size) <= 511, "uploaded input_image_0 resized <= 511", str(up.size))
        check(up.size == (511, 383), "input_image_0 keeps aspect ratio", str(up.size))
        check(j.get("model") == "cloudflare/@cf/black-forest-labs/flux-2-klein-4b", "raw JPEG edit model label", str(j.get("model")))
        get_out = client.get(j["image_url"], base_url=BASE)
        check(get_out.status_code == 200 and get_out.data == jpg_bytes, "raw JPEG output saved and served")

        # C) Cloudflare 미설정 → Pollinations 폴백
        reset_env()
        clear()
        state["poll"] = (200, FAKE_JPG_OUT, "image/jpeg", {"x-model-used": "sana"}, None)
        r = client.post("/api/image/generate", json={"prompt": "고양이 그려 줘", "thread_id": tid}, headers=headers, base_url=BASE)
        j = r.get_json()
        check(r.status_code == 200 and j.get("ok") is True and j.get("model") == "pollinations/sana",
              "no Cloudflare env -> Pollinations fallback", str(j)[:250])
        check(len(calls["cf"]) == 0 and len(calls["gem"]) == 0 and len(calls["poll"]) == 1,
              "unconfigured: only Pollinations called", f"cf={len(calls['cf'])} gem={len(calls['gem'])} poll={len(calls['poll'])}")
        msgs = client.get(f"/api/threads/{tid}/messages", headers=headers, base_url=BASE).get_json().get("messages") or []
        meta = ((msgs[-1].get("model_results") or {}).get("image") or {})
        check(meta.get("provider") == "pollinations", "provider meta is pollinations", str(meta)[:160])

        # D) Cloudflare 429(무료 한도) → Pollinations 폴백
        reset_env()
        os.environ["CLOUDFLARE_ACCOUNT_ID"] = ACCOUNT
        os.environ["CLOUDFLARE_API_TOKEN"] = TOKEN
        clear()
        state["cf"] = (429, b'{"errors":[{"code":3040,"message":"Daily free allocation of 10,000 neurons exceeded"}],"success":false}',
                       "application/json", {}, None)
        state["poll"] = (200, FAKE_JPG_OUT, "image/jpeg", {"x-model-used": "sana"}, None)
        r = client.post("/api/image/generate", json={"prompt": "고양이 그려 줘", "thread_id": tid}, headers=headers, base_url=BASE)
        j = r.get_json()
        check(r.status_code == 200 and j.get("ok") is True and j.get("model") == "pollinations/sana",
              "Cloudflare 429 quota -> Pollinations fallback", str(j)[:250])
        check(len(calls["cf"]) == 1 and len(calls["poll"]) == 1, "both Cloudflare and Pollinations called once",
              f"cf={len(calls['cf'])} poll={len(calls['poll'])}")
        check(TOKEN not in json.dumps(j), "fallback response leaks no token")

        # E) Cloudflare 500 오류 → Pollinations 폴백
        clear()
        state["cf"] = (500, b'{"errors":[{"message":"Internal error"}],"success":false}', "application/json", {}, None)
        state["poll"] = (200, FAKE_JPG_OUT, "image/jpeg", {"x-model-used": "sana"}, None)
        r = client.post("/api/image/generate", json={"prompt": "고양이 그려 줘", "thread_id": tid}, headers=headers, base_url=BASE)
        j = r.get_json()
        check(j.get("ok") is True and j.get("model") == "pollinations/sana", "Cloudflare 500 -> Pollinations fallback", str(j)[:250])
        check(len(calls["cf"]) == 1 and len(calls["poll"]) == 1, "500: Cloudflare then Pollinations", f"cf={len(calls['cf'])} poll={len(calls['poll'])}")

        # F) Cloudflare 타임아웃 → Pollinations 폴백
        clear()
        state["cf"] = (None, b"", "", {}, "timeout")
        r = client.post("/api/image/generate", json={"prompt": "고양이 그려 줘", "thread_id": tid}, headers=headers, base_url=BASE)
        j = r.get_json()
        check(j.get("ok") is True and j.get("model") == "pollinations/sana", "Cloudflare timeout -> Pollinations fallback", str(j)[:250])

        # G) Cloudflare 429 + Pollinations 503 → 명확한 한국어 안내
        clear()
        state["cf"] = (429, b'{"errors":[{"message":"You have used your daily free allocation of 10,000 neurons"}]}',
                       "application/json", {}, None)
        state["poll"] = (503, b"Busy right now", "text/plain", {}, None)
        r = client.post("/api/image/generate", json={"prompt": "고양이 그려 줘"}, headers=headers, base_url=BASE)
        j = r.get_json()
        check(j.get("ok") is False and j.get("error") == "quota", "both fail -> quota error", str(j)[:300])
        check("10,000 neurons" in j.get("message", "") and "Pollinations" in j.get("message", "")
              and "무료" in j.get("message", ""), "both-fail message is clear Korean", str(j.get("message")))
        check(TOKEN not in json.dumps(j), "both-fail response leaks no token")

        # H) IMAGE_PROVIDER=cloudflare → Gemini 키가 있어도 Gemini는 건너뛰고 Cloudflare만
        reset_env()
        os.environ["GEMINI_API_KEY"] = "test-gemini-key"
        os.environ["CLOUDFLARE_ACCOUNT_ID"] = ACCOUNT
        os.environ["CLOUDFLARE_API_TOKEN"] = TOKEN
        os.environ["IMAGE_PROVIDER"] = "cloudflare"
        clear()
        state["cf"] = (200, json.dumps({"result": {"image": png_b64}, "success": True}).encode(), "application/json", {}, None)
        r = client.post("/api/image/generate", json={"prompt": "고양이 그려 줘"}, headers=headers, base_url=BASE)
        j = r.get_json()
        check(j.get("ok") is True and j.get("model", "").startswith("cloudflare/"), "IMAGE_PROVIDER=cloudflare succeeds", str(j)[:200])
        check(len(calls["gem"]) == 0 and len(calls["cf"]) == 1 and len(calls["poll"]) == 0,
              "IMAGE_PROVIDER=cloudflare pinned (no Gemini, no Pollinations)",
              f"gem={len(calls['gem'])} cf={len(calls['cf'])} poll={len(calls['poll'])}")

        # I) IMAGE_PROVIDER=pollinations → Cloudflare 설정돼 있어도 Pollinations만
        reset_env()
        os.environ["CLOUDFLARE_ACCOUNT_ID"] = ACCOUNT
        os.environ["CLOUDFLARE_API_TOKEN"] = TOKEN
        os.environ["IMAGE_PROVIDER"] = "pollinations"
        clear()
        state["poll"] = (200, FAKE_JPG_OUT, "image/jpeg", {"x-model-used": "sana"}, None)
        r = client.post("/api/image/generate", json={"prompt": "고양이 그려 줘"}, headers=headers, base_url=BASE)
        j = r.get_json()
        check(j.get("ok") is True and j.get("model") == "pollinations/sana", "IMAGE_PROVIDER=pollinations succeeds", str(j)[:200])
        check(len(calls["gem"]) == 0 and len(calls["cf"]) == 0 and len(calls["poll"]) == 1,
              "IMAGE_PROVIDER=pollinations pinned (no Cloudflare)", f"gem={len(calls['gem'])} cf={len(calls['cf'])} poll={len(calls['poll'])}")

        # J) /api/health에는 키·토큰이 절대 없다
        reset_env()
        r = client.get("/api/health", base_url=BASE)
        j = r.get_json()
        check(r.status_code == 200 and j.get("ok") is True, "health ok", str(j)[:200])
        check(TOKEN not in json.dumps(j) and ACCOUNT not in json.dumps(j) and "cloudflare" not in json.dumps(j).lower(),
              "health does not expose Cloudflare token/account", str(j)[:200])
    finally:
        appmod._http, appmod._http_raw, appmod._http_bytes, appmod._enhance_image_prompt = orig


def main():
    try:
        test_helpers()
        test_routes()
    finally:
        reset_env()
        shutil.rmtree(TMP, ignore_errors=True)
    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}/{CHECKS}: {FAILS}")
        sys.exit(1)
    print(f"ALL PASSED ({CHECKS} checks)")


if __name__ == "__main__":
    main()
