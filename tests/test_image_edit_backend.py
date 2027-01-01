"""사진 편집·합성 백엔드 경로 점검(POST /api/image/generate).

실제 외부 API 없이 Flask test_client로:
- 편집 요청이면 IMAGE_EDIT_ENHANCE_INSTRUCTION용 edit=True로 프롬프트를 다듬는지
- 큰 참고 사진은 https 공개 URL(/api/images/<hex>.<ext>)로 잠깐 올라갔다가 요청 끝에 지워지는지
- 작은 참고 사진은 data URL로 바로 넘어가는지
- Pollinations 402(무료 한도)·503(바쁨)·비이미지 응답·타임아웃 때 메시지가 명확한지
- 만든 그림이 저장되고 스레드 메시지에 edit 메타가 남는지

실행: python3 aipt-web-ui/tests/test_image_edit_backend.py
(외부 키 환경변수는 비운 채로 실행: env -u GEMINI_API_KEY -u GROQ_API_KEY ...)
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sys
import tempfile
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

TMP = tempfile.mkdtemp(prefix="aipt-img-test-")
os.environ["DATA_DIR"] = TMP
for k in ("TURSO_DATABASE_URL", "TURSO_AUTH_TOKEN", "GEMINI_API_KEY", "GROQ_API_KEY",
          "OPENROUTER_API_KEY", "NVIDIA_API_KEY", "PUBLIC_BASE_URL"):
    os.environ.pop(k, None)

import app as appmod  # noqa: E402

BASE = "https://aipt-web.onrender.com"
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


FAKE_JPG = b"\xff\xd8\xff\xe0" + b"0" * 4000  # 매직 넘버가 JPEG인 더미 출력


def main():
    client = appmod.app.test_client()

    # 가입 + 스레드
    r = client.post("/api/auth/signup", json={"username": "edittester", "password": "test1234!"}, base_url=BASE)
    j = r.get_json()
    check(r.status_code == 200 and j.get("ok"), "signup", str(j))
    headers = {"Authorization": "Bearer " + j["token"]}
    r = client.post("/api/threads", json={}, headers=headers, base_url=BASE)
    tid = r.get_json()["thread"]["id"]

    calls = {"enhance": [], "poll": []}
    state = {"status": 200, "body": FAKE_JPG, "ctype": "image/jpeg", "hs": {"x-model-used": "sana"}, "neterr": None}

    def fake_enhance(prompt, edit=False, budget=0.0):
        calls["enhance"].append({"prompt": prompt, "edit": edit})
        if edit:
            return ("Edit the attached photo: replace the logo with Cruisym, keep the rest of the photo the same, "
                    "photorealistic, natural lighting, sharp focus, high quality, highly detailed, no watermark", "test:model")
        return ("A cute cat sitting on a sofa, high quality", "test:model")

    def fake_http_bytes(url, hdrs, timeout):
        parsed = urllib.parse.urlparse(url)
        q = urllib.parse.parse_qs(parsed.query)
        ref = (q.get("image") or [None])[0]
        # 참고 사진이 공개 URL이면 요청 시점에 실제로 올라가 있는지 확인한다.
        ref_exists = None
        if ref and ref.startswith(BASE + "/api/images/"):
            name = ref.rsplit("/", 1)[1]
            ref_exists = os.path.exists(os.path.join(appmod._images_dir(), name))
        calls["poll"].append({"prompt": urllib.parse.unquote(parsed.path.rsplit("/prompt/", 1)[-1]),
                              "ref_kind": ("url" if (ref or "").startswith("http") else ("data" if ref else None)),
                              "ref": ref, "ref_exists": ref_exists, "timeout": timeout})
        return state["status"], state["body"], state["ctype"], state["hs"], state["neterr"]

    orig_enhance, orig_http = appmod._enhance_image_prompt, appmod._http_bytes
    appmod._enhance_image_prompt = fake_enhance
    appmod._http_bytes = fake_http_bytes
    try:
        gen_dir = appmod._images_dir()

        # 1) 큰 참고 사진 + 합성 요청 → 공개 URL 임시 업로드 → 요청 끝나면 삭제
        big = (b"\xff\xd8\xff\xe1" + os.urandom(24000))
        big_b64 = base64.b64encode(big).decode("ascii")
        check(len("data:image/jpeg;base64," + big_b64) > appmod.POLLINATIONS_DATAURL_MAX, "large photo uses URL path")
        state.update(status=200, body=FAKE_JPG, ctype="image/jpeg", hs={"x-model-used": "sana"}, neterr=None)
        prompt = "조이맥스 로고 뭐 자연스럽게 크루심으로 합성해줘"
        r = client.post("/api/image/generate", json={"prompt": prompt, "thread_id": tid,
                                                     "image": {"mime": "image/jpeg", "data": big_b64}},
                        headers=headers, base_url=BASE)
        j = r.get_json()
        check(r.status_code == 200 and j.get("ok") and j.get("image_url"), "edit request succeeds", str(j)[:300])
        check(calls["enhance"][-1]["edit"] is True and calls["enhance"][-1]["prompt"] == prompt,
              "edit prompt enhanced with edit=True", str(calls["enhance"][-1]))
        pc = calls["poll"][-1]
        check(pc["ref_kind"] == "url" and pc["ref"].startswith(BASE + "/api/images/"), "large photo passed as public URL", str(pc)[:200])
        check(pc["ref_exists"] is True, "temp reference file existed during Pollinations call")
        tmp_name = pc["ref"].rsplit("/", 1)[1]
        check(not os.path.exists(os.path.join(gen_dir, tmp_name)), "temp reference file deleted after request")
        out_name = j["image_url"].rsplit("/", 1)[1]
        check(os.path.exists(os.path.join(gen_dir, out_name)), "generated image saved")
        r2 = client.get(j["image_url"], base_url=BASE)
        check(r2.status_code == 200 and r2.data == FAKE_JPG, "GET /api/images/<name> returns image")
        msgs = client.get(f"/api/threads/{tid}/messages", headers=headers, base_url=BASE).get_json().get("messages") or []
        meta = ((msgs[-1].get("model_results") or {}).get("image") or {})
        check(meta.get("edit") is True and meta.get("url") == j["image_url"] and meta.get("provider") == "pollinations",
              "thread message stores edit image meta", str(meta)[:200])
        check(meta.get("enhanced_prompt", "").startswith("Edit the attached photo:"), "enhanced_prompt stored")

        # 2) 작은 참고 사진 → data URL로 바로 전달, 임시 파일 없음
        small = b"\x89PNG\r\n\x1a\n" + b"0" * 300
        small_b64 = base64.b64encode(small).decode("ascii")
        state.update(status=200, body=FAKE_JPG, ctype="image/jpeg", hs={"x-model-used": "sana"}, neterr=None)
        before = set(os.listdir(gen_dir))
        r = client.post("/api/image/generate", json={"prompt": "이거 바까줘", "thread_id": tid,
                                                     "image": {"mime": "image/png", "data": small_b64}},
                        headers=headers, base_url=BASE)
        j = r.get_json()
        check(j.get("ok") is True, "small photo edit succeeds", str(j)[:200])
        pc = calls["poll"][-1]
        check(pc["ref_kind"] == "data" and pc["ref"].startswith("data:image/png;base64,"), "small photo passed as data URL", str(pc)[:120])
        check(calls["enhance"][-1]["edit"] is True, "small photo edit enhanced with edit=True")
        after = set(os.listdir(gen_dir))
        check(len(after - before) == 1, "only final image added to generated dir", str(after - before))

        # 3) 402 무료 한도 → 남은 초 안내
        state.update(status=402, body=b"FREE_LIMIT: Retry after 37s", ctype="text/plain", hs={"retry-after": "37"}, neterr=None)
        r = client.post("/api/image/generate", json={"prompt": "사진 합성해줘",
                                                     "image": {"mime": "image/png", "data": small_b64}},
                        headers=headers, base_url=BASE)
        j = r.get_json()
        check(j.get("ok") is False and j.get("error") == "rate_limit" and "37초" in j.get("message", "")
              and "45초에 1장" in j.get("message", ""), "402 rate limit message clear", str(j))

        # 4) 503 바쁨 → 명확한 안내
        state.update(status=503, body=b"Busy right now", ctype="text/plain", hs={}, neterr=None)
        r = client.post("/api/image/generate", json={"prompt": "사진 합성해줘",
                                                     "image": {"mime": "image/png", "data": small_b64}},
                        headers=headers, base_url=BASE)
        j = r.get_json()
        check(j.get("ok") is False and j.get("error") == "busy" and "바빠요" in j.get("message", ""), "503 busy message clear", str(j))

        # 5) 200이어도 이미지가 아닌 응답이면 오류
        state.update(status=200, body=b"<html>not an image</html>", ctype="text/html", hs={}, neterr=None)
        r = client.post("/api/image/generate", json={"prompt": "사진 합성해줘",
                                                     "image": {"mime": "image/png", "data": small_b64}},
                        headers=headers, base_url=BASE)
        j = r.get_json()
        check(j.get("ok") is False and j.get("error") == "bad_response", "non-image 200 rejected", str(j))

        # 6) 타임아웃
        state.update(status=None, body=b"", ctype="", hs={}, neterr="timed out")
        r = client.post("/api/image/generate", json={"prompt": "사진 합성해줘",
                                                     "image": {"mime": "image/png", "data": small_b64}},
                        headers=headers, base_url=BASE)
        j = r.get_json()
        check(j.get("ok") is False and j.get("error") == "timeout" and "시간이 너무 오래" in j.get("message", ""), "timeout message clear", str(j))

        # 7) https 공개 주소를 만들 수 없는 로컬 호스트에서 큰 사진 → 준비 실패 안내
        state.update(status=200, body=FAKE_JPG, ctype="image/jpeg", hs={"x-model-used": "sana"}, neterr=None)
        r = client.post("/api/image/generate", json={"prompt": "사진 합성해줘",
                                                     "image": {"mime": "image/jpeg", "data": big_b64}},
                        headers=headers, base_url="http://localhost:5000")
        j = r.get_json()
        check(j.get("ok") is False and j.get("error") == "edit_unavailable" and "다시 시도" in j.get("message", ""),
              "local http large photo -> edit_unavailable message", str(j))

        # 8) 로그인 없이는 거부
        r = client.post("/api/image/generate", json={"prompt": "사진 합성해줘"}, base_url=BASE)
        check(r.status_code == 401, "unauthenticated -> 401", str(r.status_code))
    finally:
        appmod._enhance_image_prompt, appmod._http_bytes = orig_enhance, orig_http

    print()
    if FAILS:
        print(f"FAILED {len(FAILS)}/{CHECKS}: {FAILS}")
    else:
        print(f"ALL PASSED ({CHECKS} checks)")
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
