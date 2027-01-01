# AIPT — 독립 웹 배포 패키지

네 AI(Gemini · Groq · OpenRouter · NVIDIA)가 각자 답하고, 하나의 최종 답으로 정리해 주는 웹 앱 **AIPT**를
외부 무료 호스팅(Render 등)에 그대로 올려 `https://...` 주소로 쓰기 위한 패키지예요.

## 기능

- 질문 하나로 네 AI가 동시에 답하고, 헤드 코치가 마크다운 최종 답(핵심 요약 → 자세한 설명)으로 정리해요.
- 사진 첨부(앨범·카메라): 사진을 보는 AI(Gemini, Groq)가 사진 내용·글자(스캔)를 읽어 답해요. 못 보는 AI는 "사진을 못 봐요"로 표시돼요.
- 마이크 버튼으로 말해서 입력(Web Speech API, ko-KR), 통화 버튼으로 음성 대화(듣기 → 답 → 읽어 주기)를 할 수 있어요.
- `+` 메뉴: 사진 첨부, 질문 모드(빠른 답·자세히·아이디어·코드), 그림 만들어 달라고 하기, 맨 아래 **최신 정보 끄기/켜기**(웹 검색, 기본 켜짐 · Google 뉴스 RSS).
- 최종 답 전체 복사, 코드블록마다 코드만 복사 버튼.
- 계정 로그인·대화 저장(스레드), 다크/라이트 모드.
- 첫 화면: 검정 바탕 + 아래에서 위로 올라오는 파랑 글로우, AIPT 타이틀, 시작 버튼, 추천 질문 버튼(4개).
- 하단 알약 입력창(+ · 마이크 · 보내기), 맨 아래로 스크롤 버튼.
- 사이드바(드로어): 새 채팅 · 이미지 · 라이브러리 · 플러그인 · 더 보기, 대화 검색(제목·내용), 최근 대화 접기, 대화 고정·이름 바꾸기·삭제.
- 그림 요청("고양이 그려 줘", "~ 사진 만들어 줘"): `/api/image/generate`가 ① 연결된 무료 텍스트 AI(Groq → Gemini → OpenRouter → NVIDIA)로 요청을 상세한 영어 그림 프롬프트로 다듬고 ② Gemini 이미지 모델(`gemini-3.1-flash-lite-image` → `gemini-2.5-flash-image`, `GEMINI_IMAGE_MODEL`로 지정 가능)을 먼저 시도한 뒤 ③ 실패하면(무료 키 429 등) **Cloudflare Workers AI `FLUX.2 [klein] 4B`**(`@cf/black-forest-labs/flux-2-klein-4b`, `CLOUDFLARE_ACCOUNT_ID`·`CLOUDFLARE_API_TOKEN` 둘 다 있을 때, 무료 하루 10,000 neurons, 1024×1024, 워터마크 없음)로, 그것도 안 되면 ④ **Pollinations 무료 API**(키·결제 불필요, `image.pollinations.ai`, 모델 `sana`, 768×768)로 그림을 만들어 성공 처리해요. 다듬기·모든 이미지 엔진이 실패하면 짧은 이유를 보여 주고 일반 텍스트 답변으로 폴백해요. 만든 그림은 `data/generated/`에 저장하고 스레드에 남겨 다시 열어도 보여요. `IMAGE_PROVIDER=gemini|cloudflare|pollinations`로 한 엔진만 고정할 수도 있어요.
- 사진 첨부 + 편집 요청("이거 좀 다듬어 줘", "배경 바꿔 줘", "사람 지워 줘" 등): 같은 `/api/image/generate`로 보내 `image`(참고 사진)와 함께 다시 그려요. Gemini·Cloudflare가 되면 첨부 사진을 그대로/줄여서 넘기는 진짜 편집이고(Cloudflare는 가장 긴 변 511px 이하 JPEG로 줄여 `input_image_0`로 전송), Pollinations로 폴백하면 img2img(`image=`)로 다시 그려요. Pollinations 폴백은 작은 사진은 data URL, 큰 사진은 `/api/images/<hex>.<ext>` 공개 주소를 잠깐 빌려 넘기고 요청이 끝나면 지워요. Pollinations `sana`는 참고 사진을 바탕으로 **새로 그리는** 방식이라 원본 인물·물건의 세부가 조금씩 달라질 수 있고, 진짜 픽셀 단위 편집(Gemini/Kontext)은 아닙니다.
  > 참고(2027-01-02 실측): 무료 Gemini 키는 `gemini-2.5-flash-image`·`gemini-3.1-flash-lite-image` 모두 HTTP 429(무료 등급 미제공)이고, Pollinations 무료 클래식 경로는 ① 네트워크(IP)당 **45초에 1장** ② 모델 `sana` 하나 ③ 요청 크기와 관계없이 **768×768** ④ `nologo=true`도 무시되고 우하단에 `pollinations.ai` 워터마크가 박힘이 제한이에요. 무료 한도에 걸리면 "약 N초 뒤에 다시 시도해 줘" 안내를 돌려줘요. 서버 IP를 여러 사용자가 함께 쓰므로 한도도 함께 써요. Pollinations가 바쁠 때는 HTTP 503과 함께 `Busy right now` 안내 JPEG를 보내오는데(2027-01-02 실측, 91,585바이트 고정), HTTP 200 + `image/*` + 실제 이미지 바이트일 때만 성공으로 보고 503은 "지금 바빠요" 오류로 처리해요.
- 대화 API: `GET /api/threads?q=검색어`(제목·내용 검색, 일치 미리보기 `snippet`), `PATCH /api/threads/<id>`(`title`, `pinned`), `POST /api/image/generate`, `GET /api/images/<파일>`.
  > 참고: 생성 이미지는 `DATA_DIR/generated/` 파일로 저장돼요. Render 무료 플랜은 파일 시스템이 임시라서 재배포·재시작 후에는 예전에 만든 그림 파일이 사라질 수 있어요.

## 들어 있는 파일

| 파일 | 역할 |
| --- | --- |
| `app.py` | Flask 백엔드. `/` 에서 `index.html`을 열어 주고, 계정·대화 저장(Turso 또는 로컬 SQLite), AI 호출, 통합 정리, `/api/health` 헬스체크를 담당해요. |
| `index.html` | 화면(다크/라이트 UI). 외부 CDN·폰트 없이 인라인 SVG만 써요. |
| `requirements.txt` | `flask`, `gunicorn`, `Pillow`(Cloudflare 편집 사진 511px 리사이즈용) |
| `Procfile` | gunicorn 실행 명령 |
| `render.yaml` | Render 블루프린트(무료 플랜, Python 3.12, API 키 4개·Turso DB 2개·Cloudflare 2개는 `sync: false`로만 선언) |
| `.env.example` | 환경변수 이름 예시(값 없음) |
| `.gitignore` | `data/`, `.env`, `*.db`, `__pycache__/`, `.venv/` 제외 |

> API 키는 코드 어디에도 들어 있지 않아요. 오직 호스팅 서비스의 **환경변수**에서만 읽어요.
> 필요한 4개: `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `NVIDIA_API_KEY`
> 선택(계정·대화 영구 저장): `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN` — 둘 다 있으면 Turso에 저장하고, 없으면 로컬 SQLite(`data/aipt.db`)로 동작해요.
> 선택(무료 이미지 생성·편집): `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` — 둘 다 있으면 Gemini 다음으로 Cloudflare Workers AI를 시도하고, 없으면 기존처럼 Pollinations로 폴백해요. 모델은 `CLOUDFLARE_IMAGE_MODEL`(기본 `@cf/black-forest-labs/flux-2-klein-4b`)로 바꿀 수 있어요.

---

## 1. GitHub에 올리기

Render는 GitHub 저장소를 연결해서 배포해요. (zip 업로드만 되는 곳이면 이 폴더를 그대로 zip으로 올려도 돼요.)

1. github.com에서 **New repository** → 이름 예: `aipt-web` → **Create repository**
2. 저장소 화면에서 **Add file → Upload files** 를 눌러 이 폴더 안의 파일을 전부 끌어다 놓기
   - `app.py`, `index.html`, `requirements.txt`, `Procfile`, `render.yaml`, `.env.example`, `.gitignore`, `README.md`
   - `.env` 파일은 **절대 올리지 마세요.** (실제 키가 들어가는 파일이라 `.gitignore`에도 넣어 두었어요.)
3. **Commit changes** 클릭

## 2. Render에서 배포하기 (추천)

1. [render.com](https://render.com) 접속 → **Get Started** → GitHub 계정으로 로그인
2. 대시보드에서 **New +** → **Blueprint** → 방금 만든 저장소 선택 → **Connect**
3. `render.yaml`을 자동으로 읽어요. 이름이 `aipt-web`인 웹 서비스가 뜨고, `sync: false`로 표시된 4개 키 값을 화면에서 입력하라고 나와요.
   - `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `NVIDIA_API_KEY`, `MISTRAL_API_KEY` 에 각각의 키를 붙여넣기
4. **Apply / Deploy** 클릭 → 몇 분 기다리면 배포 완료
5. 위에 나오는 주소(`https://aipt-web-xxxx.onrender.com`)로 접속!
   - 주소 끝에 `/api/health` 를 붙여서 `{"ok":true}` 가 보이면 정상이에요.

### Blueprint 없이 수동으로 만들 때

**New + → Web Service** → 저장소 선택 후 아래처럼 설정해도 똑같아요.

- Runtime: **Python 3**
- Build Command: `pip install -r requirements.txt`
- Start Command: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 8 --timeout 60`
- Instance Type: **Free**
- Environment Variables:
  - `PYTHON_VERSION` = `3.12.8`
  - 위 4개 API 키

## (대안) Cloudtype 등 다른 무료 호스팅

GitHub 연결 후 Python 런타임으로 만들고, 시작 명령만
`gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 8 --timeout 60`
로 넣으면 돼요. 환경변수 4개는 똑같이 넣어 주세요. (`PORT` 환경변수는 호스팅이 자동으로 넣어 주는 값을 그대로 써요.)

---

## ⚠️ 꼭 알아 둘 점 (Render 무료 플랜)

- **15분 동안 아무도 안 들어오면 자동 슬립(sleep)** 돼요. 다시 들어가면 깨어나는 데 **약 30~50초** 걸려서 첫 화면이 조금 늦게 떠요. 두 번째부터는 빨라요.
- 무료 플랜은 디스크가 임시(휘발성)라 서비스가 재시작·재배포되면 로컬 SQLite 파일(`data/aipt.db`)이 새로 만들어져요. 즉 **가입해 둔 계정과 저장된 대화가 초기화**돼요. (AI 키는 환경변수라 그대로 남아요.)
  - 그래서 **Turso 무료 DB**를 연결해 두면 재시작·재배포·슬립 이후에도 계정·세션(30일)·대화 스레드·메시지가 그대로 남아요. 아래 「Turso DB 연결」을 참고하세요.
- API 키가 없거나 잘못되면 화면에 "서버 환경변수에 API 키가 설정되지 않았어" 안내가 뜨고, 상태 점이 **연결 대기**로 표시돼요. Render → 서비스 → **Environment**에서 키를 넣고 저장하면 자동으로 다시 배포돼요.
- 키를 바꾸거나 다시 배포할 때는 Render 대시보드의 **Manual Deploy → Deploy latest commit** 또는 저장소에 새 커밋을 푸시하면 돼요.
- 키 발급처(무료): Google AI Studio(Gemini), Groq Console, OpenRouter, NVIDIA NIM. 키를 채팅·코드·깃허브에 직접 붙여 넣지 말고 호스팅 환경변수에만 넣어 주세요.

## Turso DB 연결 (계정·대화 영구 저장)

`TURSO_DATABASE_URL`과 `TURSO_AUTH_TOKEN`을 **둘 다** 환경변수에 넣으면 서버가 로컬 SQLite 대신 Turso에 계정·세션·대화를 저장해요. 하나라도 없으면 기존 로컬 SQLite로 자동 폴백하고, 기존 API·동작은 그대로예요.

1. [turso.tech](https://turso.tech) 가입 → **Create Database** (무료) → 만들어진 DB의 URL(`libsql://<이름>-<조직>.turso.io`) 복사
2. DB 화면에서 **Tokens → Create Token** (읽기·쓰기) → 토큰 복사 (한 번만 보여요)
3. Render → 서비스 `aipt-web` → **Environment** → 아래 두 개 추가 → **Save Changes** (자동 재배포)
   - `TURSO_DATABASE_URL` = `libsql://<이름>-<조직>.turso.io`
   - `TURSO_AUTH_TOKEN` = 발급한 토큰
4. 재배포 후 `https://<주소>/api/health` 에서 `{"ok":true,"db":"turso"}` 가 보이면 연결된 거예요.
   - 테이블(`users`, `sessions`, `threads`, `messages`)은 첫 요청 때 서버가 자동으로 만들어요.
   - `db`가 `"sqlite"`로 보이면 두 환경변수 이름이 정확한지 확인하세요.

- 서버는 `libsql://` 주소를 `https://.../v2/pipeline`(Turso SQL over HTTP)로 자동 변환하고, `Authorization: Bearer <토큰>`으로 요청해요. 추가 파이썬 패키지는 필요 없어요(표준 라이브러리 `urllib`만 사용).
- `TURSO_DATABASE_URL`·`TURSO_AUTH_TOKEN`은 깃허브·코드에 넣지 말고 호스팅 환경변수에만 넣으세요.
- 로컬에서 Turso로 시험하려면 같은 두 변수를 `export`한 뒤 `python3 app.py`를 실행하면 돼요. (변수를 지우면 다시 로컬 `data/aipt.db`를 써요.)

## Cloudflare Workers AI (무료 이미지 생성·편집)

`CLOUDFLARE_ACCOUNT_ID`와 `CLOUDFLARE_API_TOKEN`을 **둘 다** 환경변수에 넣으면 그림 요청 때 Gemini 다음으로 `@cf/black-forest-labs/flux-2-klein-4b`(FLUX.2 [klein] 4B)를 시도해요. 무료 계정 하루 10,000 neurons 한도로 1024×1024 고화질·워터마크 없는 그림을 만들고, 한도를 다 쓰면 자동으로 Pollinations로 폴백해요. 둘 다 없으면 기존과 똑같이 동작해요.

1. [dash.cloudflare.com](https://dash.cloudflare.com) 가입(무료) → **Workers & Pages** → Overview 오른쪽 위 **Account ID** 복사
2. **My Profile → API Tokens → Create Token → Workers AI** 템플릿(Workers AI 실행 권한, 계정 범위) → 토큰 복사 (한 번만 보여요)
3. Render → 서비스 `aipt-web` → **Environment** → 아래 두 개 추가 → **Save Changes** (자동 재배포)
   - `CLOUDFLARE_ACCOUNT_ID` = 복사한 Account ID
   - `CLOUDFLARE_API_TOKEN` = 발급한 토큰
4. (선택) `CLOUDFLARE_IMAGE_MODEL`로 다른 모델을 지정하거나, `IMAGE_PROVIDER=cloudflare`로 한 엔진만 고정할 수 있어요.

- 요청은 공식 스펙대로 `multipart/form-data`로 보내고(`prompt`, `width=1024`, `height=1024`, 편집 시 `input_image_0`), `steps`는 모델이 4로 고정이라 보내지 않아요.
- 편집 사진은 모든 입력 이미지가 512×512 미만이어야 해서 Pillow로 EXIF 회전을 반영하고 투명 PNG는 흰 배경에 합성한 뒤 가장 긴 변 511px 이하 JPEG로 줄여 보내요.
- 한도 문구(`10,000 neurons`, `daily free allocation`)나 HTTP 429가 오면 무료 한도 초과로 보고 Pollinations로 폴백해요. Pollinations까지 실패하면 두 이유를 합친 한국어 안내를 보여 줘요.
- `/api/health`와 응답·스레드 기록에는 Cloudflare Account ID·토큰 값을 절대 넣지 않아요.

## 로컬에서 미리 켜 보기 (선택)

```bash
cd aipt-web
pip install -r requirements.txt
export GEMINI_API_KEY=... GROQ_API_KEY=... OPENROUTER_API_KEY=... NVIDIA_API_KEY=... MISTRAL_API_KEY=...
PORT=5000 python3 app.py
# 브라우저에서 http://localhost:5000
```

- `PORT`: 서버 포트(기본 5000)
- `DATA_DIR`: SQLite 저장 폴더(기본 `./data`, 없으면 자동 생성)
