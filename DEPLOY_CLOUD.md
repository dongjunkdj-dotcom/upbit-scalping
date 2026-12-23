# ☁️ PC 꺼두어도 24시간 폰으로 접속하기 (Streamlit Cloud 무료 배포 가이드)

비용은 **$0 (무료)** 이며 신용카드 등록도 필요 없습니다.

## 1단계: GitHub 비공개 저장소(Private Repository) 만들기
1. [GitHub](https://github.com)에 로그인한 뒤 오른쪽 위 **`+` → `New repository`** 클릭
2. **Repository name** 입력 (예: `upbit-scalping`)
3. **Private** (비공개) 선택 후 **`Create repository`** 클릭
4. **`uploading an existing file`** 링크를 클릭해 아래 파일들만 드래그해서 올리고 **`Commit changes`** 클릭:
   - `app.py`, `analyzer.py`, `upbit_client.py`, `chat_assistant.py`, `onchain_tracker.py`, `requirements.txt`, `.streamlit/config.toml`
   - *(주의: `.env` 파일은 절대 GitHub에 올리지 마세요! `upbit-btc-scalping-cloud.zip`을 풀면 `.env`가 제외된 깨끗한 파일만 들어 있습니다.)*

## 2단계: Streamlit Community Cloud 연결
1. [https://share.streamlit.io](https://share.streamlit.io) 접속 → **Continue with GitHub** 로그인
2. **`Create app`** → **`Deploy a public app from GitHub`** (또는 Private repo 선택) 클릭
3. 방금 만든 저장소(`upbit-scalping`), Branch(`main`), Main file path(`app.py`) 선택
4. **Advanced settings...** 클릭 → **`Secrets`** 칸에 아래 내용 붙여넣기:
   ```toml
   GEMINI_API_KEY = "여기에_내_Gemini_API_키_입력"
   MOBILE_ACCESS_PIN = "원하는_숫자_비밀번호"
   ```
5. **`Deploy!`** 클릭 후 1~2분 기다리면 **`https://내앱이름.streamlit.app`** 주소가 생성됩니다!

## 3단계: 폰에서 접속
- 생성된 `https://내앱이름.streamlit.app` 주소를 폰 브라우저(크롬/사파리)에서 열고, 홈 화면에 추가하면 앱처럼 24시간 언제든 접속할 수 있습니다.
