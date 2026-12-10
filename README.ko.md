# Legal Search MCP

[English](README.md) | 한국어

한국 판례와 법령, 양형 데이터를 [MCP](https://modelcontextprotocol.io) 도구로
제공합니다. AI 클라이언트를 연결해 판례를 찾고, 특정 날짜의 조문을 확인하고,
판결문이 판단한 내용을 원문으로 확인하고, 사건의 죄명들에 대한 법정형과 양형기준
권고 범위, 실제 선고형을 한 번에 모아 볼 수 있습니다.

읽기만 하는 도구 여섯 개입니다.

| 도구 | 하는 일 |
|---|---|
| `precedent_search` | 사실관계·죄명·법원·연도·사건번호로 판결 찾기 |
| `precedent_dive` | 판결문 한 건을 읽고 물어본 것에 답하기 |
| `statute_search` | 법령명·키워드로 법령·행정규칙·조세조약 찾기(법령명과 조문 번호를 함께 쓰면 그 조문 본문) |
| `statute_read` | 찾은 법령의 조문 본문(현행 또는 특정 시점)이나 조문 제목 목록 |
| `sentencing_search` | 죄명·법률명으로 공식 죄명 찾기(후보마다 id·조문·양형기준·유죄 판결 수, 같은 행위에 적용될 수 있는 다른 죄) |
| `sentencing_read` | 찾은 id로 죄명 하나 또는 여럿의 법정형·양형기준 권고 범위·양형인자·1심 실선고 |

무료 법률AI 서비스 [로풀 (Lawful)](https://lawful.crow-tit.com)에서 사용하는 MCP
도구를 공개한 저장소입니다. `src/lawful_mcp/harness_local`의 도구는 호스티드 서비스가
돌리는 코드를 고치지 않고 그대로 옮긴 것이고, 이 저장소는 직접 띄울 수 있는 서버와
샘플 코퍼스를 더합니다. 웹앱과 호스티드 Agent API는 별도로 관리합니다.
연구용 프로토타입과 벤치마크는
[`legal_mcp`](https://github.com/LimEulYoung/legal_mcp)에 보관합니다([논문](#논문)).

## 빠른 시작 — 호스티드

법령 개정 이력을 포함한 전체 코퍼스를 호스티드 서비스에서 제공합니다.
호출 횟수 제한은 없으며, 연결 방법은 세 가지입니다.

**Claude·ChatGPT 웹 — 코드 없이.** 커스텀 커넥터에 아래 주소를 넣고 OAuth
로그인만 하면 도구 6종이 붙습니다. API 키도 필요 없습니다.

```
https://mcp.crow-tit.com/mcp
```

메뉴 클릭 순서까지 적은 단계별 안내: [crow-tit.com/docs#mcp](https://crow-tit.com/docs#mcp)

**Claude Code** — 한 줄이면 됩니다. 키는
[console.crow-tit.com](https://console.crow-tit.com)에서 무료 발급:

```bash
claude mcp add --transport http lawful https://mcp.crow-tit.com/mcp \
  --header "Authorization: Bearer ct_..."
```

**HTTP MCP 설정을 지원하는 클라이언트** — 같은 키를 사용합니다. 설정 형식은
클라이언트마다 다르며, `mcpServers`의 HTTP 항목을 받는 경우 아래처럼 설정합니다.

```json
{
  "mcpServers": {
    "lawful": {
      "url": "https://mcp.crow-tit.com/mcp",
      "headers": { "Authorization": "Bearer ct_..." }
    }
  }
}
```

## 빠른 시작 — 직접 띄우기

**Python 3.11 이상**이 필요합니다. 가상환경에 설치하면 API 키 없이 동봉된 샘플로
실행할 수 있습니다.

```bash
git clone https://github.com/LimEulYoung/lawful-mcp
cd lawful-mcp
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

로컬 stdio 클라이언트에는 아래 경로를 클론한 디렉터리의 절대 경로로 바꿔 등록합니다.
서버는 클라이언트가 실행합니다.

```json
{
  "mcpServers": {
    "lawful-mcp": {
      "command": "/absolute/path/to/lawful-mcp/.venv/bin/lawful-mcp"
    }
  }
}
```

HTTP로 연결하려면 다음 명령으로 실행합니다. 접속 주소는 `http://127.0.0.1:8100/mcp`입니다.

```bash
.venv/bin/lawful-mcp --transport http --port 8100
```

직접 실행하는 서버에는 인증과 사용량 계측이 없습니다. HTTP 주소를 공유하는 경우
접근 제어는 배포 환경에서 구성합니다.

### 설정과 데이터 흐름

설정 목록은 [`.env.example`](.env.example)에 있습니다. 서버는 프로세스의 환경변수를
읽으며 **`.env` 파일을 자동으로 읽지 않습니다.** 실행하는 셸에서 값을 export하거나
MCP 클라이언트의 `env` 설정으로 전달하세요.

기본 설정에서는 도구 다섯 개가 로컬 코퍼스만으로 동작합니다. `precedent_dive`를 추가하면
선택한 공개 판결문과 사건 메타데이터, 입력한 질문을 설정한 모델 엔드포인트로 보냅니다.
질문에는 해당 공개 판례에서 확인할 쟁점만 넣으세요.

```bash
export DIVE_API_KEY=...
export DIVE_BASE_URL=https://api.openai.com/v1   # any OpenAI-compatible endpoint
export DIVE_MODEL=...
```

세 값을 모두 설정해야 `precedent_dive`가 등록됩니다. 설정하지 않아도 나머지 다섯은
동작합니다. 설정을 바꾼 뒤에는 서버를 다시 시작하세요.

`precedent_search`는 선택 인자 `issue`(이 검색으로 답을 찾으려는 법적 질문)도 받습니다.
`JEV_API_KEY`(OpenRouter 키)를 설정하면 후보 판례마다 결과 블록(공개 판례 메타데이터·
판결요지나 판시사항·발췌)과 그 질문, 검색어를 OpenRouter의 Jev 엔드포인트로 보내, 그 질문을
직접 판단한 판례를 앞에 냅니다. 키가 없거나 요청이 실패하거나 1.5초를 넘기면 키워드 검색 순서를
그대로 쓰고 응답에 그렇게 적습니다.

### 설치 확인

테스트는 동봉 샘플과 별도의 재현 데이터를 사용하므로 네트워크나 모델 키가 필요 없습니다.

```bash
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest tests/ -q
```

## 코퍼스

도구는 SQLite 파일 하나를 읽습니다. 동봉 샘플의 크기는 약 49MiB입니다.

| | 샘플 (`data/fixture.db`) | 호스티드 |
|---|---|---|
| 판결 | 600 | 220,000+ |
| 법령 | 주요 27개, 현행 조문과 부칙 | 전체, 개정 이력까지 |
| 행정규칙 | 20 | 전체 |
| 조세조약 | 3개국과 다자 조약, 7건 | 전체 |
| 양형기준 | 전량 | 전량 |
| 죄명 체계 | 전량 | 전량 |

샘플은 로컬 체험과 테스트에 사용할 수 있습니다. 전체 코퍼스는 호스티드 서비스에서
이용하거나, 직접 관리하는 호환 DB를 `CORPUS_DB`로 지정하세요.

샘플의 법령은 2026년 11월 4일에 시행 중인 문언입니다. 그 뒤에 시행되는 개정과 옛 문언은
싣지 않으므로, 다른 날짜 기준 조회는 호스티드 코퍼스를 이용하세요.

법령 조회는 코퍼스에 해당 정보가 있으면 폐지와 유효기간 만료 등의 효력 상실을 구분합니다.
샘플의 효력 상실 명부는 비어 있으며, 이 판정은 별도로 구성한 테스트 데이터로 검증합니다.

조세조약은 같은 상대국 문서와 다자 조약을 발효일순으로 함께 보여 줍니다. 법제처 원문에
통합본도 종료 표시도 없어서, 어느 문언이 현행인지는 도구가 단정하지 않습니다.

기본 검색은 트라이그램과 [Kiwi](https://github.com/bab2min/kiwipiepy) 형태소 인덱스의
순위를 RRF(reciprocal rank fusion)로 합칩니다. 형태소 인덱스 덕분에 `사기`, `절도`,
`폭행`처럼 두 글자인 죄명도 검색됩니다.

판결문은 저작권법 제7조에 따라 저작권 보호를 받지 않습니다. 데이터에는 법원,
사건번호 같은 출처 정보를 그대로 남겨 뒀습니다.

### 샘플 직접 만들기

[`scripts/build_sample_db.py`](scripts/build_sample_db.py)는 기존 호환 코퍼스에서
샘플을 추출하고 검색 인덱스를 재생성합니다. 스키마 레퍼런스이기도 합니다. 모든 표를
원본의 정의대로 만들고, 도구가 읽는 표가 원본에 없으면 멈춥니다. 호스티드 코퍼스를
다운로드하는 도구는 아닙니다.

```bash
.venv/bin/python scripts/build_sample_db.py --source /path/to/corpus.db \
    --dest my_sample.db --cases 5000 --statutes all
```

## 논문

검색 방식과 도구 설계가 실제로 통하는지는 변호사시험 문제로 검증했습니다.

> **Agentic RAG for Legal Question Answering in Civil Law: Evidence From the Korean Bar Examination**
> Eul Young Lim and Jihun Park
> *IEEE Access*, vol. 14, pp. 124441–124458, 2026.
> [doi:10.1109/ACCESS.2026.3722717](https://doi.org/10.1109/ACCESS.2026.3722717) — 오픈 액세스

벤치마크 코드와 문항, 모델별 결과는
[`legal_mcp`](https://github.com/LimEulYoung/legal_mcp)에 정리해 뒀습니다. 연구에
쓰신다면 논문을 인용해 주세요([`CITATION.cff`](CITATION.cff)).

## 이런 것도 있습니다

- **로풀 Agent API** — 질문 하나 넣으면 근거가 달린 답이 돌아옵니다.
  [crow-tit.com](https://crow-tit.com)
- **로풀 (Lawful)** — 누구나 무료로 쓰는 법률AI입니다. 챗, 검색, 노무 계산기, 법률
  문서 작성. [lawful.crow-tit.com](https://lawful.crow-tit.com)

## 알아 두실 점

공개된 법률 자료를 찾아 주는 검색 도구이지 법률 자문이 아닙니다. 돌려드리는 건
원자료와 통계고, 그게 특정 사건에서 어떤 의미인지 따지는 일은 변호사 몫입니다.

개발은 비공개 저장소에서 하고 여기에는 한 번에 묶어서 반영합니다. 이슈는 언제든 남겨
주세요. 다만 PR은 버튼으로 머지하지 않고 손으로 반영하는 경우가 많습니다.

보안 취약점은 [SECURITY.md](SECURITY.md)의 비공개 제보 경로로 알려 주세요.
코드는 [MIT 라이선스](LICENSE)입니다.
