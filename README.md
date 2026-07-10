# concrete-ml-modules

콘크리트 압축강도 예측 모델(RandomForest / GradientBoosting 튜닝)을 학습하고,
Gradio 앱으로 CSV 업로드 → 예측 결과를 확인할 수 있는 프로젝트입니다.

- `concrete_regression_rf_gb_tuning_only.ipynb` : 데이터 전처리 + 모델 튜닝 노트북
- `train_model.py` : 노트북 로직을 재현해 `models/best_concrete_rf_gb_model.pkl` 을 생성
- `ml_predict.py` : 파생변수 생성 및 예측 로직 모듈
- `main.py` : Gradio 앱 (CSV 업로드 → 예측 결과 표시)

# 요구 사항

- Python **3.12** (버전 고정, `.python-version` 참고)
- [uv](https://docs.astral.sh/uv/) 패키지 매니저

# 1. VS Code 설치

## 1-1) macOS

- 공식 사이트에서 다운로드해 설치: https://code.visualstudio.com/
- 또는 Homebrew 사용:

설치 후에 터미널을 종료하고 다시 연다.(현재 터미널에는 path가 적용이 안될 수 있음)
```bash
brew install --cask visual-studio-code
```

- 작업 폴더 만들과 폴더 위치 변경하기
```
mkdir concrete_ml_app
cd concrete_ml_app
```
- 터미널에서 `code` 명령으로 열려면: VS Code 실행 → `Cmd+Shift+P` → `Shell Command: Install 'code' command in PATH` 선택

## 1-1) Windows

- 공식 사이트에서 설치 프로그램(User Installer) 다운로드 후 실행: https://code.visualstudio.com/
- 또는 winget 사용 (PowerShell):

```powershell
winget install -e --id Microsoft.VisualStudioCode
```

- 설치 마법사에서 **"Add to PATH"**, **"Add 'Open with Code' action"** 옵션을 체크하면 편리합니다.

## 1-2) 추천 확장 (macOS / Windows 공통)

VS Code 실행 후 확장(Extensions) 탭에서 아래 항목을 설치합니다.

- **Python** (`ms-python.python`) : 파이썬 실행/디버깅, `.venv` 인터프리터 인식
- **Jupyter** (`ms-toolsai.jupyter`) : `concrete_regression_rf_gb_tuning_only.ipynb` 노트북 실행

VS Code에서 프로젝트 폴더를 연 뒤 `Ctrl+Shift+P`(macOS: `Cmd+Shift+P`) → `Python: Select Interpreter` 에서 `.venv` 안의 Python 3.12 인터프리터를 선택하세요.

# 2. 가상환경 설치 (uv)

## 2-1 macOS에서 할 경우

### 1) uv 설치 (이미 설치되어 있다면 생략)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
### 2) Python 3.12 설치 및 버전 고정
이 작업을 할 때는 현재 작업 폴더(concrete_ml_app)로 이동을 했는지 꼭 확인한다.
현재 작업 폴더가 `concrete_ml_app`가 아니라면 
```
cd concrete_ml_app
```
파이썬 3.12를 설치하고, 해당 버전으로 고정한다.
```bash
uv python install 3.12
uv python pin 3.12
```

### 3) 가상환경 초기화
```bash
uv init
```

### 4) 가상환경 생성 및 의존성 설치 (scikit-learn, pandas, numpy, gradio, matplotlib)
```bash
uv add scikit-learn pandas numpy gradio matplotlib
```

### 5) 가상환경 활성화 (선택 사항, uv run 사용 시 불필요)
```bash
source .venv/bin/activate
```

## 2-1 Windows (PowerShell)에서 할 경우


### 1) uv 설치 (이미 설치되어 있다면 생략)
```powershell
irm https://astral.sh/uv/install.ps1 | iex
```

### 2) Python 3.12 설치 및 버전 고정
```powershell
uv python install 3.12
uv python pin 3.12
```

### 3) uv 초기화
```powershell
uv add
```

### 4) 가상환경 생성 및 의존성 설치 
```powershell
uv add scikit-learn pandas numpy gradio matplotlib
```

### 5) 가상환경 활성화 (선택 사항, uv run 사용 시 불필요)
```powershell
.venv\Scripts\Activate.ps1
```

`uv sync`는 `pyproject.toml` / `uv.lock`에 정의된 `scikit-learn`, `pandas`, `numpy`, `gradio`, `matplotlib` 등 모든 의존성을 `.venv`에 설치합니다.

# 3. Jupyter 노트북에 가상환경 연결(mac, windows 동일함)

`concrete_regression_rf_gb_tuning_only.ipynb` 노트북을 실행하려면 `.venv` 가상환경을 Jupyter 커널로 연결해야 합니다. (macOS / Windows 공통)

1. `ipykernel`을 가상환경에 추가합니다.

```bash
uv add --dev ipykernel
```

2. VS Code에서 `.ipynb` 파일을 열고 우측 상단 **"커널 선택(Select Kernel)"** 클릭 → `Python Environments` → `.venv (Python 3.12)` 를 선택합니다.
   - 목록에 안 보이면 `Ctrl+Shift+P`(macOS: `Cmd+Shift+P`) → `Python: Select Interpreter` 로 먼저 `.venv` 인터프리터를 선택한 뒤 다시 시도하세요.

3. (선택) 터미널에서 커널을 수동으로 등록하려면:

```bash
uv run python -m ipykernel install --user --name=.venv
```

# 4. 모델 학습

`models/` 폴더에 학습된 모델(`best_concrete_rf_gb_model.pkl`)이 없다면 먼저 학습을 실행합니다.

- 쥬피터 노트북을 열어서 가상환경을 선택하고,
  <img width="2198" height="292" alt="image" src="https://github.com/user-attachments/assets/db72934c-b6f3-4320-a84f-7a2e82343199" />
- run all을 실행한다.
  <img width="2210" height="312" alt="image" src="https://github.com/user-attachments/assets/5d45c113-a060-4932-8135-98a703f9c20a" />

- [참고] 아래 코드가 학습된 모델을 저장하는 코드이다. 아래 파일에 포함되어 있음   
  - concrete_regression_rf_gb_tuning_only.ipynb
  
```python
# models/ 폴더가 없으면 생성
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

# 최종 선택된 모델(파이프라인 전체)을 pickle 파일로 저장
# -> ml_predict.py의 load_model()이 이 파일을 그대로 불러와 예측에 사용한다.
model_path = model_dir / "best_concrete_rf_gb_model.pkl"
joblib.dump(best_model, model_path)

print("모델 저장 완료:", model_path)
```

# 5. Gradio 앱 실행

```bash
uv run python main.py
```

- 실행 후 브라우저에서 `http://127.0.0.1:7860` 에 접속해
- CSV 파일(`cement`, `blast_furnace_slag`, `fly_ash`, `water`, `superplasticizer`, `coarse_aggregate`, `fine_aggregate`, `age` 컬럼 포함,
- 예: `data/concrete_generalization_raw_10.csv`)을 업로드하면 예측된 압축강도가 표로 출력됩니다.
