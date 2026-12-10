# LUMI 판별·감광 실험

rockrovks의 이미지·영상 판별과 밝기 보정 실험입니다.
규칙 기반 알고리즘과 정지 이미지 CNN 학습을 함께 다룹니다.

| 작업 | 코드 |
|---|---|
| 정지 이미지 규칙 판별 | [노트북](ImageDiscriminator/algorithm/) |
| 정지 이미지 CNN | [학습 코드와 결과](ImageDiscriminator/static_cnn/) |
| 영상 판별 | [VideoDiscriminator](VideoDiscriminator/) |
| 전체 화면 감광 | [Fullscreen](Fullscreen/) |
| 영역별 감광 | [Partial/B2](Partial/B2/) |

## 시작하기

실험 환경은 Windows, Python 3.12, PyTorch CUDA 12.8입니다.
GPU에 맞는 PyTorch 구성을 확인한 뒤 저장소 루트에서 설치합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe VideoDiscriminator/runvd_v1.py --help
```

이미지 실험은 노트북의 입력 경로를 자신의 파일로 바꾸고 위에서부터 실행합니다.
영상 실험의 인자는 각 실행 파일의 `--help`를 확인하세요.

출력 판정과 점수는 구현된 알고리즘의 실험 결과입니다.
실제 시청자의 안전성이나 발작 확률을 확정하는 값으로 사용하지 않습니다.

[전체 화면 보정 설명](Fullscreen/README2.md) · [팀 공용 플레이어](https://github.com/lumi-vision/lumi)
