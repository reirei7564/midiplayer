# 출처와 라이선스

## 코드
midiplayer의 코드는 [MIT](LICENSE)입니다.

## 학습된 모델 (`midiplayer/models/*.npz`)
모델은 **ASAP** 데이터셋으로 학습했습니다. 데이터셋이 비상업적 용도만 허용하므로, 이 저장소의 모델 파일도
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)으로 배포합니다. **상업적으로 쓸 수 없습니다.**

- **ASAP: a dataset of aligned scores and performances for piano transcription**
  (F. Foscarin, A. McLeod, P. Rigaux, F. Jacquemard, M. Sakai, ISMIR 2020)
  https://github.com/fosfrancesco/asap-dataset

데이터셋 자체는 이 저장소에 들어 있지 않습니다.

## 라이브러리
- PySide6 / Qt: LGPL-3.0
- NumPy: BSD-3-Clause
- mido: MIT
- PyInstaller (빌드용): GPL-2.0, 만든 실행 파일에는 적용되지 않는 예외 포함
