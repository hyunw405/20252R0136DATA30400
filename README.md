# Optimizing Hierarchical Multi-Label Text Classification with GNN and Ranking Loss

이 프로젝트는 Amazon 제품 리뷰 텍스트를 기반으로 계층적 다중 라벨(Hierarchical Multi-Label)을 예측하는 딥러닝 모델의 학습 및 추론 코드를 포함하고 있습니다.

Graph Neural Networks(GNN)와 Pairwise Ranking Loss를 결합하여 데이터 불균형과 노이즈 문제를 해결하였으며, `Alibaba-NLP/gte-large-en-v1.5` 임베딩 모델을 사용하여 SOTA 성능을 달성했습니다.

## 📂 디렉토리 구조 (Directory Structure)
코드를 실행하기 위해 아래와 같은 파일 구조가 필요합니다.

```text
.
├── 2020170851_final_33.py      # [Main Code] 학습 및 추론 메인 코드 (제출 파일)
├── taxonomy_keywords.json      # [Resource] TeleClass를 통해 확장된 키워드 캐시 파일 (제공됨)
├── Amazon_products/            # [Data] 데이터셋 폴더
│   ├── train_corpus.txt
│   ├── test_corpus.txt
│   ├── classes.txt
│   ├── class_hierarchy.txt
│   └── class_related_keywords.txt
└── README.md
'''

## ⚠️ [중요] 재현성 및 캐시 데이터 안내 (Important Notice)

본 코드는 `taxonomy_keywords.json`을 제외한 임베딩 캐시(.npy)와 추가 LLM 라벨링 결과를 포함하고 있지 않으며, 실행 시 자동으로 재생성합니다.

* **제공 파일 (`taxonomy_keywords.json`):**
  GPT-4o를 이용해 생성한 분류 체계 확장(Taxonomy Enrichment) 결과는 **동봉된 파일**을 그대로 로드하여 사용합니다. (시간 절약 및 일관성 유지)

* **자동 재생성 (Embeddings & Fallback Labeling):**
  임베딩 캐시 파일과 Zero-label 데이터에 대한 LLM 라벨링 결과는 파일 용량 및 환경 호환성 문제로 인해 포함하지 않았습니다.
  **최초 실행 시** 자동으로 `OpenAI API`를 호출하고 임베딩을 추출하는 과정이 진행됩니다.

* **재현성 보장:**
  코드 내에 **OpenAI API Key가 포함**되어 있으며, Random Seed가 `42`로 고정되어 있고 API 호출 시 `temperature=0.0`을 사용하므로 **언제 실행하더라도 동일한 결과가 재현됨을 보장합니다.**

> **Note:** 최초 실행 시 임베딩 추출 및 API 호출로 인해 실행 시간이 다소 소요될 수 있습니다. (캐시 생성 후에는 빠르게 실행됩니다.)

## 🚀 실행 방법 (How to Run)

### 1. 환경 설정 및 라이브러리 설치
Python 3.8+ 환경에서 아래의 필수 라이브러리가 설치되어 있어야 합니다.

```bash
pip install torch transformers numpy scipy openai tqdm

