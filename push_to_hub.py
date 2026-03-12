#!/usr/bin/env python3
"""
HuggingFace Hub'a veri seti yükleme scripti.

Kullanım:
    python push_to_hub.py --repo your-username/turkish-reasoning-dataset
    python push_to_hub.py --repo your-username/turkish-reasoning-dataset --private
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DATASET_CARD = """---
license: cc0-1.0
language:
- tr
tags:
- reasoning
- chain-of-thought
- turkish
- synthetic
- instruction-tuning
size_categories:
- n<1K
task_categories:
- text-generation
- question-answering
pretty_name: Türkçe Reasoning Dataset
---

# Türkçe Reasoning Dataset

Türkçe akıl yürütme (reasoning) ve Chain-of-Thought (CoT) veri seti.
Google Gemini 2.0 Flash modeli kullanılarak sentetik olarak üretilmiştir.

## İçerik

| Alt Domain | Açıklama |
|---|---|
| `matematik` | Matematiksel problem çözme (kombinatorik, cebir, geometri) |
| `mantık` | Mantıksal çıkarım ve dedüktif akıl yürütme |
| `eleştirel-düşünme` | Analitik düşünme ve argüman değerlendirme |
| `bulmaca` | Yaratıcı bulmaca ve muhakeme soruları |

## Veri Şeması

```json
{
  "id": "string (md5, 8 karakter)",
  "domain": "reasoning",
  "subdomain": "matematik | mantık | eleştirel-düşünme | bulmaca",
  "type": "instruction",
  "instruction": "Türkçe soru metni",
  "response": "Nihai cevap",
  "reasoning_chain": "Adım adım çözüm zinciri (CoT)",
  "question_type": "matematiksel | mantıksal | analitik | senaryo",
  "difficulty": "temel | orta | ileri",
  "quality_score": 1.0,
  "generated_by": "gemini-2.0-flash",
  "created_at": "ISO 8601",
  "verified": false
}
```

## Kullanım

```python
from datasets import load_dataset

ds = load_dataset("YOUR_USERNAME/turkish-reasoning-dataset")
print(ds["train"][0])
```

## Üretim Detayları

- **Model**: Google Gemini 2.0 Flash
- **Yöntem**: Self-Instruct / Sentetik üretim
- **Kalite filtresi**: Uzunluk, dil kalitesi, embedding tabanlı deduplication
- **Zorluk dağılımı**: Temel / Orta / İleri

## Uyarı

Bu veri seti sentetik olarak üretilmiştir. Tüm örnekler `verified: false`
olarak işaretlenmiştir. Kritik kullanımlarda insan doğrulaması önerilir.

## Lisans

[CC0 1.0 Universal (Public Domain)](https://creativecommons.org/publicdomain/zero/1.0/)
"""


def load_jsonl(path: Path) -> list:
    records = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[UYARI] Satır {i} atlandı (JSON hatası): {e}")
    return records


def push(repo_id: str, hf_token: str, jsonl_path: Path, private: bool) -> None:
    try:
        from datasets import Dataset
        from huggingface_hub import HfApi
    except ImportError:
        print("[HATA] 'datasets' ve 'huggingface_hub' yüklü değil.")
        print("Çalıştırın: pip install datasets huggingface_hub")
        sys.exit(1)

    print(f"\nVeri yükleniyor: {jsonl_path}")
    records = load_jsonl(jsonl_path)
    if not records:
        print("[HATA] JSONL dosyası boş veya okunamadı.")
        sys.exit(1)

    print(f"Toplam {len(records)} örnek bulundu.")

    dataset = Dataset.from_list(records)
    print(f"Dataset oluşturuldu: {dataset}")

    print(f"\nHuggingFace Hub'a yükleniyor: {repo_id}")
    dataset.push_to_hub(
        repo_id=repo_id,
        token=hf_token,
        private=private,
        commit_message=f"Add {len(records)} Turkish reasoning samples",
    )

    # Dataset kartını yükle
    api = HfApi(token=hf_token)
    card_content = DATASET_CARD.replace("YOUR_USERNAME/turkish-reasoning-dataset", repo_id)
    api.upload_file(
        path_or_fileobj=card_content.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Add dataset card",
    )

    visibility = "private" if private else "public"
    print(f"\n✓ Yükleme tamamlandı!")
    print(f"  Repo   : https://huggingface.co/datasets/{repo_id}")
    print(f"  Örnek  : {len(records)}")
    print(f"  Durum  : {visibility}")


def main() -> None:
    parser = argparse.ArgumentParser(description="HuggingFace Hub'a veri seti yükle")
    parser.add_argument(
        "--repo",
        type=str,
        required=True,
        help="HuggingFace repo adı (örn: kullaniciadi/turkish-reasoning-dataset)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/output/reasoning_dataset.jsonl",
        help="JSONL dosyasının yolu",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Repo'yu private yap",
    )
    args = parser.parse_args()

    # .env'den HF_TOKEN oku
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    import os
    hf_token = os.getenv("HF_TOKEN", "")
    if not hf_token or hf_token == "your_huggingface_token_here":
        print("\n[HATA] HF_TOKEN bulunamadı!")
        print("1. https://huggingface.co/settings/tokens adresinden token alın")
        print("2. .env dosyasına ekleyin: HF_TOKEN=hf_...")
        sys.exit(1)

    jsonl_path = Path(args.data)
    if not jsonl_path.exists():
        print(f"[HATA] Dosya bulunamadı: {jsonl_path}")
        sys.exit(1)

    push(
        repo_id=args.repo,
        hf_token=hf_token,
        jsonl_path=jsonl_path,
        private=args.private,
    )


if __name__ == "__main__":
    main()
