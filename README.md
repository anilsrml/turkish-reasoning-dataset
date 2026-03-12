# Türkçe Reasoning Dataset Pipeline

Türkçe akıl yürütme (reasoning) ve Chain-of-Thought (CoT) veri seti üretim pipeline'ı.  
Google Gemini 2.0 Flash (ücretsiz) kullanılarak **2.000 adet** sentetik Türkçe örnek üretir.

## Özellikler

- **4 alt domain:** Matematik, Mantık, Eleştirel Düşünme, Bulmaca
- **3 zorluk seviyesi:** Temel / Orta / İleri (olimpiyat düzeyi)
- **Chain-of-Thought (CoT):** Her örnek adım adım `reasoning_chain` içerir
- **Kalite filtresi:** Uzunluk, dil kalitesi (%5 İngilizce sınırı), embedding tabanlı deduplication
- **Checkpoint:** Kaldığı yerden devam (--resume)
- **HuggingFace Hub push** desteği

## Kurulum

```bash
pip install -r requirements.txt
cp .env.example .env
# .env içine GOOGLE_API_KEY veya OPENROUTER_API_KEY girin
```

## Kullanım

```bash
# Konfigürasyonu doğrula (API çağrısı yapmaz)
python main.py --dry-run

# 2000 örnek üret
python main.py

# Belirli sayıda üret
python main.py --target 500

# Kaldığı yerden devam et
python main.py --resume

# Üretim sonrası HuggingFace'e yükle
python main.py --push-to-hub

# Sadece HuggingFace'e yükle
python push_to_hub.py --repo kullaniciadi/turkish-reasoning-dataset
```

## Proje Yapısı

```
├── config/config.yaml      # Pipeline parametreleri
├── src/
│   ├── config.py           # Pydantic config modeli
│   ├── prompt_engine.py    # Prompt şablonları & batch builder
│   ├── llm_client.py       # API istemcisi (retry, maliyet takibi)
│   ├── quality_pipeline.py # Kalite filtresi & deduplication
│   ├── storage.py          # JSONL yazma, checkpoint, HF push
│   └── pipeline.py         # asyncio orchestrator
├── main.py                 # CLI giriş noktası
└── push_to_hub.py          # HuggingFace yükleme scripti
```

## Veri Şeması

```json
{
  "id": "string (md5, 8 karakter)",
  "domain": "reasoning",
  "subdomain": "matematik | mantık | eleştirel-düşünme | bulmaca",
  "instruction": "Türkçe soru",
  "reasoning_chain": "Adım 1: ...\nAdım 2: ...",
  "response": "Nihai cevap",
  "difficulty": "temel | orta | ileri",
  "generated_by": "gemini-2.0-flash",
  "verified": false
}
```

## Desteklenen API'ler

| API | Model | Maliyet |
|---|---|---|
| Google AI Studio | `gemini-2.0-flash` | Ücretsiz (rate limit var) |
| OpenRouter | `deepseek/deepseek-chat` | ~$0.50 / 1K örnek |

## Lisans

Kod: [MIT](LICENSE)  
Üretilen veri: [CC0 1.0 (Public Domain)](https://creativecommons.org/publicdomain/zero/1.0/)
