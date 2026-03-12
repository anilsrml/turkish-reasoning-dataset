# PRD: Türkçe Domain-Specific Sentetik Veri Üretim Pipeline'ı

**Versiyon:** 0.1 — Pilot  
**Tarih:** Mart 2026  
**Durum:** Draft  

---

## 1. Genel Bakış

### 1.1 Problem

Türkçe NLP ekosisteminde yüksek kaliteli, domain-spesifik eğitim verisi ciddi biçimde yetersizdir. Mevcut açık kaynak Türkçe veri setleri genel amaçlı ve düşük kalitelidir; hukuk, tıp ve finans gibi uzmanlık alanlarında ise neredeyse hiç yapılandırılmış veri bulunmamaktadır. Bu durum, küçük ve orta ölçekli ekiplerin bu alanlarda rekabetçi Türkçe model geliştirmesini fiilen engellemektedir.

### 1.2 Çözüm

Foundation dil modellerinin (DeepSeek V3.2) Türkçe bilgisini sistematik biçimde damıtarak domain-spesifik sentetik veri üretmek. Bu yaklaşım, Stanford Alpaca'nın Self-Instruct yönteminden ilham alır; ancak Türkiye'ye özgü yasal, tıbbi ve finansal bağlamlara uyarlanmıştır.

### 1.3 Hedef

Pilot fazda **2.000 adet** yüksek kaliteli Türkçe Reasoning (akıl yürütme) instruction-response çifti üretmek; kalite pipeline'ını doğrulamak ve ölçeklenebilir altyapıyı kurmak.

---

## 2. Hedef Kitle ve Kullanım Senaryoları

### 2.1 Birincil Kullanıcılar

- **Türkçe LLM geliştiricileri:** Kumru, BerkeModel gibi Türkçe modelleri fine-tune etmek isteyen araştırmacılar ve geliştiriciler.
- **Domain AI girişimleri:** Hukuk teknolojisi, sağlık AI, fintech alanında chatbot/asistan geliştiren ekipler.
- **Akademisyenler:** Türkçe NLP benchmarkları oluşturmak isteyen araştırma grupları.

### 2.2 Kullanım Senaryoları

| Senaryo | Açıklama |
|---|---|
| Fine-tuning | Türkçe base model'i domain'e özgü instruction-following için fine-tune etmek |
| Benchmark oluşturma | Türkçe hukuk/tıp/finans modellerini değerlendirmek için test seti |
| RAG değerlendirme | Retrieval sistemlerinin Türkçe domain sorularına doğruluğunu ölçmek |
| Veri artırma | Küçük mevcut veri setlerini sentetik örneklerle zenginleştirmek |

---

## 3. Kapsam

### 3.1 Pilot Faz Kapsamı (v0.1)

**Dahil:**
- 1 ana domain: Reasoning (Akıl Yürütme)
- 2 veri formatı: Instruction-Response
- Otomatik kalite filtreleme pipeline'ı
- JSONL + HuggingFace Datasets formatında çıktı
- Temel deduplication ve dil kalite kontrolleri

**Dahil Değil:**
- İnsan doğrulaması (v0.2'ye bırakıldı)
- Preference data / RLHF verisi
- Çok turlu konuşma (multi-turn dialogue)
- Gerçek kaynak doküman bazlı üretim (RAG-augmented generation)
- Otomatik model eğitimi entegrasyonu

### 3.2 Domain Detayları

**Reasoning / Akıl Yürütme (2.000 örnek)**
- Alt alanlar: Matematiksel Akıl Yürütme, Mantıksal Çıkarım, Eleştirel Düşünme, Bulmaca & Muhakeme
- Bağlam: Adım adım problem çözme, çok aşamalı muhakeme zincirleri, chain-of-thought (CoT) formatı
- Zorluk seviyeleri: Temel (lise düzeyi), Orta (üniversite düzeyi), İleri (olimpiyat/rekabetçi düzey)
- Örnek türleri:
  - Matematiksel problem çözme (aritmetik, cebir, geometri, kombinatorik)
  - Mantık bulmacaları ve çıkarım soruları
  - Dil temelli muhakeme (analoji, sıralama, kategorizasyon)
  - Senaryo bazlı karar verme ve sebep-sonuç analizi

---

## 4. Teknik Mimari

### 4.1 Sistem Bileşenleri

```
┌─────────────────────────────────────────────────────┐
│                  Pipeline Orchestrator               │
│              (Python / asyncio tabanlı)              │
└──────────────┬──────────────────────┬───────────────┘
               │                      │
    ┌──────────▼──────────┐  ┌────────▼────────────┐
    │   Prompt Engine     │  │   Quality Pipeline  │
    │  - Template mgmt    │  │  - Format validator │
    │  - Domain sampler   │  │  - Language check   │
    │  - Difficulty rotator│  │  - Deduplication   │
    └──────────┬──────────┘  └────────┬────────────┘
               │                      │
    ┌──────────▼──────────┐  ┌────────▼────────────┐
    │   Teacher LLM API   │  │   Storage Layer     │
    │   DeepSeek V3.2     │  │   JSONL → HF Hub    │
    │   (Primary)         │  │                     │
    │   Gemini Flash      │  │                     │
    │   (Quality scoring) │  │                     │
    └─────────────────────┘  └─────────────────────┘
```

### 4.2 Teknoloji Yığını

| Katman | Teknoloji | Gerekçe |
|---|---|---|
| Dil | Python 3.11+ | Ekosistem olgunluğu |
| LLM API | DeepSeek V3.2 (primary) | Maliyet-kalite optimumu |
| API Soyutlama | OpenRouter | Tek API key, model çeşitliliği |
| Deduplication | `sentence-transformers` | Türkçe embedding desteği |
| Embedding Modeli | `emrecan/bert-base-turkish-cased-mean-nli-stsb-tr` | Türkçe'ye özel |
| Depolama | JSONL + HuggingFace Datasets | Standart format |
| Konfigürasyon | YAML + Pydantic | Type-safe config |
| Loglama | structlog | JSON structured logging |

### 4.3 Veri Şeması

```json
{
  "id": "string (md5, 8 char)",
  "domain": "reasoning",
  "subdomain": "matematik | mantık | eleştirel-düşünme | bulmaca",
  "type": "instruction | qa",
  "instruction": "string (type=instruction için)",
  "response": "string (type=instruction için)",
  "question": "string (type=qa için)",
  "answer": "string (type=qa için)",
  "question_type": "matematiksel | mantıksal | analitik | senaryo",
  "reasoning_chain": "string (adım adım çözüm zinciri, CoT formatı)",
  "difficulty": "string",
  "quality_score": "float 0-1",
  "generated_by": "string (model adı)",
  "created_at": "ISO 8601",
  "verified": "boolean (default: false)"
}
```

### 4.4 Kalite Kriterleri

Bir örnek aşağıdaki kriterlerin **tamamını** geçmesi durumunda dahil edilir:

| Kriter | Eşik |
|---|---|
| Minimum instruction uzunluğu | ≥ 20 karakter |
| Minimum response uzunluğu | ≥ 50 karakter, ≥ 10 kelime |
| İngilizce kelime yoğunluğu | ≤ %5 |
| Anlamsal benzerlik (dedup) | cosine < 0.92 |
| JSON format geçerliliği | %100 zorunlu |

---

## 5. Ürün Gereksinimleri

### 5.1 Fonksiyonel Gereksinimler

| ID | Gereksinim | Öncelik |
|---|---|---|
| F-01 | Sistem, domain ve alt domain bazında prompt şablonları oluşturabilmeli | Yüksek |
| F-02 | Her API çağrısında batch olarak 10 örnek üretilmeli | Yüksek |
| F-03 | Üretim JSONL formatında gerçek zamanlı diske yazılmalı (veri kaybı önleme) | Yüksek |
| F-04 | Deduplication embedding tabanlı olmalı, kural tabanlı hash ile değil | Yüksek |
| F-05 | Pipeline herhangi bir noktadan kaldığı yerden devam edebilmeli (checkpoint) | Orta |
| F-06 | Her domain için ayrı istatistik raporu üretilmeli | Orta |
| F-07 | Üretilen veri HuggingFace Hub'a otomatik push edilebilmeli | Düşük |

### 5.2 Fonksiyonel Olmayan Gereksinimler

| ID | Gereksinim | Hedef |
|---|---|---|
| NF-01 | Maliyet verimliliği | 10K örnek için ≤ $15 |
| NF-02 | Üretim hızı | Saatte ≥ 500 örnek |
| NF-03 | Kalite geçiş oranı | Üretilen örneklerin ≥ %80'i filtreyi geçmeli |
| NF-04 | Tekrar oranı | Nihai veri setinde ≤ %2 anlamsal duplicate |
| NF-05 | Hata toleransı | API hatasında otomatik retry (3x, exponential backoff) |
| NF-06 | Gözlemlenebilirlik | Her batch için token kullanımı ve maliyet loglanmalı |

---

## 6. Riskler ve Azaltma Stratejileri

| Risk | Olasılık | Etki | Azaltma |
|---|---|---|---|
| **ToS ihlali:** OpenAI/Anthropic çıktılarını model eğitiminde kullanma yasağı | Yüksek | Yüksek | Primary model olarak DeepSeek kullan (daha permissive lisans) |
| **Factual hallucination:** Model yanlış hukuki/tıbbi bilgi üretir | Orta | Yüksek | Domain uzmanı spot-check; yanlış bilgi riski içeren örnekleri `verified=false` işaretle |
| **Düşük Türkçe kalitesi:** Model kod-switching veya bozuk Türkçe üretir | Orta | Orta | Dil kalite filtresi; Türkçe'de güçlü model seçimi |
| **API maliyet aşımı:** Beklenenden fazla token tüketimi | Düşük | Orta | Hard limit: $10 budget cap; token kullanımını her batch'te izle |
| **Düşük çeşitlilik:** Örnekler birbirine çok benzer | Orta | Orta | Temperature=0.8; topic sampling; embedding tabanlı dedup |
| **Rate limiting:** API kota aşımı | Düşük | Düşük | Exponential backoff; OpenRouter üzerinden çoklu model fallback |

---

## 7. Başarı Metrikleri

### 7.1 Pilot Faz KPI'ları

| Metrik | Hedef |
|---|---|
| Toplam üretilen örnek | ≥ 2.000 |
| Kalite filtresi geçiş oranı | ≥ %80 |
| Alt domain dağılımı dengesi | Her alt domain ±%5 |
| Anlamsal duplicate oranı | ≤ %2 |
| Toplam maliyet | ≤ $15 |
| Pipeline çalışma süresi | ≤ 6 saat |

### 7.2 Downstream Doğrulama (v0.2)

Pilot verisiyle fine-tune edilen modelin:
- Türkçe domain benchmark'ta base model'e göre ≥ %15 performans artışı sağlaması
- Domain uzmanı değerlendirmesinde örneklerin ≥ %75'inin "kullanılabilir" olarak işaretlenmesi

---



*Bu PRD yaşayan bir belgedir. Her faz sonunda güncellenmelidir.*
