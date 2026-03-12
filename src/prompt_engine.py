from __future__ import annotations

import random
from typing import List

from src.config import AppConfig, DifficultyConfig, SubdomainConfig

SYSTEM_PROMPT = """Sen Türkçe akıl yürütme (reasoning) veri seti oluşturan bir uzman yapay zeka asistanısın.
Görevin, verilen domain ve zorluk seviyesine uygun, yüksek kaliteli Türkçe akıl yürütme soruları ve
adım adım çözümleri (Chain-of-Thought) üretmektir.

KURALLAR:
1. Tüm içerik Türkçe olmalıdır. İngilizce kelime kullanımı %5'i geçmemelidir.
2. Her örnek özgün ve birbirinden farklı olmalıdır.
3. reasoning_chain alanında adım adım düşünce zinciri mutlaka yer almalıdır.
4. response alanı, reasoning_chain'i özetleyen nihai ve net bir cevap içermelidir.
5. Zorluk seviyesine uygun sorular üretmelisin.
6. Yanıtını SADECE geçerli bir JSON array olarak ver, başka hiçbir açıklama ekleme.
"""

SUBDOMAIN_INSTRUCTIONS = {
    "matematik": {
        "description": "matematiksel problem çözme",
        "topics": [
            "aritmetik ve sayı teorisi",
            "cebir ve denklemler",
            "geometri ve uzay",
            "kombinatorik ve olasılık",
            "diziler ve seriler",
            "yüzdeler ve oranlar",
        ],
        "style": "Matematiksel işlemleri adım adım göster, her adımı açıkla.",
    },
    "mantık": {
        "description": "mantıksal çıkarım ve dedüktif akıl yürütme",
        "topics": [
            "önermeler ve çıkarımlar",
            "kategorik akıl yürütme (Venn diyagramı tipi)",
            "koşullu ifadeler ve çelişkiler",
            "örüntü tanıma ve diziler",
            "kelime problemleri ve ipucu çözümü",
            "doğru-yanlış bulmacaları",
        ],
        "style": "Mantıksal adımları net biçimde sırala, her çıkarımı gerekçelendir.",
    },
    "eleştirel-düşünme": {
        "description": "eleştirel düşünme ve analitik akıl yürütme",
        "topics": [
            "argüman analizi ve değerlendirme",
            "neden-sonuç ilişkisi",
            "analoji ve karşılaştırma",
            "varsayım tespiti",
            "önyargı ve mantık hataları",
            "senaryo bazlı karar verme",
        ],
        "style": "Farklı açılardan değerlendir, güçlü ve zayıf yönleri belirt.",
    },
}

DIFFICULTY_INSTRUCTIONS = {
    "temel": {
        "description": "lise düzeyi",
        "note": "Soruyu bir lise öğrencisinin çözebileceği zorlukta tut. Temel kavramları kullan.",
    },
    "orta": {
        "description": "üniversite düzeyi",
        "note": "Soruyu üniversite düzeyinde zorlu yap. Birden fazla kavramı bir arada kullan.",
    },
    "ileri": {
        "description": "olimpiyat/rekabetçi düzey",
        "note": "Soruyu olimpiyat veya rekabetçi sınav düzeyinde zorlu yap. Yaratıcı çözüm yolları gerektirsin.",
    },
}

BATCH_SCHEMA = """
Her örnek şu JSON formatında olmalıdır:
{
  "instruction": "Türkçe soru veya görev metni (en az 30 karakter)",
  "reasoning_chain": "Adım 1: ...\\nAdım 2: ...\\nAdım 3: ... (en az 3 adım, her adım yeni satırda)",
  "response": "Nihai özet cevap (en az 50 karakter, en az 10 kelime)",
  "question_type": "matematiksel | mantıksal | analitik | senaryo",
  "difficulty": "temel | orta | ileri"
}
"""


def build_batch_prompt(
    subdomain: SubdomainConfig,
    difficulty: DifficultyConfig,
    batch_size: int,
    seed_offset: int = 0,
) -> tuple[str, str]:
    """Verilen subdomain ve zorluk için sistem ve kullanıcı prompt'u döndürür."""
    sd_info = SUBDOMAIN_INSTRUCTIONS.get(subdomain.name, {})
    diff_info = DIFFICULTY_INSTRUCTIONS.get(difficulty.name, {})

    topics = sd_info.get("topics", [])
    selected_topics = random.sample(topics, min(3, len(topics)))

    user_prompt = f"""Alan: {subdomain.label} ({sd_info.get('description', '')})
Zorluk: {difficulty.label} ({diff_info.get('description', '')})

Talimat: {diff_info.get('note', '')}
Stil: {sd_info.get('style', '')}

Bu oturumda odaklanılacak konular: {', '.join(selected_topics)}

Lütfen yukarıdaki alanda, belirtilen zorluk seviyesinde, BİRBİRİNDEN TAMAMEN FARKLI {batch_size} adet
Türkçe akıl yürütme sorusu ve çözümü üret.

Her soru için şu JSON formatını kullan:
{BATCH_SCHEMA}

Tam olarak {batch_size} öğe içeren bir JSON array döndür. Başka hiçbir metin ekleme.
Çeşitlilik için farklı bağlamlar, karakterler ve senaryolar kullan. Varyasyon numarası: {seed_offset}
"""
    return SYSTEM_PROMPT, user_prompt


def sample_subdomain_and_difficulty(
    config: AppConfig,
    rng: random.Random | None = None,
) -> tuple[SubdomainConfig, DifficultyConfig]:
    """Ağırlıklı örnekleme ile bir subdomain ve zorluk seviyesi seçer."""
    r = rng or random
    subdomains = config.subdomains
    difficulties = config.difficulty_levels

    sd_weights = [s.weight for s in subdomains]
    diff_weights = [d.weight for d in difficulties]

    selected_sd = r.choices(subdomains, weights=sd_weights, k=1)[0]
    selected_diff = r.choices(difficulties, weights=diff_weights, k=1)[0]

    return selected_sd, selected_diff


def get_all_combinations(config: AppConfig) -> List[tuple[SubdomainConfig, DifficultyConfig]]:
    """Tüm subdomain × zorluk kombinasyonlarını döndürür."""
    combos = []
    for sd in config.subdomains:
        for diff in config.difficulty_levels:
            combos.append((sd, diff))
    return combos
