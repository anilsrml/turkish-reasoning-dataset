#!/usr/bin/env python3
"""
Türkçe Reasoning Dataset Pipeline — Giriş Noktası

Kullanım:
    python main.py                          # Varsayılan ayarlarla çalıştır
    python main.py --target 500             # 500 örnek üret
    python main.py --resume                 # Kaldığı yerden devam et
    python main.py --push-to-hub            # Üretim sonrası HF Hub'a yükle
    python main.py --config config/config.yaml --target 100
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Türkçe Reasoning Veri Seti Üretim Pipeline'ı",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="YAML konfigürasyon dosyasının yolu (varsayılan: config/config.yaml)",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=None,
        help="Üretilecek hedef örnek sayısı (config'deki değeri geçersiz kılar)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Varsa checkpoint'ten kaldığı yerden devam et",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        dest="push_to_hub",
        help="Üretim tamamlandığında HuggingFace Hub'a yükle",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="API çağrısı yapmadan konfigürasyonu doğrula ve çık",
    )
    return parser.parse_args()


def validate_env(env: "EnvSettings") -> None:
    if not env.openrouter_api_key:
        print(
            "\n[HATA] OPENROUTER_API_KEY bulunamadı!\n"
            "Lütfen .env dosyası oluşturun veya ortam değişkenini ayarlayın.\n"
            "Örnek: cp .env.example .env  →  .env içine API anahtarınızı girin.\n",
            file=sys.stderr,
        )
        sys.exit(1)


def main() -> None:
    args = parse_args()

    # Config ve env yükle
    try:
        from src.config import load_config, load_env
    except ImportError as exc:
        print(f"[HATA] Modül yüklenemedi: {exc}", file=sys.stderr)
        print("Lütfen önce bağımlılıkları yükleyin: pip install -r requirements.txt", file=sys.stderr)
        sys.exit(1)

    config = load_config(args.config)
    env = load_env()

    validate_env(env)

    if args.dry_run:
        print("\n--- DRY RUN MODU ---")
        print(f"Config     : {args.config}")
        print(f"Model      : {config.model.primary}")
        print(f"Hedef      : {args.target or config.pipeline.target_samples}")
        print(f"Batch size : {config.pipeline.batch_size}")
        print(f"Paralel    : {config.pipeline.max_concurrent_requests}")
        print(f"Maliyet cap: ${config.cost.hard_cap_usd}")
        print(f"Alt domain : {[s.name for s in config.subdomains]}")
        print(f"API Key    : {'*' * 8}{env.openrouter_api_key[-4:]}")
        print("Konfigürasyon geçerli. Çıkılıyor (--dry-run).")
        return

    from src.pipeline import Pipeline

    pipeline = Pipeline(
        config=config,
        env=env,
        resume=args.resume,
        push_to_hub=args.push_to_hub,
        target_override=args.target,
    )

    try:
        asyncio.run(pipeline.run())
    except KeyboardInterrupt:
        print("\n[DURDURULDU] Kullanıcı tarafından iptal edildi. Checkpoint kaydedildi.")
        sys.exit(0)


if __name__ == "__main__":
    main()
