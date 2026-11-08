"""Run sample texts through the real LLM and print entities. Usage: python -m scripts.try_examples"""
from app.logging_config import setup_logging
from app.pipeline import annotate
from app.profile_loader import load_profile

setup_logging()  # level from NER_LOG_LEVEL, e.g. NER_LOG_LEVEL=DEBUG python -m scripts.try_examples

EXAMPLES = [
    ("pii_general", "Sarah Johnson, a 34-year-old single software engineer at Google, was admitted on 12 March 2024 with type 2 diabetes and started metformin 500 mg."),
    ("pii_general", "The hotel has a single room available. Mr. Adams is married and was born on 14/05/1988. Call +1 (415) 555-2671 or mail adams@example.com."),
    ("pii_general", "المريض أحمد محمود، ٤٥ سنة، متزوج، يعمل مهندساً في وزارة الصحة، ويعاني من ضغط الدم. رقم هاتفه 01001234567."),
    ("pii_general", "SSN 123-45-6789, passport X12345678, card CVV 123. Lives at 221B Baker Street, London."),
    ("pii_identifiers", "IMEI 490154203237518. VAT number 300012345600003. Card 4111 1111 1111 1111."),
    ("pii_identifiers", "الهوية الوطنية 1012345678، الآيبان SA0380000000608010167519، جوال 0501234567، الرمز البريدي 12271."),
    ("pii_identifiers", "Egyptian ID 29001011234567, passport A12345678, IBAN EG380019000500000000263180002, phone +20 100 123 4567."),
    ("pii_identifiers", "IBAN GB82 WEST 1234 5698 7654 32, UK phone +44 7700 900123, US SSN 123-45-6789, email a.b@mail.com."),
]

import time

from app.config import get_settings

print(f"model: {get_settings().llm_model}")
timings = []
for i, (prof, text) in enumerate(EXAMPLES, 1):
    t0 = time.perf_counter()
    ann = annotate(text, load_profile(prof))
    dt = time.perf_counter() - t0
    timings.append(dt)
    print(f"\n#{i} [{prof}] {dt:.2f}s  {text}")
    for e in ann.entities:
        print(f"   {ann.label_names.get(e.label, e.label):34} {e.text!r}")
    if not ann.entities:
        print("   (none)")

print("\nLatency summary (seconds)")
for i, dt in enumerate(timings, 1):
    print(f"  #{i}: {dt:.2f}")
print(f"  min {min(timings):.2f} | mean {sum(timings)/len(timings):.2f} | max {max(timings):.2f} | total {sum(timings):.2f}")
