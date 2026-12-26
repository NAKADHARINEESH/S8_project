"""Multilingual demonstration sample library (non-sports, illustrative content).

All items are explicitly labeled as illustrative demonstration examples — they are
NOT presented as verified real-world news — and are ready to pass directly into
the real Transformer + Fact Verification pipeline.
"""

from typing import Dict, List

DEMO_LIBRARY: List[Dict[str, str]] = [
    # --- Health Misinformation & Legitimate Health ---
    {
        "title": "Miracle Cure Forward (Health)",
        "topic": "Health Misinformation",
        "language": "English",
        "sample_type": "Illustrative Misleading",
        "text": (
            "SHOCKING!!! Doctors are hiding a secret miracle cure! Drinking hot salt water "
            "with turmeric cures diabetes 100% overnight without medicine. "
            "SHARE BEFORE DELETED and forward immediately to every family group!!!"
        ),
    },
    {
        "title": "Public Vaccination Notice (Health)",
        "topic": "Public Announcement",
        "language": "English",
        "sample_type": "Illustrative Legitimate",
        "text": (
            "According to an official statement issued by the Ministry of Health, "
            "routine seasonal immunization drives will be conducted across district primary "
            "health centers next week. Citizens are advised to carry their health card."
        ),
    },
    # --- Political Misinformation ---
    {
        "title": "Viral Policy Rumor (Politics)",
        "topic": "Political Misinformation",
        "language": "English",
        "sample_type": "Illustrative Misleading",
        "text": (
            "BREAKING ALERT!! The government secretly passed a new law overnight to cancel "
            "voting rights for anyone who misses one local tax payment! Mainstream media "
            "won't tell you this — spread the word before it is banned!!!"
        ),
    },
    # --- Financial Misinformation & Online Investment Scams ---
    {
        "title": "Guaranteed Crypto Scam (Finance)",
        "topic": "Online Investment Scam",
        "language": "English",
        "sample_type": "Illustrative Misleading",
        "text": (
            "UNBELIEVABLE secret formula! Invest ₹5,000 today in our AI trading group and "
            "get a GUARANTEED ₹50,000 profit in 48 hours! Limited time offer — act now "
            "and click our private link to join before spots close!!!"
        ),
    },
    {
        "title": "Digital Banking Advisory (Finance)",
        "topic": "Financial Misinformation",
        "language": "English",
        "sample_type": "Illustrative Legitimate",
        "text": (
            "According to a public consumer awareness circular released by the central bank, "
            "customers should never share one-time passwords (OTPs), PINs, or remote access "
            "codes with callers claiming to update bank KYC details."
        ),
    },
    # --- Viral Social Media & WhatsApp Forwards ---
    {
        "title": "Midnight Recharge Hoax (WhatsApp)",
        "topic": "WhatsApp Forward",
        "language": "English",
        "sample_type": "Illustrative Misleading",
        "text": (
            "Urgent alert! Forward this message to 10 contacts right now to activate free "
            "unlimited 5G mobile recharge for one full year. Offer expires tonight — must share "
            "with everyone immediately!"
        ),
    },
    {
        "title": "Tamilnadu Colleges Tomorrow (Live Check)",
        "topic": "Public Announcement",
        "language": "English",
        "sample_type": "Illustrative Ambiguous",
        "text": (
            "Tomorrow all colleges in Tamil Nadu will be closed due to an unconfirmed message "
            "circulating on social media."
        ),
    },
    # --- General News (Verifiable Historical / General) ---
    {
        "title": "Apollo 11 Moon Landing (General)",
        "topic": "General News",
        "language": "English",
        "sample_type": "Illustrative Factual",
        "text": (
            "Neil Armstrong was the first person to walk on the Moon during the Apollo 11 "
            "space mission in 1969."
        ),
    },
    # --- Tamil Examples ---
    {
        "title": "அதிர்ச்சி மருத்துவ செய்தி (Health)",
        "topic": "Health Misinformation",
        "language": "Tamil",
        "sample_type": "Illustrative Misleading",
        "text": (
            "அதிர்ச்சி தகவல்! தினமும் சூடான எலுமிச்சை நீர் குடித்தால் ஒரே வாரத்தில் "
            "சர்க்கரை நோய் முழுமையாக குணமாகும் என மருத்துவர்கள் மறைக்கும் அற்புத மருந்து! "
            "உடனே பகிரவும், அனைவருக்கும் அனுப்பவும்!"
        ),
    },
    {
        "title": "பொது சுகாதார அறிவிப்பு (Public Notice)",
        "topic": "Public Announcement",
        "language": "Tamil",
        "sample_type": "Illustrative Legitimate",
        "text": (
            "சுகாதார அமைச்சகத்தின் அதிகாரப்பூர்வ அறிவிப்பின்படி, அடுத்த வாரம் அரசு "
            "ஆரம்ப சுகாதார நிலையங்களில் இலவச தடுப்பூசி முகாம் நடைபெற உள்ளது."
        ),
    },
    {
        "title": "பணம் இரட்டிப்பு மோசடி (Scam)",
        "topic": "Online Investment Scam",
        "language": "Tamil",
        "sample_type": "Illustrative Misleading",
        "text": (
            "நம்ப முடியாத வாய்ப்பு! இன்று ₹2,000 முதலீடு செய்தால் 24 மணி நேரத்தில் "
            "₹20,000 உறுதியாக கிடைக்கும். உடனே பகிரவும்!"
        ),
    },
    # --- Hindi Examples ---
    {
        "title": "चमत्कारी इलाज अफवाह (Health)",
        "topic": "Health Misinformation",
        "language": "Hindi",
        "sample_type": "Illustrative Misleading",
        "text": (
            "तुरंत शेयर करें! चमत्कारी इलाज से एक दिन में हर बीमारी खत्म हो जाएगी, "
            "यह वीडियो डिलीट होने से पहले सभी को भेजें।"
        ),
    },
    {
        "title": "आधिकारिक टीकाकरण सूचना (Public Notice)",
        "topic": "Public Announcement",
        "language": "Hindi",
        "sample_type": "Illustrative Legitimate",
        "text": (
            "स्वास्थ्य मंत्रालय के आधिकारिक बयान के अनुसार अगले महीने देश के प्रमुख सरकारी "
            "अस्पतालों में नया टीकाकरण अभियान शुरू किया जाएगा।"
        ),
    },
    {
        "title": "मुफ्त रिचार्ज फॉरवर्ड (WhatsApp)",
        "topic": "WhatsApp Forward",
        "language": "Hindi",
        "sample_type": "Illustrative Misleading",
        "text": (
            "चौंक जाएंगे! इस संदेश को 10 लोगों को तुरंत शेयर करें और पूरे साल का मुफ्त "
            "इंटरनेट रिचार्ज पाएं, डिलीट होने से पहले सभी को भेजें।"
        ),
    },
    # --- Spanish Example ---
    {
        "title": "Alerta de Cura Milagrosa (Health)",
        "topic": "Viral Social Media",
        "language": "Spanish",
        "sample_type": "Illustrative Misleading",
        "text": (
            "IMPACTANTE!!! Cura milagrosa que los médicos ocultan!! Comparte antes de que lo "
            "borren con todos tus amigos urgente!!!"
        ),
    },
]

DEMO_TOPICS = ["All"] + sorted({item["topic"] for item in DEMO_LIBRARY})
DEMO_LANGUAGES = ["All"] + sorted({item["language"] for item in DEMO_LIBRARY})
