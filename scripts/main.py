import os
import json
import base64
from pathlib import Path
from openai import OpenAI

# ==================================================
# CONFIG
# ==================================================

API_KEY = os.getenv("QWEN_API_KEY", "")
BASE_URL = os.getenv("QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")

IMAGE_PATH = r"path/to/demo_image.jpg"

# Vision models ordered by preference
VISION_MODELS = [
    "qwen3-vl-plus",
    "qwen3-vl-flash",
    "qwen-vl-plus",
    "qwen-vl-max",
    "qwen3-vl-235b-a22b-instruct"
]

# ==================================================
# CLIENT
# ==================================================

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL
)

# ==================================================
# LOAD IMAGE
# ==================================================

image_path = Path(IMAGE_PATH)

if not image_path.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

with open(image_path, "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode("utf-8")

# ==================================================
# PROMPT
# ==================================================

PROMPT = """
Analyze this image and return ONLY VALID JSON.

Required schema:

{
    "media_info": {},
    "person_detection": {},
    "content_analysis": {},
    "scene_understanding": {},
    "activity_analysis": {},
    "influencer_analysis": {},
    "ai_summary": "",
    "confidence_overview": {}
}

Requirements:

- Detect humans
- Detect faces
- Estimate age
- Estimate gender
- Estimate emotions
- Detect products
- Detect logos
- Detect brands
- Detect OCR text
- Detect social media indicators
- Detect environment
- Detect activities
- Detect influencer marketing signals
- Generate confidence scores
- Generate detailed tags
- Return JSON ONLY
- No markdown
- No explanations
"""

# ==================================================
# CALL MODEL
# ==================================================

def try_model(model_name):
    print(f"\nTrying model: {model_name}")

    response = client.chat.completions.create(
        model=model_name,
        temperature=0.2,
        max_tokens=4000,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": PROMPT
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_b64}"
                        }
                    }
                ]
            }
        ]
    )

    return response.choices[0].message.content


# ==================================================
# FALLBACK LOOP
# ==================================================

result = None
working_model = None

for model in VISION_MODELS:

    try:

        result = try_model(model)
        working_model = model

        print(f"\nSUCCESS USING: {model}")
        break

    except Exception as e:

        print(f"\nFAILED: {model}")
        print(type(e).__name__)
        print(str(e))


# ==================================================
# NO MODEL WORKED
# ==================================================

if result is None:

    print("\nNo vision model succeeded.")
    exit()


# ==================================================
# SAVE RAW RESPONSE
# ==================================================

with open(
    "raw_response.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(result)

print("\nRaw response saved.")


# ==================================================
# PARSE JSON
# ==================================================

try:

    parsed = json.loads(result)

    with open(
        "output.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            parsed,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nJSON saved.")
    print(f"Model used: {working_model}")

except Exception as e:

    print("\nResponse is not valid JSON.")
    print(e)

    print("\nRaw response:")
    print(result[:2000])
