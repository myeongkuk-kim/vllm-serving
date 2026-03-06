import base64
import sys
from pathlib import Path
from openai import OpenAI

BASE_URL = "http://localhost:8000/v1"
MODEL = "glm-ocr"

client = OpenAI(api_key="dummy", base_url=BASE_URL)


def health_check():
    models = client.models.list()
    names = [m.id for m in models.data]
    print(f"[health] available models: {names}")
    assert MODEL in names, f"'{MODEL}' not found"
    print("[health] OK")


def ocr_test(image_path: str):
    data = Path(image_path).read_bytes()
    b64 = base64.b64encode(data).decode()
    ext = Path(image_path).suffix.lstrip(".")
    mime = f"image/{ext}" if ext != "jpg" else "image/jpeg"

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    },
                    {"type": "text", "text": "이 이미지에서 텍스트를 추출해줘."},
                ],
            }
        ],
        max_tokens=1024,
    )

    result = response.choices[0].message.content
    print(f"[ocr] result:\n{result}")
    return result


if __name__ == "__main__":
    health_check()

    if len(sys.argv) > 1:
        ocr_test(sys.argv[1])
    else:
        print("[ocr] 이미지 경로를 인자로 전달하면 OCR 테스트를 실행합니다.")
        print("  예: python test.py sample.png")
