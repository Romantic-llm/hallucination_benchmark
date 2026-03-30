import requests
import json

# ============================================================
# 请在此处填入你的 OpenRouter API Key
# 也可以设置环境变量 OPENROUTER_API_KEY
# ============================================================
import os
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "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")  # <-- 替换这里

response = requests.post(
    url="https://openrouter.ai/api/v1/chat/completions",
    headers={
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    },
    data=json.dumps({
        "model": "minimax/minimax-m2.5:free",  # gpt-5.2 暂不存在，改用 gpt-4o
        "messages": [
            {
                "role": "user",
                "content": "What is the meaning of life?"
            }
        ]
    })
)

print("Status Code:", response.status_code)
print("Response JSON:")
try:
    result = response.json()
    print(json.dumps(result, indent=2, ensure_ascii=False))

    # 提取并打印模型回复内容
    if "choices" in result:
        content = result["choices"][0]["message"]["content"]
        print("\n=== 模型回复 ===")
        print(content)
    elif "error" in result:
        print("\n=== API 错误 ===")
        print(result["error"])
except Exception as e:
    print("解析响应时出错:", e)
    print("原始响应:", response.text)
