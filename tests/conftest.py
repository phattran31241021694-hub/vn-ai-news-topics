import pandas as pd
import pytest


@pytest.fixture
def tiny_df() -> pd.DataFrame:
    """6 bài giả: 3 bài 2023-02 nói về chatgpt, 3 bài 2023-08 nói về robot; mọi bài đều có ai_tạo_sinh."""
    rows = []
    for i in range(3):
        rows.append({"title": f"ChatGPT gây sốt {i}", "sapo": "OpenAI ra mắt", "text": "ChatGPT chatbot OpenAI",
                     "text_clean": "chatgpt chatgpt chatbot ai_tạo_sinh openai", "month": "2023-02", "source": "genk"})
    for i in range(3):
        rows.append({"title": f"Robot hình người {i}", "sapo": "Robot nhà máy", "text": "Robot công nghiệp",
                     "text_clean": "robot robot nhà_máy ai_tạo_sinh công_nghiệp", "month": "2023-08", "source": "vtv"})
    return pd.DataFrame(rows)
