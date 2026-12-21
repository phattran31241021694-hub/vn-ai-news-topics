import numpy as np
import pandas as pd

from src import timeline
from src.timeline import build_timeline, quarter_of, summarize_quarter

CFG = {"timeline": {"n_top_topics": 1, "n_docs_per_topic": 1},
       "labeling": {"gemini_model": "x", "gemini_sleep_seconds": 0}}
NAMES = {0: "ChatGPT", 1: "Robot"}
# tiny_df: 3 bài 2023-02 (Q1, chatgpt) rồi 3 bài 2023-08 (Q3, robot). Điểm thành viên giả:
M = np.array([[0.9, 0.1], [0.6, 0.4], [0.95, 0.05],    # Q1: chủ đề 0 lớn nhất, bài điểm cao nhất là bài 2
              [0.2, 0.8], [0.1, 0.9], [0.3, 0.7]])     # Q3: chủ đề 1 lớn nhất, bài điểm cao nhất là bài 4


def test_quarter_of():
    assert quarter_of(pd.Series(["2023-02", "2023-08", "2026-12"])).tolist() == ["2023Q1", "2023Q3", "2026Q4"]


def test_each_quarter_picks_top_topic_and_best_article(tiny_df):
    table, hl = build_timeline(tiny_df, M, NAMES, CFG, use_gemini=False)
    assert table["quarter"].tolist() == ["2023Q1", "2023Q3"]
    assert [h["topics"][0][0] for h in hl] == [0, 1]
    assert [h["articles"] for h in hl] == [[(0, 2)], [(1, 4)]]
    assert table["representative_articles"].tolist() == [tiny_df.title[2], tiny_df.title[4]]
    assert table["summary"].tolist() == ["", ""]


def test_summary_prompt_contains_title_and_sapo(monkeypatch):
    calls = []
    monkeypatch.setattr(timeline, "call_gemini", lambda prompt, cfg, json_mode: calls.append(prompt) or " Tóm tắt. ")
    out = summarize_quarter("2023Q1", [("Tiêu đề", "Sapo")], CFG)
    assert out == "Tóm tắt." and "- Tiêu đề: Sapo" in calls[0] and "2023Q1" in calls[0]
