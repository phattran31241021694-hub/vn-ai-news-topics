import pandas as pd

from src.labeling import write_topics_markdown


def test_markdown_shows_title_and_original_sapo(tmp_path):
    df = pd.DataFrame([{"topic": 0, "name": "A", "description": "d", "n_docs": 10, "share": 0.1,
                        "top_words": "w", "entities": "E", "representative_titles": "t1 || t2",
                        "representative_sapos": "s1 || s2"}])
    write_topics_markdown(df, tmp_path / "t.md")
    s = (tmp_path / "t.md").read_text(encoding="utf-8")
    assert s.count("\n## ") == 1 and "- **t1**\n  s1" in s and "- **t2**\n  s2" in s
