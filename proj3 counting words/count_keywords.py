"""가사에서 감정 키워드(활용형 포함)를 세어 노래 × 키워드 행렬을 만드는 코드.
사용법: python count_keywords.py lyrics.csv   (lyrics.csv에 id, lyrics 열이 있어야 함)

세는 방식
- 가사를 띄어쓰기 단위(어절)로 나눈다. 문장부호는 지운다.
- 각 어절이 키워드 형태로 '시작'하면 센다. 여러 형태가 맞으면 가장 긴 형태 하나만 센다.
  예) '슬퍼서요' → '슬퍼서' (O), '슬퍼'로는 세지 않음
- '열 받아'처럼 띄어 쓴 형태는 어절 두 개를 이어서 비교한다.
- 한 글자 형태(춤, 꿈, 화 …)는 어절이 정확히 같을 때만 센다. ('화장', '꿈틀'이 잡히지 않게)
"""
import re
import sys
from collections import Counter
import pandas as pd

KW_FILE = 'emotion_keywords_18_v3.csv'

def load_forms(path=KW_FILE):
    kw = pd.read_csv(path)
    forms = set(kw['match_key'].astype(str))
    return kw, forms

def tokenize(text):
    text = re.sub(r"[^\w\s가-힣]", " ", str(text))
    return text.split()

def count_forms(text, forms, maxlen):
    words = tokenize(text)
    c = Counter()
    i = 0
    while i < len(words):
        hit, used = None, 1
        # 띄어 쓴 형태 먼저 (어절 2개)
        if i + 1 < len(words):
            two = words[i] + ' ' + words[i + 1]
            for L in range(min(len(two), maxlen), 0, -1):
                p = two[:L]
                if ' ' in p and p in forms and len(p) > len(words[i]):
                    hit, used = p, 2
                    break
        if hit is None:
            w = words[i]
            for L in range(min(len(w), maxlen), 0, -1):
                p = w[:L]
                if p in forms and (L > 1 or w == p):
                    hit = p
                    break
        if hit:
            c[hit] += 1
        i += used
    return c, len(words)

if __name__ == '__main__':
    kw, forms = load_forms()
    maxlen = max(len(f) for f in forms)
    songs = pd.read_csv(sys.argv[1])
    rows = []
    for _, s in songs.iterrows():
        c, n = count_forms(s['lyrics'], forms, maxlen)
        rows.append({'id': s['id'], 'n_words': n, **c})
    X = pd.DataFrame(rows).fillna(0).set_index('id')
    X.to_csv('song_x_keyword.csv')
    dfreq = (X.drop(columns='n_words') > 0).sum().sort_values(ascending=False)
    dfreq.to_csv('keyword_doc_freq.csv', header=['n_songs'])
    print(X.shape, '저장: song_x_keyword.csv, keyword_doc_freq.csv')
