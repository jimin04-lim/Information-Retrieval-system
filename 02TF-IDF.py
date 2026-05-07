import sys
import nltk
import pandas as pd
import re
import math
from collections import defaultdict
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# 소문자 변환, 문장 부호 제거, 토큰화, 불용어 제거, 표제어 추출
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'[.,\-;:\'"]', ' ', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    lemmas = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and t.isalnum()]
    return lemmas

# Pandas를 사용하여 XML을 파싱하고 질문과 답변을 하나의 문서로 병합
def load_and_merge_data(xml_file):
    df = pd.read_xml(xml_file)
    
    # 1. 질문(PostTypeId=1)과 답변(PostTypeId=2) 분리
    questions = df[df['PostTypeId'] == 1].copy()
    answers = df[df['PostTypeId'] == 2].copy()
    
    # 2. 답변들을 ParentId 기준으로 묶어서 'Body' 텍스트 병합
    answers_grouped = answers.groupby('ParentId')['Body'].apply(
        lambda x: ' '.join(x.dropna().astype(str))
    ).reset_index()
    answers_grouped.rename(columns={'Body': 'AnswersBody'}, inplace=True)
    
    # 3. 질문에 병합된 답변을 Left Join (질문 Id = 답변 ParentId)
    merged = pd.merge(questions, answers_grouped, left_on='Id', right_on='ParentId', how='left')
    
    # 4. 결측치(NaN)를 빈 문자열로 안전하게 처리
    merged['Title'] = merged['Title'].fillna('')
    merged['Body'] = merged['Body'].fillna('')
    merged['AnswersBody'] = merged['AnswersBody'].fillna('')
    
    docs = {}
    for _, row in merged.iterrows():
        doc_id = int(row['Id'])
        # 5. 요구사항 충족: 하나의 질문 posting에 대한 제목, 본문, 모든 답변을 합침
        content = f"{row['Title']} {row['Body']} {row['AnswersBody']}"
        docs[doc_id] = preprocess_text(content)
        
    return docs

# Inverted Index를 생성
def build_inverted_index(docs):
    inverted_index = defaultdict(lambda: defaultdict(int))
    for doc_id, tokens in docs.items():
        for token in tokens:
            inverted_index[token][doc_id] += 1
    return inverted_index

# TF-IDF 스코어링 기반 검색을 수행
def search_tfidf(query, inverted_index, total_docs):
    query_tokens = preprocess_text(query)
    
    scores = defaultdict(float)
    # 출력을 위해 문서별 누적 TF와 누적 IDF를 추적할 딕셔너리 추가
    tf_sums = defaultdict(int)
    idf_sums = defaultdict(float)
    
    for token in query_tokens:
        if token in inverted_index:
            df = len(inverted_index[token])
            idf = math.log2(total_docs / df) # 밑이 2인 로그 사용
            
            for doc_id, tf in inverted_index[token].items():
                if tf > 0:
                    w_td = 1 + math.log(tf) # 밑이 e인 자연로그 사용
                    scores[doc_id] += w_td * idf
                    
                    # 해당 문서의 총 TF 및 IDF 누적
                    tf_sums[doc_id] += tf
                    idf_sums[doc_id] += idf
                    
    ranked_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    # 상위 5개 문서에 대해 doc_id, score 외에 tf_sum, idf_sum도 함께 묶어서 반환
    top_5 = []
    for doc_id, score in ranked_docs[:5]:
        top_5.append((doc_id, score, tf_sums[doc_id], idf_sums[doc_id]))
        
    return top_5

if __name__ == "__main__":
    # 1. 커맨드 라인으로 쿼리 입력받기 
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("검색할 쿼리 입력: ")

    print("데이터 수집중...")
    docs = load_and_merge_data('Posts.xml')
    inverted_index = build_inverted_index(docs)
    total_docs = len(docs) 
    
    query_tokens = preprocess_text(query)
    
    # 2. 쿼리 Term들의 Inverted Index (TF-IDF) 출력
    print("\n" + "="*50)
    print(f"[Query Terms Inverted Index]")
    unique_tokens = set(query_tokens)
    if not unique_tokens:
        print("Error: 유효한 검색어 없음")
    else:
        for token in unique_tokens:
            if token in inverted_index:
                posting_list = dict(inverted_index[token])
                print(f" - '{token}': {posting_list}")
            else:
                print(f" - '{token}': 역색인 사전에 존재하지 않습니다.")
    print("="*50)

    # 3. 문서 랭킹 순서 및 점수 출력
    print(f"\n[Ranking Result-5 (TF-IDF)]: '{query}'")
    results = search_tfidf(query, inverted_index, total_docs) 
    
    if not results:
        print("일치하는 문서가 없습니다.")
    else:
        for rank, (doc_id, score, tf, idf) in enumerate(results, 1):
            print(f"rank: {rank}, doc: {doc_id}, tf: {tf}, idf: {idf:.4f}, score: {score:.4f}")
            
        print("\n[Ranking Doc Contents]")
        for rank, (doc_id, score, tf, idf) in enumerate(results, 1):
            tokenized_words = docs[doc_id]
            truncated_content = " ".join(tokenized_words[:20])
            if len(tokenized_words) > 20:
                truncated_content += " ..."
            print(f"Rank {rank}, DocID {doc_id}'s contents: \n{truncated_content}")