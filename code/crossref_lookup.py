import json, sys, urllib.parse, urllib.request
qs = [
 "Collaborative filtering models: an experimental and detailed comparative study",
 "Surprise: A Python library for recommender systems",
 "The MovieLens Datasets: History and Context",
  "Factorization meets the neighborhood: a multifaceted collaborative filtering model",
 "Matrix factorization techniques for recommender systems",
 "A scalable collaborative filtering framework based on co-clustering",
 "Neural Collaborative Filtering",
 "DeepFM: A Factorization-Machine based Neural Network for CTR Prediction",
 "LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation",
 "Large-scale parallel collaborative filtering for the Netflix prize",
 "MLlib: Machine learning in Apache Spark",
 "Cumulated gain-based evaluation of IR techniques",
 "OrdRec: an ordinal model for predicting personalized item rating distributions",
 "The generalization of Student's problem when several different population variances are involved",
 "Factor in the neighbors: Scalable and accurate collaborative filtering",
 "Are we really making much progress? A worrying analysis of recent neural recommendation approaches",
 "Item-based collaborative filtering recommendation algorithms Sarwar Karypis Konstan Riedl WWW 2001",
]
import time
for q in qs:
    time.sleep(4)
    url = "https://api.crossref.org/works?rows=2&query.bibliographic=" + urllib.parse.quote(q)
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "replication-report (mailto:research@example.org)"}), timeout=40))
    except Exception as e:
        time.sleep(15)
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "replication-report (mailto:research@example.org)"}), timeout=40))
        except Exception as e2:
            print("FAIL", q, e2); continue
    for it in d["message"]["items"][:1]:
        au = "; ".join(f"{a.get('given','')} {a.get('family','')}" for a in it.get("author", [])[:8])
        yr = (it.get("issued", {}).get("date-parts", [[None]])[0][0])
        print(f"Q: {q}\n  T: {it.get('title',[''])[0]}\n  A: {au}\n  V: {it.get('container-title',[''])[0] if it.get('container-title') else ''} | vol {it.get('volume','')} | no {it.get('issue','')} | pp {it.get('page','')} | {yr} | {it.get('publisher','')}\n  DOI: {it.get('DOI')}\n")
