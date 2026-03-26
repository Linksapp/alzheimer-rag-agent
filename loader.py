from Bio import Entrez
import json
from data import email

Entrez.email = email

def pubmed_article_handler(article: dict) -> dict:
    data = {
        'pmid': str(article['PMID']),
        'title': str(article['Article']['ArticleTitle']),
        'year': str(article['Article']['Journal']['JournalIssue']['PubDate'].get('Year', 'N/A'))
    }
    try:
        data['abstract'] = str(article['Article']['Abstract']['AbstractText'][0])
    except (KeyError, IndexError):
        data['abstract'] = 'Abstract is not available'

    try:
        data['mesh_terms'] = [
            str(kw['DescriptorName']) 
            for kw in article['MeshHeadingList']
        ]
    except (KeyError, IndexError):
        data['mesh_terms'] = []

    return data

def pubmed_book_article_handler(article: dict) -> dict:
    data = {
        'pmid': str(article['BookDocument']['PMID']),
        'title': str(article['BookDocument']['ArticleTitle']),
        'year': str(article['PubmedBookData']['History'][0].get('Year', 'N/A'))
    }
    try:
        data['abstract'] = str(article['BookDocument']['Abstract']['AbstractText'][0])
    except (KeyError, IndexError):
        data['abstract'] = 'Abstract is not available'

    return data

def fetch_articles(max_results: int) -> dict:
    handle = Entrez.esearch(
        db='pubmed',
        term='(Alzheimer[Title/Abstract] OR Alzheimer disease[MeSH Terms]) AND (target*[Title/Abstract] OR therapeutic[Title/Abstract] OR drug[Title/Abstract])',
        retmax=max_results, 
        sort='relevance'
    )
    search_results = Entrez.read(handle)
    pmids = search_results['IdList']
    print(f'Найдено {len(pmids)} статей')

    articles_data = []

    for i, pmid in enumerate(pmids, 1):
        print(f'Загрузка статьи {i}/{len(pmids)} (PMID: {pmid})...')

        try:
            handle = Entrez.efetch(
                db='pubmed',
                id=pmid
            )
            article_data = Entrez.read(handle)

            if len(article_data['PubmedArticle']) != 0:
                article = article_data['PubmedArticle'][0]['MedlineCitation']
                article = pubmed_article_handler(article)
                
                
            else:
                article = article_data['PubmedBookArticle'][0]
                article = pubmed_book_article_handler(article)
            
            article['id'] = i
            articles_data.append(article)
            
        except Exception as e:
            print(f'Ошибка при загрузке статьи {pmid}: {e}')
            continue
    
    return articles_data

if __name__ == '__main__':
    articles = fetch_articles(100)
    with open('alzheimer_articles.json', 'w', encoding='utf-8') as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)
