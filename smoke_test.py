
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

BASE_URL = "http://127.0.0.1:8000"

queries = [
    ("English", "NPCI payment system", "doc_en_1"),
    ("Telugu", "NPCI చెల్లింపు వ్యవస్థ", "doc_te_1"),
    ("Kannada", "NPCI ಪಾವತಿ ವ್ಯವಸ್ಥೆ", "doc_kn_1"),
    ("Hindi", "NPCI भुगतान प्रणाली", "doc_hi_1"),
]


def get_json(path):
    with urlopen(BASE_URL + path, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def post_json(path, payload):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    request = Request(
        BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )

    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    print("\nINDIC HYBRID RAG - LIVE API CHECK\n")

    try:
        root = get_json("/")
        print("ROOT:", root)

        health = get_json("/health")
        print("\nHEALTH:", health)

        for language, query, expected_doc in queries:
            result = post_json(
                "/query",
                {"query": query, "top_k": 2},
            )

            citations = result.get("citations", [])
            retrieved_docs = [
                citation.get("doc_id") for citation in citations
            ]

            passed = expected_doc in retrieved_docs

            print(f"\n{language}: {'PASS' if passed else 'CHECK'}")
            print("Query:", query)
            print("Retrieved documents:", retrieved_docs)
            print("Expected document:", expected_doc)

        evaluation = post_json("/evaluate", {})
        print("\nEVALUATION:", json.dumps(
            evaluation, ensure_ascii=False, indent=2
        ))

    except HTTPError as error:
        print("HTTP ERROR:", error.code)
        print(error.read().decode("utf-8", errors="replace"))

    except URLError as error:
        print("CONNECTION ERROR:", error)
        print("Check whether the FastAPI server is running.")


if __name__ == "__main__":
    main()
