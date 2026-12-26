
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

BASE_URL = "http://127.0.0.1:8000"

queries = [
    ("English", "UPI instant payments and NPCI", "doc_en_1"),
    ("Telugu", "UPI తక్షణ చెల్లింపులు", "doc_te_1"),
    ("Kannada", "UPI ತ್ವರಿತ ಪಾವತಿಗಳು", "doc_kn_1"),
    ("Hindi", "UPI त्वरित भुगतान", "doc_hi_1"),
]


def get_json(path):
    with urlopen(BASE_URL + path, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def post_json(path, payload):
    data = json.dumps(
        payload, ensure_ascii=False
    ).encode("utf-8")

    request = Request(
        BASE_URL + path,
        data=data,
        headers={
            "Content-Type": "application/json; charset=utf-8"
        },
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

        passed = 0

        for language, query, expected_doc in queries:
            result = post_json(
                "/query",
                {"query": query, "top_k": 2},
            )

            citations = result.get("citations", [])
            retrieved_docs = [
                citation.get("doc_id")
                for citation in citations
            ]

            success = expected_doc in retrieved_docs

            if success:
                passed += 1

            print(f"\n{language}: {'PASS' if success else 'FAIL'}")
            print("Retrieved:", retrieved_docs)
            print("Expected:", expected_doc)

        # Evaluation endpoint uses GET, not POST.
        evaluation = get_json("/evaluate")

        print("\nEVALUATION:")
        print(json.dumps(
            evaluation,
            ensure_ascii=False,
            indent=2,
        ))

        print("\nFINAL RESULT")
        print(f"Language retrieval: {passed}/4 passed")
        print("Evaluation endpoint: PASS")

    except HTTPError as error:
        print("HTTP ERROR:", error.code)
        print(error.read().decode("utf-8", errors="replace"))

    except URLError as error:
        print("CONNECTION ERROR:", error)
        print("Check whether FastAPI is running.")

    except Exception as error:
        print("UNEXPECTED ERROR:", repr(error))


if __name__ == "__main__":
    main()
