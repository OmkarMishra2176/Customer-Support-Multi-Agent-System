
from app.services.memory import (
    embedding,
    index,
    seed_policies,
    search_policies,
    upsert_fact,
    search_memories,
)


def test_embeddings():
    print("\n1. Testing OpenRouter embeddings...")

    vector = embedding("Customer wants to update their email address.")

    print("SUCCESS: Embeddings generated")
    print("Vector dimensions:", len(vector))


def test_pinecone():
    print("\n2. Testing Pinecone connection...")

    idx = index()

    print("SUCCESS: Pinecone connected")
    print("Index:", idx)


def test_policy_retrieval():
    print("\n3. Testing policy indexing and retrieval...")

    docs = [
        {
            "id": "test-policy-1",
            "title": "Refund Policy",
            "body": "Customers can request a refund within 30 days of purchase.",
        },
        {
            "id": "test-policy-2",
            "title": "Shipping Policy",
            "body": "Standard shipping takes 5 to 7 business days.",
        },
    ]

    result = seed_policies(docs)
    print("Indexed:", result)

    matches = search_policies("How many days do customers have to request a refund?")

    print("Retrieved policies:")
    for match in matches:
        print("-", match)

    assert matches, "No policies retrieved!"

    print("SUCCESS: Policy retrieval working")


def test_customer_memory():
    print("\n4. Testing customer thread memory...")

    thread_id = "test-thread-001"

    upsert_fact(
        thread_id,
        "preferred_language",
        "English",
    )

    upsert_fact(
        thread_id,
        "preferred_contact",
        "Email",
    )

    memories = search_memories(
        thread_id,
        "How does this customer prefer to communicate?",
    )

    print("Retrieved memories:")
    for memory in memories:
        print("-", memory)

    assert memories, "No customer memories retrieved!"

    print("SUCCESS: Customer memory working")


if __name__ == "__main__":

    try:
        test_embeddings()
        test_pinecone()
        test_policy_retrieval()
        test_customer_memory()

        print("\n================================")
        print("ALL TESTS PASSED SUCCESSFULLY!")
        print("================================")

    except Exception as e:
        print("\nTEST FAILED!")
        print("Error:", str(e))
        raise
