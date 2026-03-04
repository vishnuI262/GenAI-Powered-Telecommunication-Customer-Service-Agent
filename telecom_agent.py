"""
GenAI-Powered Telecommunication Customer Service Agent
Emotion-aware conversational AI with RAG pipeline.

Requirements:
    pip install chromadb sentence-transformers groq

Usage:
    # Interactive mode
    python telecom_agent.py

    # Set API key first
    export GROQ_API_KEY="your-key-from-groq.com"
"""

import json
import os
import time
from typing import Dict, List, Optional
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dataset import get_knowledge_base

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = os.environ.get("LLM_MODEL", "llama-3.1-8b-instant")
TOP_K = 2
MAX_RETRIES = 5
EMOTIONS = ["angry", "frustrated", "happy", "neutral", "confused", "worried"]
CHROMA_COLLECTION = "telecom_kb"

# ---------------------------------------------------------------------------
# Knowledge Base (ChromaDB + sentence-transformers)
# ---------------------------------------------------------------------------

class TelecomKnowledgeBase:
    """Vector store for telecom FAQ using ChromaDB."""

    def __init__(self):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.client = chromadb.Client()  # in-memory
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._load_data()

    def _load_data(self):
        """Embed and store knowledge base documents."""
        kb = get_knowledge_base()
        ids = [doc["id"] for doc in kb]
        texts = [doc["content"] for doc in kb]
        metadatas = [{"topic": doc["topic"]} for doc in kb]

        embeddings = self.embedder.encode(texts).tolist()
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Dict]:
        """Retrieve top-k most relevant documents for a query."""
        query_embedding = self.embedder.encode([query]).tolist()
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        docs = []
        for i in range(len(results["documents"][0])):
            docs.append({
                "content": results["documents"][0][i],
                "topic": results["metadatas"][0][i]["topic"],
                "distance": results["distances"][0][i],
            })
        return docs


# ---------------------------------------------------------------------------
# Emotion Detection (LLM zero-shot classification)
# ---------------------------------------------------------------------------

EMOTION_PROMPT = """Analyze the following customer service query and detect the customer's emotional state.

Classify into exactly ONE of these emotions: angry, frustrated, happy, neutral, confused, worried

Consider these linguistic markers:
- angry: exclamation marks, capital letters, words like "ridiculous", "unacceptable", "worst", demands for immediate action
- frustrated: expressions of repeated attempts, "tired of", "keeps happening", resignation
- happy: "thank you", "great", "love", "amazing", positive feedback, appreciation
- neutral: straightforward questions, factual inquiries, no emotional language
- confused: "I don't understand", "not sure", contradictory information, questions about discrepancies
- worried: "concerned", "afraid", "what if", security concerns, fear of losing something

Customer query: "{query}"

Respond in this exact JSON format only, no other text:
{{"emotion": "<emotion>", "confidence": <0.0-1.0>, "intensity": "<high/medium/low>", "keywords": ["<key emotional words>"]}}"""


def _llm_call_with_retry(client: Groq, **kwargs):
    """Call Groq API with exponential backoff on rate limits."""
    for attempt in range(MAX_RETRIES):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            if "429" in str(e) or "rate_limit" in str(e).lower():
                wait = min(2 ** attempt * 5, 120)
                print(f"\n  Rate limited, waiting {wait}s (attempt {attempt+1}/{MAX_RETRIES})...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Max retries exceeded for Groq API call")


def detect_emotion(client: Groq, query: str) -> dict:
    """Detect customer emotion using LLM zero-shot classification."""
    response = _llm_call_with_retry(
        client,
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are an emotion classification system. Respond only with valid JSON."},
            {"role": "user", "content": EMOTION_PROMPT.format(query=query)},
        ],
        temperature=0.1,
        max_completion_tokens=150,
    )
    text = response.choices[0].message.content.strip()
    # Parse JSON from response (handle potential markdown wrapping)
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        result = {"emotion": "neutral", "confidence": 0.5, "intensity": "low", "keywords": []}
    # Validate emotion is in our set
    if result.get("emotion") not in EMOTIONS:
        result["emotion"] = "neutral"
    return result


# ---------------------------------------------------------------------------
# Response Generation
# ---------------------------------------------------------------------------

RESPONSE_PROMPT = """You are a helpful telecommunication customer service agent.

CONTEXT FROM KNOWLEDGE BASE:
{context}

DETECTED CUSTOMER EMOTION: {emotion} (intensity: {intensity})

TONE GUIDELINES based on emotion:
- angry: Be deeply apologetic, acknowledge their frustration explicitly, promise swift action, offer specific resolution steps
- frustrated: Show empathy, acknowledge the difficulty, provide clear step-by-step solutions, reassure them
- happy: Match their positive energy, thank them for feedback, offer additional tips or upgrades they might enjoy
- neutral: Be professional and informative, give clear and concise answers, offer related information
- confused: Be patient and clear, break down information into simple parts, use examples, confirm understanding
- worried: Be reassuring, address security concerns directly, provide concrete protective steps, emphasize safeguards

CUSTOMER QUERY: {query}

Provide a helpful, empathetic response that:
1. Addresses the customer's specific question/issue using the knowledge base context
2. Matches the appropriate tone for their emotional state
3. Includes specific actionable steps where relevant
4. Is concise (2-4 sentences for simple queries, up to 6 for complex ones)

Response:"""


def generate_response(
    client: Groq,
    query: str,
    retrieved_docs: List[Dict],
    emotion_result: Dict,
) -> str:
    """Generate emotion-aware response using RAG + LLM."""
    context = "\n\n".join(
        f"[{doc['topic'].upper()}] {doc['content']}" for doc in retrieved_docs
    )
    prompt = RESPONSE_PROMPT.format(
        context=context,
        emotion=emotion_result.get("emotion", "neutral"),
        intensity=emotion_result.get("intensity", "medium"),
        query=query,
    )
    response = _llm_call_with_retry(
        client,
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a professional telecom customer service agent."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_completion_tokens=300,
    )
    return response.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# RAG-Only Baseline (template-based, no LLM generation)
# ---------------------------------------------------------------------------

RAG_ONLY_TEMPLATES = {
    "plans":    "Here is the plan information that matches your query:\n\n{context}\n\nFor more details, dial *121# or visit our app.",
    "billing":  "Here is the billing information relevant to your query:\n\n{context}\n\nFor further assistance, call 198.",
    "roaming":  "Here is the roaming information for your query:\n\n{context}\n\nDial *130# to manage roaming settings.",
    "network":  "Here is the network information related to your query:\n\n{context}\n\nIf the issue persists, call 198.",
    "ussd":     "Here are the USSD codes relevant to your query:\n\n{context}\n\nUSSD codes work without internet.",
    "account":  "Here is the account information for your query:\n\n{context}\n\nVisit the nearest store for in-person support.",
    "support":  "Here is the support information for your query:\n\n{context}\n\nCall 198 for immediate assistance.",
    "services": "Here is the service information for your query:\n\n{context}\n\nDial *141# to manage services.",
}


def generate_rag_only_response(retrieved_docs: List[Dict]) -> str:
    """Generate a template-based response using only retrieved documents."""
    if not retrieved_docs:
        return "I'm sorry, I couldn't find relevant information. Please call 198 for assistance."
    primary_topic = retrieved_docs[0]["topic"]
    context = "\n".join(f"- {doc['content']}" for doc in retrieved_docs)
    template = RAG_ONLY_TEMPLATES.get(primary_topic, RAG_ONLY_TEMPLATES["support"])
    return template.format(context=context)


# ---------------------------------------------------------------------------
# Full Agent Pipeline
# ---------------------------------------------------------------------------

class TelecomAgent:
    """Complete telecom customer service agent with emotion-aware RAG."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY not found. Set it via environment variable or pass to constructor.\n"
                "Get a free key at https://console.groq.com/keys"
            )
        self.client = Groq(api_key=self.api_key)
        print("Loading knowledge base...")
        self.kb = TelecomKnowledgeBase()
        print("Agent ready.\n")

    def process_query(self, query: str) -> dict:
        """Process a customer query through the full pipeline.

        Returns dict with: query, emotion, retrieved_docs,
        genai_response, rag_only_response, timings
        """
        result = {"query": query}
        timings = {}

        # 1. Retrieve relevant documents
        t0 = time.time()
        docs = self.kb.retrieve(query, top_k=TOP_K)
        timings["retrieval_ms"] = (time.time() - t0) * 1000
        result["retrieved_docs"] = docs

        # 2. RAG-only baseline
        t0 = time.time()
        result["rag_only_response"] = generate_rag_only_response(docs)
        timings["rag_only_ms"] = (time.time() - t0) * 1000

        # 3. Emotion detection
        t0 = time.time()
        emotion = detect_emotion(self.client, query)
        timings["emotion_ms"] = (time.time() - t0) * 1000
        result["emotion"] = emotion

        # 4. GenAI response generation
        t0 = time.time()
        result["genai_response"] = generate_response(
            self.client, query, docs, emotion
        )
        timings["generation_ms"] = (time.time() - t0) * 1000

        timings["total_genai_ms"] = (
            timings["retrieval_ms"]
            + timings["emotion_ms"]
            + timings["generation_ms"]
        )
        timings["total_rag_only_ms"] = (
            timings["retrieval_ms"] + timings["rag_only_ms"]
        )
        result["timings"] = timings
        return result

    def process_query_no_emotion(self, query: str) -> dict:
        """Process query with hardcoded neutral emotion (ablation study)."""
        result = {"query": query}
        timings = {}

        t0 = time.time()
        docs = self.kb.retrieve(query, top_k=TOP_K)
        timings["retrieval_ms"] = (time.time() - t0) * 1000
        result["retrieved_docs"] = docs

        t0 = time.time()
        result["rag_only_response"] = generate_rag_only_response(docs)
        timings["rag_only_ms"] = (time.time() - t0) * 1000

        emotion = {"emotion": "neutral", "confidence": 1.0, "intensity": "low", "keywords": []}
        result["emotion"] = emotion
        timings["emotion_ms"] = 0

        t0 = time.time()
        result["genai_response"] = generate_response(self.client, query, docs, emotion)
        timings["generation_ms"] = (time.time() - t0) * 1000

        timings["total_genai_ms"] = timings["retrieval_ms"] + timings["generation_ms"]
        timings["total_rag_only_ms"] = timings["retrieval_ms"] + timings["rag_only_ms"]
        result["timings"] = timings
        return result

    def process_query_with_k(self, query: str, k: int) -> dict:
        """Process query with custom k for retrieval ablation."""
        result = {"query": query}
        timings = {}

        t0 = time.time()
        docs = self.kb.retrieve(query, top_k=k)
        timings["retrieval_ms"] = (time.time() - t0) * 1000
        result["retrieved_docs"] = docs

        t0 = time.time()
        result["rag_only_response"] = generate_rag_only_response(docs)
        timings["rag_only_ms"] = (time.time() - t0) * 1000

        t0 = time.time()
        emotion = detect_emotion(self.client, query)
        timings["emotion_ms"] = (time.time() - t0) * 1000
        result["emotion"] = emotion

        t0 = time.time()
        result["genai_response"] = generate_response(self.client, query, docs, emotion)
        timings["generation_ms"] = (time.time() - t0) * 1000

        timings["total_genai_ms"] = timings["retrieval_ms"] + timings["emotion_ms"] + timings["generation_ms"]
        timings["total_rag_only_ms"] = timings["retrieval_ms"] + timings["rag_only_ms"]
        result["timings"] = timings
        return result


# ---------------------------------------------------------------------------
# Interactive CLI
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  GenAI Telecom Customer Service Agent")
    print("  (Type 'quit' to exit)")
    print("=" * 60)

    agent = TelecomAgent()

    while True:
        query = input("\nYou: ").strip()
        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        result = agent.process_query(query)

        emotion = result["emotion"]
        print(f"\n[Emotion: {emotion['emotion']} | Confidence: {emotion.get('confidence', 'N/A')} | Intensity: {emotion.get('intensity', 'N/A')}]")
        print(f"[Retrieved {len(result['retrieved_docs'])} docs | Total time: {result['timings']['total_genai_ms']:.0f}ms]")
        print(f"\nAgent: {result['genai_response']}")


if __name__ == "__main__":
    main()
