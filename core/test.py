import chromadb

try:
    # This will create a folder 'test_db' in your directory
    client = chromadb.PersistentClient(path="./test_db")
    collection = client.get_or_create_collection(name="test_collection")
    print("✅ ChromaDB is successfully installed and persistent storage is active.")
except Exception as e:
    print(f"❌ Installation error: {e}")