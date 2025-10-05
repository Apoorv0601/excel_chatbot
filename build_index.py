import os
import pandas as pd
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document

# 🔹 Path to your dataset
DATA_FILE = "your_data.xlsx"   # <-- Check this path!
DB_DIR = "chroma_db"           # Where to store vector DB

def load_data(file_path):
    """Loads data from a supported file type (xlsx, xls, csv)."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ Data file not found at: {file_path}. Please check your file name.")

    if file_path.endswith((".xlsx", ".xls")):
        # Explicitly use the 'openpyxl' engine to bypass the automatic format detection issue
        # This requires 'openpyxl' to be installed (Step 2C/D in the Canvas).
        return pd.read_excel(file_path, engine='openpyxl') 
    elif file_path.endswith(".csv"):
        return pd.read_csv(file_path)
    else:
        raise ValueError("❌ Use .xlsx, .xls, or .csv")

def convert_to_documents(df):
    """Converts DataFrame rows into LangChain Document objects."""
    docs = []
    
    for idx, row in df.iterrows():
        # Create a single searchable string for the row, ensuring all values are strings
        content = " | ".join([f"{col}: {str(row[col])}" for col in df.columns])
        
        # Add row index as metadata for potential debugging/referencing
        metadata = {"row_index": idx} 
        
        docs.append(Document(page_content=content, metadata=metadata))
    return docs

def main():
    print("--- Starting Vector DB Build ---")
    try:
        print(f"📥 Loading data from: {DATA_FILE}...")
        df = load_data(DATA_FILE)
        print(f"✅ Loaded {len(df)} rows.")

        print("📝 Converting rows to documents...")
        docs = convert_to_documents(df)

        print("🔎 Creating HuggingFace embeddings...")
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/multi-qa-mpnet-base-dot-v1")

        print(f"💾 Saving to Chroma DB in: {DB_DIR}...")
        
        # Ensure the directory exists using the robust exist_ok=True argument
        os.makedirs(DB_DIR, exist_ok=True)
        print(f"📁 Directory '{DB_DIR}' confirmed/created.")
            
        # Create or update the vector store
        vectordb = Chroma.from_documents(docs, embeddings, persist_directory=DB_DIR)
        vectordb.persist()
        
        print("🎉 Vector DB ready!")

    except FileNotFoundError as e:
        print(f"\n\nERROR: {e}")
        print("ACTION: Ensure your data file is in the project root and named correctly (your_data.xlsx).")
    except Exception as e:
        print(f"\n\nAn unexpected error occurred: {e}")
        # Updated action to emphasize the dependency and the permission check
        print("ACTION: Ensure 'openpyxl' is installed (pip install openpyxl) and you run your terminal 'As Administrator'.")

if __name__ == "__main__":
    main()
