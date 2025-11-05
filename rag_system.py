import os;
import google.generativeai as genai;
import chromadb;
from dotenv import load_dotenv;
from typing import List;
from langchain.text_splitter import CharacterTextSplitter

load_dotenv()

class RAGSystem:
    def __init__(self):
        genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
        self.model = genai.GenerativeModel('gemini-pro')

        #Initialize chromaDB 
        self.chroma_client = chromadb.Client()
        self.collection = None
    
    def create_embeddings(self, texts: List[str]) -> List[List[float]]:
        """create embedddings using Gemini embedding model"""
        embeddings = []
        for text in texts:
            result = genai.embed_content(
                model="models/embedding-001",
                context=text,
                task_type="retrival_document"
            )
            embeddings.append(result['embedding'])
        return embeddings
    
    def add_documents(self, documents: List[str], collection_name: str = "knowledge_base"):
        """split document and add into vector db"""
        # Split documents into chunks
        text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks=[]
        for doc in documents:
            chunks.extend(text_splitter.split_text(doc))
        
        #create embedding 
        embeddings = self.create_embeddings(chunks)

        #create or get collection 
        try:
            self.collection = self.chroma_client.create_collection(collection_name)
        except:
            self.collection= self.chroma_client.get_collection(collection_name)

        #Add to ChromaDB
        ids = [f"doc_{i}" for i in range(len(chunks))]
        self.collection.add(
            embeddings=embeddings,
            documents=chunks,
            ids=ids
        )

        print(f"Added {len(chunks)} chunks to the database")

    def query_documents(self, query:str, n_results: int= 3) -> List[str]:
        """Search for relevant documents"""
        if not self.collection:
            return []
        #create query embedding 
        query_embedding = genai.embed_content(
            model="models/embedding-001",
            content=query,
            task_type="retrieval_query"
        )['embedding']

        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )

        return results["documents"][0] if results["documents"] else[]
    
    def generate_results(self, query:str) -> str:
         """Generate answer using RAG"""
         # Retrieve relevant documents 
         relevant_docs = self.query_documents(query)

         if not relevant_docs:
             return "I couldn't find relevant information to answer your question"
         # create context from reterived documents
         context = "\n".join(relevant_docs)

         #Generate response from gemini

         prompt= f"""
         Based on the following context, answer the question accurately and concisely.

         Context: 
         {context}

         Question: {query}
         
         Answer:
         """

         response = self.model.generate_content(prompt)
         return response.text

        

        


        

