import asyncio
import aiohttp
import numpy as np
import pandas as pd

# Your OpenAI API Key
API_KEY = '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'

# Async version of getEmbeddingsFromOpenAI using aiohttp
async def getEmbeddingsFromOpenAI(strLedgerName, session):
    url = "https://api.openai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    json_data = {
        "input": strLedgerName,
        "model": "text-embedding-3-large",
        "dimensions":256
    }
    
    async with session.post(url, headers=headers, json=json_data, timeout = aiohttp.ClientTimeout(total=10000)) as response:
        response_data = await response.json()
        return response_data

# Async version of getEmbeddingsForSeries
async def getEmbeddingsForSeries(dsInput):
    listEmbeddings = []
    
    # Create a session to use for all requests
    async with aiohttp.ClientSession() as session:
        # Create a list of coroutines to run asynchronously
        coroutines = [getEmbeddingsFromOpenAI(strName, session) for strName in dsInput]
        
        # Run the coroutines concurrently
        responses = await asyncio.gather(*coroutines)
        
        # Process responses and extract embeddings
        for response in responses:
            listEmbedding = response['data'][0]['embedding']
            listEmbeddings.append(listEmbedding)

    return listEmbeddings

# To run the async code
def main(dsInput):
    return asyncio.run(getEmbeddingsForSeries(dsInput))

if __name__ == "__main__":

    '''# Sample usage
    dsInput = ["example1", "example2", "example3"]
    embeddings = main(dsInput)
    print(embeddings)'''

    import pandas as pd
    import asyncio

    async def main():
        df = pd.read_csv(".\\AllMasterFiles\\MasterLedgers.csv")
        
        # Assuming getEmbeddingsForSeries is an asynchronous function
        df["embeddings"] = await getEmbeddingsForSeries(df["LedgerName"])
        
        df.to_csv("MasterLedgersWithEmbeddings.csv")

    # Running the main function
    asyncio.run(main())




