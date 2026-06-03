import asyncio
import aiohttp 
from aiohttp import ClientError, ServerDisconnectedError
import pandas as pd
import numpy as np
from loggingUtils import setupLogging, logEvent
import random
from configUtils import CConfigReader
import logging
import traceback

logger = setupLogging(r".\logs\main.log", "MainLogger")

OPENAI_API_KEY = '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'
MODEL = "text-embedding-3-small"
# DIMENSION_SIZE = 1536

class COpenAIEmbedding:
    '''
    Purpose : Provides asynchronous methods to fetch embeddings from OpenAI
            for strings or Pandas series data. 
    '''

    def __init__(self, intDimesionSize: int, strApiKey: str = None, ):
        '''
        Inputs :
            strApiKey : Optionally pass a custom API key (if not using the default).
        '''
        self.strApiKey = strApiKey if strApiKey else OPENAI_API_KEY
        self.intDimesionSize = intDimesionSize
    
    async def _MGetEmbeddingFromOpenAI(self, textItem: str, session, model: str, dimension: int) -> dict:
        '''
        Purpose : Sends a single text string to OpenAI embedding endpoint asynchronously.
        '''
        url = "https://api.openai.com/v1/embeddings"
        headers = {
            "Authorization": f"Bearer {self.strApiKey}",
            "Content-Type": "application/json",
            "User-Agent": "EmbeddingsUtils/1.0"
        }
        # Model can be read from config as well, e.g. "text-embedding-ada-002" or "text-embedding-3-large"
        json_data = {
            "input": textItem,
            "model": model,
            # "dimensions": dimension
        }
        
        MAX_RETRIES = 3
        BASE_DELAY = 1  # seconds

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                async with session.post(url, headers=headers, json=json_data) as response:
                    content_type = response.headers.get('Content-Type', '')
                    
                    # If the request is successful, parse the JSON
                    if response.status == 200 and 'application/json' in content_type:
                        response_data = await response.json()
                        # Make sure we actually have an embedding in the response
                        if "data" in response_data and len(response_data["data"]) > 0:
                            return response_data
                        else:
                            # If the structure is off, raise an error so we can retry
                            raise KeyError("Missing 'data' in OpenAI response or empty embeddings.")
                    else:
                        error_text = await response.text()
                        if response.status == 502 or response.status >= 500 or 'text/html' in content_type or '<html' in error_text.lower():
                            wait = BASE_DELAY * (2 ** (attempt - 1))
                            wait *= random.uniform(0.5, 1.5)
                            logEvent(logger, f"[Retryable] Attempt {attempt} failed with status {response.status}. Retrying in {wait:.1f}s...", "warning")
                            await asyncio.sleep(wait)
                            continue
                        elif "Invalid HTTP" in error_text:
                            raise ConnectionError(f"Retryable HTTP request error: {error_text}")
                        else:
                            raise ValueError(f"Invalid status code {response.status}, error: {error_text}")

            except (ServerDisconnectedError, ClientError, Exception) as e:
                logEvent(logger, f"Attempt {attempt+1} failed for text: {textItem[:50]}...", "error")
                if attempt < MAX_RETRIES:
                    logEvent(logger, "Falling back to Dummy Embeddings, You can ignore this Traceback, thanks !!", "warning")
                logEvent(logger, traceback.format_exc(), "error")

                # If we're on the last attempt, return a dummy embedding
                if attempt == MAX_RETRIES:
                    dummy_embedding = [0.0] * dimension
                    logEvent(logger, f"Max retries reached. Returning dummy embedding for text: {textItem[:50]}", "error")
                    return {"data": [{"embedding": dummy_embedding}]}
                else:
                    # Optional: add a short sleep between retries
                    await asyncio.sleep(attempt ** 2)

        # Fallback if logic above fails for some reason
        return {"data": [{"embedding": [0.0] * dimension}]}

    async def MGetEmbeddingsForList(self, 
                                    listStrings: list, 
                                    model: str = MODEL, 
                                    # dimension: int = self.intDimesionSize
                                    ) -> pd.DataFrame:
        '''
        Purpose : Accepts a list of strings, fetches embeddings from OpenAI asynchronously,
                and returns a DataFrame of embeddings.

        Inputs :
            listStrings : List of text strings to embed.
            model       : The embedding model to use.
            dimension   : Embedding dimension to expect.

        Output :
            A Pandas DataFrame containing each embedding as a row.
        '''
        try:
            results = []
            dimension = self.intDimesionSize
            async with aiohttp.ClientSession() as session:
                tasks = [
                    self._MGetEmbeddingFromOpenAI(textItem, session, model, dimension) 
                    for textItem in listStrings
                ]
                responses = await asyncio.gather(*tasks)

            for resp in responses:
                if "data" in resp and len(resp["data"]) > 0:
                    embedVector = resp["data"][0]["embedding"]
                    results.append(embedVector)
                else:
                    # if any error or no embedding
                    results.append([0]*dimension)

            dfEmbeddings = pd.DataFrame(results)
            return dfEmbeddings

        except Exception as e:
            logEvent(logger, "Error while fetching embeddings from OpenAI.", "error")
            logEvent(logger, traceback.format_exc(), "error")
            # Return empty or raise an exception
            return pd.DataFrame()

    async def MGetEmbeddingsForSeries(self, 
                                    dsInput: pd.Series, 
                                    model: str = MODEL, 
                                    # dimension: int = self.intDimesionSize
                                    ) -> pd.DataFrame:
        '''
        Purpose : Wrapper to fetch embeddings for a Pandas Series. 
        '''
        # Convert Series to a list
        dimension = self.intDimesionSize
        listStrings = dsInput.astype(str).tolist()
        return await self.MGetEmbeddingsForList(listStrings, model)

    async def MGetEmbeddingForText(self, 
                                text: str, 
                                model: str = MODEL, 
                                # dimension: int = self.intDimesionSize
                                ) -> pd.DataFrame:
        '''
        Purpose : Fetch embedding for a **single text string** from OpenAI.

        Inputs :
            text       : A single text string to embed.
            model      : The embedding model to use.
            dimension  : Expected dimension of embeddings.

        Output :
            A **Pandas DataFrame** with one row containing the embedding vector.
        '''
        try:
            dimension = self.intDimesionSize
            async with aiohttp.ClientSession() as session:
                response = await self._MGetEmbeddingFromOpenAI(text, session, model, dimension)

            if "data" in response and len(response["data"]) > 0:
                embedding = response["data"][0]["embedding"]
                return pd.DataFrame([embedding])  # Return as DataFrame
            else:
                return pd.DataFrame([[0] * dimension])  # Default empty embedding

        except Exception as e:
            logEvent(logger, f"Error while fetching embedding for text: {text}", "error")
            logEvent(logger, traceback.format_exc(), "error")
            return pd.DataFrame([[0] * dimension])  # Return empty row