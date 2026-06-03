import numpy as np
import pandas as pd
import traceback
from configUtils import CConfigReader
import asyncio
from sklearn.metrics.pairwise import cosine_similarity 
import aiohttp
import re
import joblib
import pickle
from concurrent.futures import ThreadPoolExecutor
from loggingUtils import setupLogging, logEvent
from sklearn.metrics.pairwise import cosine_similarity

logger = setupLogging(r".\logs\main.log", "HierarchyLogger")
STR_STATEMENT_FORMAT = "statementFormat"
STR_COLUMNS = "columns"
STR_DESCRIPTION = "description"
STR_SUSPENCE_LEDGER = "Suspense Ledger"

class CHierarchyHandler:
    """
    Purpose:
    - Manages multi-level fallback (Hierarchy 1, 2, 3) for rows with low confidence.
    - If a row is below the first ML threshold, we attempt second-level matching.
    - If that still doesn't give us a confident match, we attempt third-level logic, etc.
    """

    def __init__(self, 
                strCompanyName: str, 
                strBankName: str,
                floatThresholdLevel2: float = 0.6,
                floatThresholdLevel3: float = 0.8,
                objEncoder = None, 
                dfEmbeddingsOutput: pd.DataFrame = None,
                bDebug: bool = False
                
                ):
        """
        Inputs:
        dfEmbeddingsOutput  : DataFrame containing reference embeddings and the encoded ledger label
        objEncoder          : The label encoder for ledger names
        floatThresholdLevel2: Second-level threshold
        floatThresholdLevel3: Third-level threshold (if needed)
        """
        self.dfEmbeddingsOutput = dfEmbeddingsOutput
        self.objEncoder = objEncoder

        # separate embeddings from label
        # self.npaReferenceEmbeddings = dfEmbeddingsOutput[:, :-1]  # All rows, all columns except the last
        # self.npaReferenceLabels = dfEmbeddingsOutput[:, -1]      # All rows, only the last column

        self.floatThresholdLevel2 = floatThresholdLevel2
        self.floatThresholdLevel3 = floatThresholdLevel3
        
        self.strCompanyName = strCompanyName
        self.strBankName = strBankName
        
        self.dictConfigBankStatements = CConfigReader.MSReadConfigBankStatement()
        self.dictConfigCompanyFile = CConfigReader.MSReadConfigCompany()
        self.dictBankSpec = self.dictConfigBankStatements[STR_STATEMENT_FORMAT][self.strBankName]
        self.strDescription = self.dictBankSpec[STR_COLUMNS][STR_DESCRIPTION]
        self.strSuspenseLedger = self.dictConfigCompanyFile["models"][self.strCompanyName][STR_SUSPENCE_LEDGER]
        
        self.bDebug = bDebug

    def _MCalculateCosineSimilarity(self, v1, v2):
        """
        Basic Cosine Similarity
        """
        v1 = np.array(v1)
        v2 = np.array(v2)
        v1 = v1.reshape(1, -1) 
        v2 = v2.reshape(1, -1)
        return cosine_similarity(v1, v2)[0][0]

    
    # async def MHandleHierarchy2(self, dfLowConfidence: pd.DataFrame, embeddingGenerator) -> pd.DataFrame:
    #     try:
    #         if dfLowConfidence.empty:
    #             if self.bDebug:
    #                 logEvent(logger, "MHandleHierarchy2: No rows to process.", "info")
    #             return dfLowConfidence
    #         if self.bDebug:
    #             logEvent(logger, f"MHandleHierarchy2: Processing {len(dfLowConfidence)} rows.", "info")

    #         # Extract and clean descriptions for all rows
    #         descriptions = []
    #         for idx, row in dfLowConfidence.iterrows():
    #             strText = row.get(self.strDescription, "")
    #             if isinstance(strText, float):  # Handle NaN values
    #                 strText = ""
    #             if "/" in strText:
    #                 strText = strText.split("/")[-1]
    #             descriptions.append((idx, strText))

    #         # Get all embeddings in parallel
    #         embeddings_list = await asyncio.gather(
    #             *[embeddingGenerator.MGetEmbeddingForText(desc) for _, desc in descriptions]
    #         )

    #         # Ensure all embeddings are processed before moving forward
    #         embeddings = [df.values[0] if not df.empty else np.zeros(self.npaReferenceEmbeddings.shape[1]) for df in embeddings_list]

    #         async def process_row(idx, embedding, original_text):
    #             """Processes a single row asynchronously (cosine similarity)."""
    #             try:
    #                 loop = asyncio.get_running_loop()
    #                 with ThreadPoolExecutor() as pool:
    #                     listSimilarities = await loop.run_in_executor(
    #                         pool,
    #                         lambda: [self._MCalculateCosineSimilarity(embedding, embRef) for embRef in self.npaReferenceEmbeddings]
    #                     )

    #                 maxSim = max(listSimilarities)
    #                 idxMax = np.argmax(listSimilarities)

    #                 if maxSim >= self.floatThresholdLevel2:
    #                     numericLabel = self.npaReferenceLabels[idxMax]
    #                     strLedger = self.objEncoder.inverse_transform([numericLabel])[0]
    #                 else:
    #                     strLedger = "Suspense"

    #                 return {
    #                     "Index": idx,
    #                     self.strDescription: original_text,
    #                     "Most Similar Ledger (H2)": strLedger,
    #                     "Similarity Score (H2)": maxSim
    #                 }
    #             except Exception as e:
    #                 logEvent(logger, f"Error processing row {idx}: {traceback.format_exc()}", "error")
    #                 return {
    #                     "Index": idx,
    #                     self.strDescription: original_text,
    #                     "Most Similar Ledger (H2)": "Suspense",
    #                     "Similarity Score (H2)": 0
    #                 }

    #         # Compute similarities for all rows in parallel
    #         refinedRows = await asyncio.gather(
    #             *[process_row(idx, emb, desc) for (idx, desc), emb in zip(descriptions, embeddings)]
    #         )

    #         # Convert the list of processed rows into a DataFrame
    #         dfRefined = pd.DataFrame(refinedRows).set_index("Index")
    #         if self.bDebug:
    #             logEvent(logger, "MHandleHierarchy2: Processing completed successfully.", "info")
    #         return dfRefined

    #     except Exception as e:
    #         logEvent(logger, f"Error in MHandleHierarchy2: {traceback.format_exc()}", "error")
    #         return pd.DataFrame()  # Return empty DataFrame if there's an error

    async def MHandleHierarchy3(self, 
                                dfStillUncertain: pd.DataFrame, 
                                embeddingGenerator, 
                                dictConfig: dict) -> pd.DataFrame:
        """
        Purpose:
        - For rows that remain uncertain after second-level, we attempt a 3rd-level fallback.
        - If we find a similarity >= floatThresholdLevel3, we accept it.
        - Otherwise, we finalize "Suspense".

        Returns:
        - DataFrame with columns: ["Most Similar Ledger (H3)", "Similarity Score (H3)"]
        """

        try:
            if dfStillUncertain.empty:
                if self.bDebug:
                    logEvent(logger, "MHandleHierarchy3: No rows to process.", "info")
                return dfStillUncertain
            if self.bDebug:
                logEvent(logger, f"Processing {len(dfStillUncertain)} rows in MHandleHierarchy3", "info")

            # Load NumPy file containing precomputed ledger embeddings
            strNumpyFilePath = dictConfig["ledgerNumpyFilePath"]
            combinedData = np.load(strNumpyFilePath)
            ledgerEmbeddings = combinedData[:, :-1]  # Extract embeddings
            encodedLabels = combinedData[:, -1].astype(int)  # Extract encoded labels

            # Load LabelEncoder to convert numeric labels to ledger names
            strLabelEncoderPath = dictConfig["ledger_encoder"]
            print(strLabelEncoderPath)
            
            labelEncoder = joblib.load(strLabelEncoderPath)

            ledgerNames = labelEncoder.inverse_transform(encodedLabels)

            words_to_remove = dictConfig.get("words_to_remove_from_description", [])
            pattern = r'\b(?:' + '|'.join(words_to_remove) + r')\b'

            # Extract & preprocess descriptions
            descriptions = []
            for idx, row in dfStillUncertain.iterrows():
                description = str(row.get(self.strDescription, "")).strip()

                # Remove unwanted words using regex
                description = re.sub(pattern, '', description, flags=re.IGNORECASE)

                # Remove special characters and words with digits
                words = [word for word in re.split(r'\W+', description) if word.isalpha()]
                cleaned_desc = ' '.join(words)

                if not cleaned_desc.strip():
                    descriptions.append((idx, description, self.strSuspenseLedger, 0))  # Assign "Suspense" for empty descriptions
                else:
                    descriptions.append((idx, cleaned_desc, None, None))  # Process normally

            # **Parallel embedding fetching**
            embeddings_list = await asyncio.gather(
                *[embeddingGenerator.MGetEmbeddingForText(desc) for _, desc, _, _ in descriptions]
            )

            embeddings = [df.values[0] if not df.empty else np.zeros(ledgerEmbeddings.shape[1]) for df in embeddings_list]

            async def process_row(idx, embedding, original_text):
                """
                Compute cosine similarity in parallel.
                """
                try:
                    # loop = asyncio.get_running_loop()
                    # with ThreadPoolExecutor() as pool:
                    #     listSimilarities = await loop.run_in_executor(
                    #         pool,
                    #         lambda: [cosine_similarity(embedding.reshape(1, -1), embRef.reshape(1, -1))[0][0] for embRef in ledgerEmbeddings]
                    #     )
                    similarities = cosine_similarity(embedding.reshape(1, -1), ledgerEmbeddings)[0]
                    maxSim = max(similarities)
                    idxMax = np.argmax(similarities)

                    if maxSim >= self.floatThresholdLevel3:
                        strLedger = ledgerNames[idxMax]
                    else:
                        strLedger = self.strSuspenseLedger

                    return {
                        "Index": idx,
                        "Refined Description": original_text,
                        "Description": original_text,
                        "Most Similar Ledger (H3)": strLedger,
                        "Similarity Score (H3)": maxSim
                    }
                except Exception as e:
                    logEvent(logger, f"Error processing row {idx}: {traceback.format_exc()}", "error")
                    return {
                        "Index": idx,
                        "Refined Description": original_text,
                        "Description": original_text,
                        "Most Similar Ledger (H3)": self.strSuspenseLedger,
                        "Similarity Score (H3)": 0
                    }

            # **Parallel similarity computation**
            refinedRows = await asyncio.gather(
                *[process_row(idx, emb, desc) for (idx, desc, _, _), emb in zip(descriptions, embeddings)]
            )

            # Convert the list of processed rows into a DataFrame
            dfFinal = pd.DataFrame(refinedRows).set_index("Index")
            if self.bDebug:
                logEvent(logger, "MHandleHierarchy3: Processing completed successfully.", "info")
            return dfFinal

        except Exception as e:
            traceback_details = traceback.format_exc()
            logEvent(logger, f"Error in MHandleHierarchy3: {traceback_details}", "error")
            return pd.DataFrame()  # Return empty DataFrame in case of failure



if __name__ == "__main__":
    CHierarchyHandler("gwalia","BOB")